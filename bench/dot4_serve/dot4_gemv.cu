// dot4_gemv_lanecol.cu -- lane-per-column int8 GEMV for M<=8 on gfx906 (Vega20)
//
// Contract (your col-mode):  C[m,n] = f16( (sum_k A[m,k]*B[n,k]) * As[m] * Bs[n] )
//
// What is different from the current dot4_gemv:
//   * lane = output column. No cross-lane reduction, no per-column LDS tree.
//   * A is wave-uniform, so the compiler can read it with s_load (scalar unit) and use it as an
//     SGPR operand of v_dot4_i32_i8.  Zero VMEM traffic for A; A is touched once per 64 columns
//     instead of once per column.
//   * B is streamed exactly once, 16 B per lane.  With B tiled as [K/16][N][16 B] one wave-load is
//     1 KB contiguous (see B layout below).
//   * The W waves of a block split K.  One LDS exchange of M*64 ints per wave at the very end,
//     one barrier total.  LDS = W*M*64*4 B (16 KB for M=8, W=8).
//
// B layout
//   default        B[kc*N + n] = 16 bytes W[n][16*kc .. 16*kc+15]   (permute once at load time)
//   -DB_LAYOUT_NK  keeps the current [N,K] K-fast layout (lane stride = K bytes); use it to A/B the
//                  layout separately from the dataflow.
//
// Requirements: K % (16*W) == 0 (always true for gs128 with W<=8), A padded to M rows,
//               C zero-init NOT needed (every output written exactly once).
//
// STATUS: compile-checked for gfx906 only (hipcc 5.7 / clang 17); not run on hardware.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

template <int M>
__device__ __forceinline__ void chunk_step(int (&acc)[M], const uint4 b,
                                           const int* __restrict__ A32, int Kq, int kq,
                                           int Mact)
{
#pragma unroll
    for (int m = 0; m < M; ++m) {
        // wave-uniform address -> s_load_dwordx4 ; result lives in SGPRs.
        // Clamp dead rows (m >= Mact) to row 0: the caller passes an [Mact,K]
        // tensor (A is NOT padded); dead accumulators are never stored.
        const int mr = (m < Mact) ? m : 0;
        const int4 a = *reinterpret_cast<const int4*>(A32 + mr * Kq + kq);
        acc[m] = __builtin_amdgcn_sdot4(a.x, (int)b.x, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a.y, (int)b.y, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a.z, (int)b.z, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a.w, (int)b.w, acc[m], false);
    }
}

template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc(const int8_t* __restrict__ A, const uint4* __restrict__ B,
             const __half* __restrict__ As, const __half* __restrict__ Bs,
             __half* __restrict__ C, int Mact, int N, int K)
{
    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);  // force wave-uniform
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (16 * W);              // 16-element chunks owned by this wave
    const int kc0    = wave * nchunk;
    const int Kq     = K >> 2;
    const int* __restrict__ A32 = reinterpret_cast<const int*>(A);
    const int nl = (n < N) ? n : 0;               // keep OOB lanes in bounds, discard at store

#ifdef B_LAYOUT_NK
    const uint4* bp = B + (long)nl * (K >> 4) + kc0;
    const long bstride = 1;
#else
    const uint4* bp = B + (long)kc0 * N + nl;
    const long bstride = N;
#endif

    int acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0;

    constexpr int U = 4;                          // B loads in flight per lane (4 KB per wave)
    int c = 0;
    for (; c + U <= nchunk; c += U) {
        uint4 b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { b[u] = *bp; bp += bstride; }   // all loads first ...
#pragma unroll
        for (int u = 0; u < U; ++u)                                  // ... then all math
            chunk_step<M>(acc, b[u], A32, Kq, 4 * (kc0 + c + u), Mact);
    }
    for (; c < nchunk; ++c) {
        const uint4 b = *bp; bp += bstride;
        chunk_step<M>(acc, b, A32, Kq, 4 * (kc0 + c), Mact);
    }

    // cross-wave combine: lane-contiguous layout => no bank conflicts
    __shared__ int sred[W][M][64];
#pragma unroll
    for (int m = 0; m < M; ++m) sred[wave][m][lane] = acc[m];
    __syncthreads();

    for (int o = threadIdx.x; o < M * 64; o += 64 * W) {
        const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
        int s = 0;
#pragma unroll
        for (int w = 0; w < W; ++w) s += sred[w][m][l];
        if (nn < N && m < Mact)
            C[(long)m * N + nn] =
                __float2half((float)s * __half2float(As[m]) * __half2float(Bs[nn]));
    }
}

// grid = ceil(N/64), block = 64*W.  Pick W per shape at load time so that
// ceil(N/64) * W >= ~1000 waves (N=4096: W=16 -> 1024 waves; N>=8192: W=8 is plenty).
template <int M, int W>
static inline void launch_dot4_gemv_lc(const int8_t* A, const uint4* B, const __half* As,
                                       const __half* Bs, __half* C, int Mact, int N, int K,
                                       hipStream_t st)
{
    hipLaunchKernelGGL((dot4_gemv_lc<M, W>), dim3((N + 63) / 64), dim3(64 * W), 0, st,
                       A, B, As, Bs, C, Mact, N, K);
}

// explicit instantiations (so the .s / .co contains them)
#define INST(M_, W_) \
    template __global__ void dot4_gemv_lc<M_, W_>(const int8_t*, const uint4*, const __half*, \
                                                  const __half*, __half*, int, int, int);
INST(8, 8)
INST(8, 16)
INST(1, 8)

// ---------------------------------------------------------------------------
// gfx906 dot4 GEMV — production dispatch entry (single-layout engine, tiled B)
// Layout contract: B = [K/16][N][16B] (the same canonical tensor the dot4 GEMM
// reads). M<=8; W per shape: M<=1 -> <1,8>; M 2..8 -> <8,16> if N<2048 else <8,8>.
// Kernel provenance: expert lane-per-column design — verified bit-exact vs the
// old [N,K] GEMV and 1.66-3.85x faster than the deployed exllama gptq_gemm on
// the real per-TP4 shapes (see wiki: mi50-dot4-tg-m8-dossier results).
// ---------------------------------------------------------------------------
extern "C" void dot4_gemv(const void* A, const void* B, const void* As,
                          const void* Bs, void* C, int M, int N, int K,
                          hipStream_t st) {
    const int8_t* A8 = (const int8_t*)A;
    const uint4*  B4 = (const uint4*)B;
    const __half* AsH = (const __half*)As;
    const __half* BsH = (const __half*)Bs;
    __half* CH = (__half*)C;
    if (M <= 1)        launch_dot4_gemv_lc<1, 8 >(A8, B4, AsH, BsH, CH, M, N, K, st);
    else if (N < 2048) launch_dot4_gemv_lc<8, 16>(A8, B4, AsH, BsH, CH, M, N, K, st);
    else               launch_dot4_gemv_lc<8, 8 >(A8, B4, AsH, BsH, CH, M, N, K, st);
}
