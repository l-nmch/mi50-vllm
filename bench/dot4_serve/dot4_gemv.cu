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
// Requirements: K % (16*W) == 0 (always true for gs128 with W<=8). A is NOT padded: the caller passes
//               [Mact,K] and dead rows (m >= Mact) are clamped to row 0 inside chunk_step.
//               C zero-init NOT needed (every output written exactly once).
//
// DISPATCH IS A MEASURED HEURISTIC, NOT A DERIVED RULE. "Interleave at M in (2,4]" is keyed on M because that is
//   the only variable that separated winners from losers in the 6-shape x 4-M matrix: the SAME 80-block shapes win
//   6-12% at M=4 and lose 30% at M=8, and at M=2 they lose. Mechanically: a win at M=3/4 on the thin shapes
//   (N<=5120), parity on the fat ones, a loss or parity at M<=2 and M=8. The mechanism is NOT established -- a
//   pure-read probe ranked the shapes differently, so the B-side DRAM-order story is wrong. The best current fit is
//   an A-side scalar-cache-line effect (slab reuses one 64B line of A across ~4 chunks; IL touches a new line per
//   chunk; A = M*K grows with M). It predicts every cell but is UNPROVEN.
// DO NOT hoist the As/Bs scale loads into the IL kernel: measured on 3 cards that costs 4-7% (M=3 1.039, M=4 1.070)
//   because the 5 extra live VGPRs reschedule the IL loop. The slab kernel does hoist them (v9) and there it measured
//   1-2%, below the harness's resolution -- so v7 ships unhoisted everywhere.
//
// 2026-11-18 -- M-SPECIALISED TEMPLATES (round-1 reply, all providers agreed on the split):
//   the shipped dispatch sent M=2 and M=4 into the <8,W> template, burning 6 / 4 dead-row dot4s
//   plus their share of the reduce on exactly the graph shapes TG captures (1/2/4/8).  <2,W> and
//   <4,W> are now instantiated and dispatched by the next supported power of two.  Per-row
//   accumulation order is unchanged => bit-identical to the incumbent for every M.
//
// STATUS: verified on hardware (2026-11-18), prod held, torch.equal on the full output buffer:
//           48/48 cells bit-exact (6 shapes x M=1..8, covering the M=3 -> <4,W> and M=5/6/7 -> <8,W> clamp
//           paths) plus 72/72 cells across 3 cards at M in {1,2,4,8}.
//         Speed (3 cards x 3 legs, rotated first-measured order, 5 reps): thin ops (qkv/o_proj/gdn_out)
//           1.104x at M=2/4, qkv 1.221x, down 1.127x => 0.94 ms/step at M=2 (1.82 % TPOT), 0.81 ms at M=4.
//           M=1 and M=8 are byte-identical to the incumbent (1.006x / 1.001x = noise).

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


// ---------------------------------------------------------------------------
// Interleaved-K variant: wave w owns chunk indices w, w+W, w+2W, ... instead of the contiguous slab
// [w*nchunk, (w+1)*nchunk).  All waves then sweep the same narrow band of K rows at the same time.
// MEASURED (2026-11-18, 2 cards x 3 legs rotated, bit-exact 48/48): 5-14% faster at M=4 on
// o_proj/gdn_out/down/gate_up, but 30-37% SLOWER at M=8 (page stride W*N*16B per step) and neutral
// to negative at M=1/2.  So it is used for M in (2,4] ONLY; every other M keeps the slab order.
// Bit-exact: int32 accumulation is order-independent (max |acc| = K*127^2 = 1.4e8 < 2^31).
// ---------------------------------------------------------------------------
template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc_il(const int8_t* __restrict__ A, const uint4* __restrict__ B,
                const __half* __restrict__ As, const __half* __restrict__ Bs,
                __half* __restrict__ C, int Mact, int N, int K)
{
    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (16 * W);
    const int Kq     = K >> 2;
    const int* __restrict__ A32 = reinterpret_cast<const int*>(A);
    const int nl = (n < N) ? n : 0;

    const uint4* bp = B + (long)wave * N + nl;
    const long bstride = (long)W * N;

    int acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0;

    constexpr int U = 4;
    int c = 0;
    for (; c + U <= nchunk; c += U) {
        uint4 b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { b[u] = *bp; bp += bstride; }
#pragma unroll
        for (int u = 0; u < U; ++u)
            chunk_step<M>(acc, b[u], A32, Kq, 4 * (wave + (c + u) * W), Mact);
    }
    for (; c < nchunk; ++c) {
        const uint4 b = *bp; bp += bstride;
        chunk_step<M>(acc, b, A32, Kq, 4 * (wave + c * W), Mact);
    }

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

// grid = ceil(N/64), block = 64*W.
// W NOTE: this helper's original rationale ("ceil(N/64)*W >= ~1000 waves", i.e. W=16 at N=4096) was
// MEASURED WRONG on 2026-11-18: W=16 makes qkv 1.09-1.12x slower (M=2/4) and is a wash on the other thin
// shapes; the only shape it helps is gate_up, and even that failed to reproduce (>4 % one run, 0.8 % the
// next).  W=8 everywhere is the measured choice; the N<2048 branch below is the author's small-N case and
// is unreachable for the 27B TP2 shapes (smallest N = 4096).
template <int M, int W>
static inline void launch_dot4_gemv_lc(const int8_t* A, const uint4* B, const __half* As,
                                       const __half* Bs, __half* C, int Mact, int N, int K,
                                       hipStream_t st)
{
    hipLaunchKernelGGL((dot4_gemv_lc<M, W>), dim3((N + 63) / 64), dim3(64 * W), 0, st,
                       A, B, As, Bs, C, Mact, N, K);
}


template <int M, int W>
static inline void launch_dot4_gemv_lc_il(const int8_t* A, const uint4* B, const __half* As,
                                          const __half* Bs, __half* C, int Mact, int N, int K,
                                          hipStream_t st)
{
    hipLaunchKernelGGL((dot4_gemv_lc_il<M, W>), dim3((N + 63) / 64), dim3(64 * W), 0, st,
                       A, B, As, Bs, C, Mact, N, K);
}

// explicit instantiations (so the .s / .co contains them)
#define INST(M_, W_) \
    template __global__ void dot4_gemv_lc<M_, W_>(const int8_t*, const uint4*, const __half*, \
                                                  const __half*, __half*, int, int, int);
INST(8, 8)
INST(8, 16)
INST(4, 8)
INST(4, 16)
INST(2, 8)
INST(2, 16)
INST(1, 8)

// ---------------------------------------------------------------------------
// gfx906 dot4 GEMV — production dispatch entry (single-layout engine, tiled B)
// Layout contract: B = [K/16][N][16B] (the same canonical tensor the dot4 GEMM
// reads). M<=8; W per shape: M<=1 -> <1,8>; M 2..8 -> <8,16> if N<2048 else <8,8>.
// Kernel provenance: expert lane-per-column design — verified bit-exact vs the
// old [N,K] GEMV and 1.66-3.85x faster than the deployed exllama gptq_gemm on
// the real per-TP4 shapes (see wiki: mi50-dot4-tg-m8-dossier results).
//
// 2026-11-18: dispatch now selects the smallest template >= Mact (power of two),
// so M=2 and M=4 no longer execute 8-row work.  Same W rule as before.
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
    else if (M <= 2)   { if (N < 2048) launch_dot4_gemv_lc<2, 16>(A8, B4, AsH, BsH, CH, M, N, K, st);
                         else         launch_dot4_gemv_lc<2, 8 >(A8, B4, AsH, BsH, CH, M, N, K, st); }
    // IL only where it was MEASURED to win: M in (2,4] AND N >= 4096. The guard is not cosmetic --
    // at TP4 the qkv shape is N=2048 (32 blocks) and IL there measured 0.832x (17% SLOWER) on two
    // cards, while every N>=4096 shape won at M=3/4. At TPs 1/2 all six shapes are N>=4096, so the
    // guard changes nothing there (TP2 min N = 4096).
    else if (M <= 4)   { if (N < 2048) launch_dot4_gemv_lc<4, 16>(A8, B4, AsH, BsH, CH, M, N, K, st);
                         else if (N >= 4096) launch_dot4_gemv_lc_il<4, 8>(A8, B4, AsH, BsH, CH, M, N, K, st);
                         else         launch_dot4_gemv_lc<4, 8 >(A8, B4, AsH, BsH, CH, M, N, K, st); }
    else               { if (N < 2048) launch_dot4_gemv_lc<8, 16>(A8, B4, AsH, BsH, CH, M, N, K, st);
                         else         launch_dot4_gemv_lc<8, 8 >(A8, B4, AsH, BsH, CH, M, N, K, st); }
}

// ---------------------------------------------------------------------------
// Dispatch introspection: which template this entry selects for (M, N).
// 0=<1,8> 1=<2,8> 2=IL<4,8> 3=<8,8> 4=<1,16> 5=<2,16> 6=<4,16> 7=<8,16> 8=<4,8> slab  -1=M<=0
// For the CI/boot gate: a mis-routed M=8 into the interleaved template would be a silent ~30% regression
// that a bit-exactness test cannot catch, because both produce identical output.
// ---------------------------------------------------------------------------
extern "C" int dot4_gemv_template_id(int M, int N) {
    if (M <= 0) return -1;
    if (N < 2048) return (M <= 1) ? 4 : (M <= 2) ? 5 : (M <= 4) ? 6 : 7;   // W=16 branch
    if (M <= 1) return 0;                                                   // <1,8>  slab
    if (M <= 2) return 1;                                                   // <2,8>  slab
    if (M <= 4) return (N >= 4096) ? 2 : 8;                                 // 2 = IL<4,8> ; 8 = <4,8> slab
    return 3;                                                               // <8,8>  slab
}
