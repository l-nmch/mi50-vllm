// w4a8_lanecol_lib.cu -- C-ABI serving lib for the W4A8 gs128 dot4 GEMV (gfx906)
// Kernel body extracted VERBATIM from dot4_w4a8_lanecol_gs.cu (bit-exact validated
// 2026-10-23 vs int64 CPU ref at M=1/2/4/8). Additive to the W8A8 dot4 stack.
//
// Runtime chain per linear (M<=8):
//   1. dot4_act_quant_f16 (existing dot4_serve.so) : x_f16 -> int8 AQ + scales AS
//   2. w4a8_perm_rowsum   (this lib)               : AQ -> PERM32-ordered AQp + rsg[M][NG]
//   3. w4a8_gemv_{1,2,4,8}(this lib)               : C = f16( (u4-dot corrected per group) )
//
// W selection: W=8 when (K/128) % 8 == 0 else W=4 (keeps nchunk % 4 == 0 so groups
// never straddle waves; K=4096/5120 -> W=8, K=13824 -> W=4).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define BLOCK 256

__device__ __forceinline__ void expand_u4_to_u8(uint32_t w4, uint32_t& lo, uint32_t& hi)
{
    lo = w4 & 0x0F0F0F0F;
    hi = (w4 >> 4) & 0x0F0F0F0F;
}

template <int M>
__device__ __forceinline__ void chunk_step_w4a8f(int (&acc)[M], const uint4 b_w4,
                                                 const int* __restrict__ A32, int Kq, int kq)
{
    uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
    expand_u4_to_u8(b_w4.x, l0, h0);
    expand_u4_to_u8(b_w4.y, l1, h1);
    expand_u4_to_u8(b_w4.z, l2, h2);
    expand_u4_to_u8(b_w4.w, l3, h3);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int4 a0 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq);
        const int4 a1 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq + 4);
        acc[m] = __builtin_amdgcn_sdot4(a0.x, (int)l0, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a0.y, (int)h0, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a0.z, (int)l1, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a0.w, (int)h1, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a1.x, (int)l2, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a1.y, (int)h2, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a1.z, (int)l3, acc[m], false);
        acc[m] = __builtin_amdgcn_sdot4(a1.w, (int)h3, acc[m], false);
    }
}

template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc_w4a8f(const int8_t* __restrict__ A, const uint4* __restrict__ B,
                   const __half* __restrict__ As, const __half* __restrict__ Bs,
                   const int* __restrict__ rowsum,
                   __half* __restrict__ C, int Mact, int N, int K)
{
    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0    = wave * nchunk;
    const int Kq     = K >> 2;
    const int nl = (n < N) ? n : 0;
    const uint4* bp = B + (long)kc0 * N + nl;
    const long bstride = N;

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
            chunk_step_w4a8f<M>(acc, b[u], reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c + u));
    }
    for (; c < nchunk; ++c) {
        const uint4 b = *bp; bp += bstride;
        chunk_step_w4a8f<M>(acc, b, reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c));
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
        s -= 8 * rowsum[m];
        if (nn < N && m < Mact)
            C[(long)m * N + nn] = __float2half((float)s * __half2float(As[m]) * __half2float(Bs[nn]));
    }
}

// ---------------------------------------------------------------- W4A8 gs128 (group-scale rescale in loop)
// Real GPTQ GS128: w = (u4-8) * Ws[g][n], g = k/128. int4 has no headroom to pre-fold scales,
// so each 128-element group accumulates in int32 (offset-binary u4), corrects 8*rowsum_group,
// rescales by Ws[g][n], and accumulates in fp32. Requires K % (128*W) == 0 (holds for the
// serving shapes at W=8: K=4096 -> 16 chunks/wave, K=5120 -> 20).
template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc_w4a8f_gs(const int8_t* __restrict__ A, const uint4* __restrict__ B,
                      const __half* __restrict__ As, const __half* __restrict__ Bs,
                      const __half* __restrict__ Ws, const int* __restrict__ rsg,
                      __half* __restrict__ C, int Mact, int N, int K)
{
    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0    = wave * nchunk;
    const int Kq     = K >> 2;
    const int NG     = K >> 7;                    // 128-element groups per row
    const int nl = (n < N) ? n : 0;
    const uint4* bp = B + (long)kc0 * N + nl;
    const long bstride = N;

    int   acc[M];
    float accf[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { acc[m] = 0; accf[m] = 0.f; }

    // 4 chunks = 1 group; nchunk % 4 == 0 and kc0 % 4 == 0 by the host-side requirement.
    for (int c = 0; c + 4 <= nchunk; c += 4) {
        uint4 b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += bstride; }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            chunk_step_w4a8f<M>(acc, b[u], reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c + u));
        const int g  = (kc0 + c) >> 2;
        const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            accf[m] += (acc[m] - 8 * rsg[m * NG + g]) * wsv;   // u4->signed i4, group scale
            acc[m] = 0;
        }
    }

    __shared__ float sred[W][M][64];
#pragma unroll
    for (int m = 0; m < M; ++m) sred[wave][m][lane] = accf[m];
    __syncthreads();
    for (int o = threadIdx.x; o < M * 64; o += 64 * W) {
        const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
        float sf = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sf += sred[w][m][l];
        if (nn < N && m < Mact)
            C[(long)m * N + nn] = __float2half(sf * __half2float(As[m]) * __half2float(Bs[nn]));
    }
}


// ---------------------------------------------------------------- perm + group rowsum
static const int PERM32[32] = {0,2,4,6,1,3,5,7, 8,10,12,14,9,11,13,15,
                               16,18,20,22,17,19,21,23, 24,26,28,30,25,27,29,31};

__global__ void w4a8_perm_rowsum_k(const int8_t* __restrict__ AQ,
                                   int8_t* __restrict__ AQp,
                                   int* __restrict__ Rsg,
                                   int M, int K)
{
    // P1 rewrite (review round 2, unanimous): v1 ran the perm loop at 32/256
    // threads and paid ~10 __syncthreads per 128-group (320-1080 barriers on
    // the per-token critical path). v2: all threads on the perm, one 32-lane
    // half-wave per group for the rowsum, ZERO barriers (perm writes AQp,
    // rowsum reads AQ — no ordering needed between them).
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tx = threadIdx.x;
    const int8_t* src = AQ + (long)m * K;
    const int NG = K >> 7;
    const int KT = (K >> 5) * 32;               // K rounded down to 32

    if (AQp != nullptr) {
        int8_t* dst = AQp + (long)m * K;
        const int cid = tx >> 5;                // chunk-in-pass 0..7
        const int pos = tx & 31;                // byte-in-chunk
        for (int c = cid * 32; c < KT; c += 256)
            dst[c + pos] = src[c + PERM32[pos]];
    }

    // group sums from the SOURCE order (perm-invariant within 32-elem chunks).
    // NO __shfl: it faults HW-exc 0x1016 on this gfx906/ROCm stack (the
    // act-quant kernel documents the same landmine). LDS staging instead:
    // every lane writes its 4-byte slice, ONE barrier for the whole kernel,
    // then NG threads each serially sum their group's 32 ints.
    // (v1 paid ~10 barriers PER GROUP; this pays 1 per token total.)
    const int* s32 = reinterpret_cast<const int*>(src);
    extern __shared__ int part[];               // [NG][32] ints, passed at launch
    const int half = tx >> 5;                   // 0..7 half-waves per 256-thread block
    const int hl   = tx & 31;
    for (int g = half; g < NG; g += 8)
        // sdot4(word, ones) = sum of the 4 SIGNED int8 elements in the word —
        // reading the word as an int32 would sum magnitudes, not elements.
        part[g * 32 + hl] = __builtin_amdgcn_sdot4(s32[(long)g * 32 + hl], 0x01010101, 0, false);
    __syncthreads();
    for (int g = tx; g < NG; g += BLOCK) {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) s += part[g * 32 + i];
        Rsg[(long)m * NG + g] = s;
    }
}

template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc_w4a8f_gs_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
                        const __half* __restrict__ As, const __half* __restrict__ Bs,
                        const __half* __restrict__ Ws, const int* __restrict__ rsg,
                        __half* __restrict__ C, int Mact, int N, int K)
{
    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0    = wave * nchunk;
    const int Kq     = K >> 2;
    const int NG     = K >> 7;
    const int nl = (n < N) ? n : 0;
    const uint4* bp = B + (long)kc0 * N + nl;
    const long bstride = N;

    int   acc[M];
    float accf[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { acc[m] = 0; accf[m] = 0.f; }

    for (int c = 0; c + 4 <= nchunk; c += 4) {
        uint4 b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += bstride; }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            chunk_step_w4a8f<M>(acc, b[u], reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c + u));
        const int g  = (kc0 + c) >> 2;
        const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            accf[m] += (acc[m] - 8 * rsg[m * NG + g]) * wsv;
            acc[m] = 0;
        }
    }

    __shared__ float sred[W][M][64];
#pragma unroll
    for (int m = 0; m < M; ++m) sred[wave][m][lane] = accf[m];
    __syncthreads();
    for (int o = threadIdx.x; o < M * 64; o += 64 * W) {
        const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
        float sf = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sf += sred[w][m][l];
        if (nn < N && m < Mact)
            C[(long)m * N + nn] = __float2half(sf * __half2float(As[m]) * __half2float(Bs[nn]));
    }
}

// Shape-aware wave count. A linear with N columns has ceil(N/64) blocks; each
// block runs W waves that split K into whole 128-element groups. Small-N shapes
// (TP2: N=512 -> 8 blocks, N=1280 -> 20 blocks) cannot fill 60 CUs at W=4, which
// is why the old pick_W(K) left 25-70% on the table for them (bench7).
// Legal W: K % (32W) == 0 and (K / (32W)) % 4 == 0 (whole groups per wave).
static int pick_W(int K, int N, int M) {
    static const int cand[6] = {16, 12, 10, 8, 5, 4};
    int best = 4;
    for (int i = 0; i < 6; ++i) {
        const int W = cand[i];
        if (64 * W > 1024) continue;              // block-size limit
        if (K % (32 * W)) continue;
        const int nchunk = K / (32 * W);
        if (nchunk % 4) continue;                  // groups must not straddle waves
        best = W;
        break;
    }
    return best;
}

// Rows path only. W fixes block size (64*W) and static LDS (W*8*64*4) at once, so it is an
// occupancy lever, not a wave-count lever: W=10 needs 20 KiB and fits ONE workgroup per CU
// (every wave in it stalls together at __syncthreads()), while W=4 needs 8 KiB and packs 4
// independent workgroups per CU with 2.5-8.5x more K-chunks between barriers.
// Measured 2026-11-23, all 6 production shapes, M=16/32/64: W=4 beats W=10/12 by 1.83-1.92x
// (6.1-6.4 -> 11.7-11.8 TMAC/s, 23% -> 44% of the 26.65 TMAC/s pipe), uniformly, at every M.
// The M<=8 gemv path keeps the original largest-first rule, which was measured best there.
static int pick_W_rows(int K) {
    static const int cand[6] = {4, 5, 8, 10, 12, 16};
    int best = 4;
    for (int i = 0; i < 6; ++i) {
        const int W = cand[i];
        if (64 * W > 1024) continue;
        if (K % (32 * W)) continue;
        if ((K / (32 * W)) % 4) continue;
        best = W;
        break;
    }
    return best;
}

template <int MM, int WW>
static void run_gs_w(const int8_t* A, const uint4* B, const __half* As, const __half* Bs,
                     const __half* Ws, const int* Rsg, __half* C, int Mact, int N, int K,
                     hipStream_t s) {
    // Mact is the REAL live row count. It used to be MM (the template), which made the
    // kernel's `m < Mact` write guard vacuous and wrote MM rows into an m-row buffer.
    dot4_gemv_lc_w4a8f_gs_k<MM, WW><<<dim3((N + 63) / 64), dim3(64 * WW), 0, s>>>(
        A, B, As, Bs, Ws, Rsg, C, Mact, N, K);
}

template <int MM>
static void run_gs(const int8_t* A, const uint4* B, const __half* As, const __half* Bs,
                   const __half* Ws, const int* Rsg, __half* C, int Mact, int N, int K,
                   hipStream_t s) {
    // Same override on the M<=8 path, so its wave count can be swept too: qwen/claude both
    // argued the 663->405 GB/s collapse at M=4->M=8 is the same occupancy disease.
    static int forced = -1;
    if (forced == -1) {
        const char* e = getenv("W4A8_GS_FORCE_W");
        forced = (e && *e) ? atoi(e) : 0;
    }
    switch (forced ? forced : pick_W(K, N, MM)) {
        case 16: run_gs_w<MM, 16>(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
        case 12: run_gs_w<MM, 12>(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
        case 10: run_gs_w<MM, 10>(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
        case 8:  run_gs_w<MM, 8 >(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
        case 5:  run_gs_w<MM, 5 >(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
        default: run_gs_w<MM, 4 >(A, B, As, Bs, Ws, Rsg, C, Mact, N, K, s); break;
    }
}

// ---------------------------------------------------------------------------
// Fused activation quantizer + per-128-group row-sums (single pass).
// Removes the separate rowsum launch from the per-token critical path: the
// quantizer already touches every element, and 16 consecutive 8-element
// slices are exactly one 128-group. Same math as dot4_act_quant_f16.
// Requires K % 128 == 0 (gs128 guarantee).
// ---------------------------------------------------------------------------
__global__ void w4a8_actquant_rsg_k(const __half* __restrict__ X,
                                    int8_t* __restrict__ AQ,
                                    __half* __restrict__ AS,
                                    int* __restrict__ RSG,
                                    int M, int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half* xrow = X + (long)m * K;
    int8_t* arow = AQ + (long)m * K;
    const int tx = threadIdx.x;
    const int K8 = K >> 3;
    const int NG = K >> 7;

    float rmax = 0.f;
    for (int i = tx; i < K8; i += 256) {
        const float4 v = *(const float4*)(xrow + i * 8);
        const __half2 h01 = *(const __half2*)&v.x;
        const __half2 h23 = *(const __half2*)&v.y;
        const __half2 h45 = *(const __half2*)&v.z;
        const __half2 h67 = *(const __half2*)&v.w;
        rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
        rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
        rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
        rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
    }
    __shared__ float part[256];
    __shared__ float wsum[4];
    part[tx] = rmax;
    __syncthreads();
    if (tx < 4) {
        float v = 0.f;
        for (int j = tx; j < 256; j += 4) v = fmaxf(v, part[j]);
        wsum[tx] = v;
    }
    __syncthreads();
    if (tx == 0) wsum[0] = fmaxf(fmaxf(wsum[0], wsum[1]), fmaxf(wsum[2], wsum[3]));
    __syncthreads();
    const float rmax_all = wsum[0];
    const float scale = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
    const float inv = 1.f / scale;
    if (tx == 0) AS[m] = __float2half(scale);

    // per-group sums: threads walk i = tx, tx+256, ... so a thread's slices can
    // belong to DIFFERENT 128-groups (K > 2048). Accumulate with shared-memory
    // atomics instead of a per-thread slot.
    __shared__ int gpart[256];   // covers K <= 32768 (NG <= 256)
    for (int g = tx; g < NG; g += 256) gpart[g] = 0;
    __syncthreads();
    for (int i = tx; i < K8; i += 256) {
        const float4 v = *(const float4*)(xrow + i * 8);
        const __half2 h01 = *(const __half2*)&v.x;
        const __half2 h23 = *(const __half2*)&v.y;
        const __half2 h45 = *(const __half2*)&v.z;
        const __half2 h67 = *(const __half2*)&v.w;
        int32_t q[2];
        int8_t* pq = (int8_t*)q;
        pq[0] = (int8_t)__float2int_rn(__low2float(h01) * inv);
        pq[1] = (int8_t)__float2int_rn(__high2float(h01) * inv);
        pq[2] = (int8_t)__float2int_rn(__low2float(h23) * inv);
        pq[3] = (int8_t)__float2int_rn(__high2float(h23) * inv);
        pq[4] = (int8_t)__float2int_rn(__low2float(h45) * inv);
        pq[5] = (int8_t)__float2int_rn(__high2float(h45) * inv);
        pq[6] = (int8_t)__float2int_rn(__low2float(h67) * inv);
        pq[7] = (int8_t)__float2int_rn(__high2float(h67) * inv);
        *(int2*)(arow + i * 8) = *(const int2*)q;
        const int s8 = pq[0] + pq[1] + pq[2] + pq[3] + pq[4] + pq[5] + pq[6] + pq[7];
        atomicAdd(&gpart[i >> 4], s8);      // 16 slices of 8 == one 128-group
    }
    __syncthreads();
    for (int g = tx; g < NG; g += 256) RSG[(long)m * NG + g] = gpart[g];
}


// ---------------------------------------------------------------- row-tiled GEMV (BM rows/CTA)
// Same arithmetic as dot4_gemv_lc_w4a8f_gs_k, but the output ROWS are distributed across
// blockIdx.y instead of being unrolled inside one CTA. Each CTA owns BM=8 rows, so a lane
// keeps 8 accumulators (the proven M=8 register footprint) no matter how large M is.
//
// This is the measured multi-pass algorithm expressed as ONE launch: no per-row-block
// tensors, no repeated launches, and therefore CUDA-graph safe by construction.
// grid = (ceil(N/64), ceil(M/BM)).
template <int BM, int W>
__global__ void __launch_bounds__(64 * W)
dot4_gemv_lc_w4a8f_gs_rows_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
                             const __half* __restrict__ As, const __half* __restrict__ Bs,
                             const __half* __restrict__ Ws, const int* __restrict__ rsg,
                             __half* __restrict__ C, int Mact, int N, int K, int swapxy)
{
    // swapxy=1 puts the ROW tile on blockIdx.x. Dispatch is x-fastest, so with rows on x the
    // sibling row tiles of a column tile are adjacent in the launch order and can share B in
    // L2; with rows on y (default) they are N/64 blocks apart and only the resident ones share.
    const int rowb = swapxy ? blockIdx.x : blockIdx.y;
    const int colb = swapxy ? blockIdx.y : blockIdx.x;
    const int row0 = rowb * BM;
    if (row0 >= Mact) return;
    const int active = (Mact - row0 < BM) ? (Mact - row0) : BM;

    const int lane   = threadIdx.x & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int n      = colb * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0    = wave * nchunk;
    const int Kq     = K >> 2;
    const int NG     = K >> 7;
    const int nl     = (n < N) ? n : 0;
    const uint4* bp  = B + (long)kc0 * N + nl;
    const long bstride = N;

    const int8_t* __restrict__ Ar = A + (long)row0 * K;
    const int*    __restrict__ rs = rsg + (long)row0 * NG;
    const __half* __restrict__ as = As + row0;
    __half*       __restrict__ Cr = C + (long)row0 * N;

    int   acc[BM];
    float accf[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) { acc[m] = 0; accf[m] = 0.f; }

    for (int c = 0; c + 4 <= nchunk; c += 4) {
        uint4 b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += bstride; }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            chunk_step_w4a8f<BM>(acc, b[u], reinterpret_cast<const int*>(Ar), Kq, 8 * (kc0 + c + u));
        const int g  = (kc0 + c) >> 2;
        const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            accf[m] += (acc[m] - 8 * rs[m * NG + g]) * wsv;
            acc[m] = 0;
        }
    }

    __shared__ float sred[W][BM][64];
#pragma unroll
    for (int m = 0; m < BM; ++m) sred[wave][m][lane] = accf[m];
    __syncthreads();
    for (int o = threadIdx.x; o < BM * 64; o += 64 * W) {
        const int m = o >> 6, l = o & 63, nn = colb * 64 + l;
        float sf = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sf += sred[w][m][l];
        if (nn < N && m < active)
            Cr[(long)m * N + nn] = __float2half(sf * __half2float(as[m]) * __half2float(Bs[nn]));
    }
}

template <int W>
static void run_rows_w(const int8_t* A, const uint4* B, const __half* As, const __half* Bs,
                       const __half* Ws, const int* Rsg, __half* C, int M, int N, int K,
                       hipStream_t s) {
    static int swapxy = -1;
    if (swapxy == -1) {
        const char* e = getenv("W4A8_ROWS_SWIZZLE");
        swapxy = (e && *e && *e != '0') ? 1 : 0;
    }
    const int nb = (N + 63) / 64, rb = (M + 7) / 8;
    dim3 g = swapxy ? dim3(rb, nb) : dim3(nb, rb);
    dot4_gemv_lc_w4a8f_gs_rows_k<8, W><<<g, dim3(64 * W), 0, s>>>(
        A, B, As, Bs, Ws, Rsg, C, M, N, K, swapxy);
}

static void run_rows(const int8_t* A, const uint4* B, const __half* As, const __half* Bs,
                     const __half* Ws, const int* Rsg, __half* C, int M, int N, int K,
                     hipStream_t s) {
    // W4A8_ROWS_FORCE_W=<W> overrides pick_W so the wave count can be swept per shape.
    // W sets block size (64*W), K-chunks per barrier (nchunk = K/(32W)) and LDS (W*8*64*4)
    // simultaneously, so it is the single lever that changes occupancy.
    static int forced = -1;
    if (forced == -1) {
        const char* e = getenv("W4A8_ROWS_FORCE_W");
        forced = (e && *e) ? atoi(e) : 0;
    }
    const int wsel = forced ? forced : pick_W_rows(K);
    switch (wsel) {
        case 16: run_rows_w<16>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
        case 12: run_rows_w<12>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
        case 10: run_rows_w<10>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
        case 8:  run_rows_w<8>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
        case 5:  run_rows_w<5>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
        default: run_rows_w<4>(A, B, As, Bs, Ws, Rsg, C, M, N, K, s); break;
    }
}

extern "C" void w4a8_act_quant_rsg(const void* X, void* AQ, void* AS, void* RSG,
                                   int M, int K, hipStream_t s) {
    w4a8_actquant_rsg_k<<<dim3(M), 256, 0, s>>>(
        (const __half*)X, (int8_t*)AQ, (__half*)AS, (int*)RSG, M, K);
}


// T7 — fused quantize+GEMV for M=1 (one kernel per linear instead of two).
// Phase 0: block-wide rmax over the single activation row (f16), LDS reduce.
// Phase 1: each wave quantizes its own K-slice (whole 128-groups) into LDS and
//          computes that slice's group sums - no global rsg, no AQ buffer.
// Phase 2: the existing gs128 chunk loop, reading A bytes from LDS.

template <int W>
__global__ void __launch_bounds__(64 * W)
w4a8_gemv_1_fq_k(const __half* __restrict__ X, const uint4* __restrict__ B,
                 const __half* __restrict__ Bs, const __half* __restrict__ Ws,
                 __half* __restrict__ C, int N, int K) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 63;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int n      = blockIdx.x * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0    = wave * nchunk;
    const int NG     = K >> 7;
    const int nl     = (n < N) ? n : 0;

    extern __shared__ int8_t smem[];
    int8_t* saq = smem;                    // [K] quantized activation
    int*    sg  = reinterpret_cast<int*>(smem + K);   // [NG] per-group sums

    // ---- phase 0: rmax over the row (block-wide)
    {
        const int K8 = K >> 3;
        float rmax = 0.f;
        for (int i = tid; i < K8; i += 64 * W) {
            const float4 v = *(const float4*)(X + i * 8);
            const __half2 h01 = *(const __half2*)&v.x;
            const __half2 h23 = *(const __half2*)&v.y;
            const __half2 h45 = *(const __half2*)&v.z;
            const __half2 h67 = *(const __half2*)&v.w;
            rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
            rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
            rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
            rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
        }
        __shared__ float part[64 * 16];
        __shared__ float wsum[64];
        part[tid] = rmax;
        __syncthreads();
        if (tid < 64) {
            float v = 0.f;
            for (int j = tid; j < 64 * W; j += 64) v = fmaxf(v, part[j]);
            wsum[tid] = v;
        }
        __syncthreads();
        if (tid == 0) {
            float v = 0.f;
            for (int j = 0; j < 64; ++j) v = fmaxf(v, wsum[j]);
            wsum[0] = v;
        }
        __syncthreads();
        const float rmax_all = wsum[0];
        const float scale = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
        const float inv = 1.f / scale;

        // ---- phase 1: quantize this wave's slice with ALL lanes (4 elements each)
        int8_t* myaq = saq + kc0 * 32;
        const int elems = nchunk * 32;
        for (int i4 = lane * 4; i4 < elems; i4 += 64 * 4) {
            const float2 v = *(const float2*)(X + kc0 * 32 + i4);   // 4 f16
            const __half2 h01 = *(const __half2*)&v.x;
            const __half2 h23 = *(const __half2*)&v.y;
            int32_t q;
            int8_t* pq = (int8_t*)&q;
            pq[0] = (int8_t)__float2int_rn(__low2float(h01) * inv);
            pq[1] = (int8_t)__float2int_rn(__high2float(h01) * inv);
            pq[2] = (int8_t)__float2int_rn(__low2float(h23) * inv);
            pq[3] = (int8_t)__float2int_rn(__high2float(h23) * inv);
            *(int32_t*)(myaq + i4) = q;
        }
        __syncthreads();
        // group sums for this wave's slice (4 chunks = 128 elements per group)
        const int ng_w = nchunk >> 2;
        int* mysg = sg + (kc0 >> 2);
        for (int g = lane; g < ng_w; g += 64) {
            int s = 0;
            const int8_t* p = myaq + g * 128;
#pragma unroll
            for (int i = 0; i < 128; ++i) s += (int)p[i];
            mysg[g] = s;
        }
        __syncthreads();

        // ---- phase 2: the gs128 dot loop, A from LDS
        int acc = 0;
        float accf = 0.f;
        const uint4* bp = B + (long)kc0 * N + nl;
        for (int c = 0; c + 4 <= nchunk; c += 4) {
            uint4 b[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
            const int* A32 = reinterpret_cast<const int*>(myaq + c * 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int4 a0 = *reinterpret_cast<const int4*>(A32 + u * 8);
                const int4 a1 = *reinterpret_cast<const int4*>(A32 + u * 8 + 4);
                uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
                expand_u4_to_u8(b[u].x, l0, h0); expand_u4_to_u8(b[u].y, l1, h1);
                expand_u4_to_u8(b[u].z, l2, h2); expand_u4_to_u8(b[u].w, l3, h3);
                acc = __builtin_amdgcn_sdot4(a0.x, (int)l0, acc, false);
                acc = __builtin_amdgcn_sdot4(a0.y, (int)h0, acc, false);
                acc = __builtin_amdgcn_sdot4(a0.z, (int)l1, acc, false);
                acc = __builtin_amdgcn_sdot4(a0.w, (int)h1, acc, false);
                acc = __builtin_amdgcn_sdot4(a1.x, (int)l2, acc, false);
                acc = __builtin_amdgcn_sdot4(a1.y, (int)h2, acc, false);
                acc = __builtin_amdgcn_sdot4(a1.z, (int)l3, acc, false);
                acc = __builtin_amdgcn_sdot4(a1.w, (int)h3, acc, false);
            }
            const int gl = c >> 2;
            const float wsv = __half2float(Ws[(long)((kc0 >> 2) + gl) * N + nl]);
            accf += (float)(acc - 8 * mysg[gl]) * wsv;
            acc = 0;
        }
        // reduce across waves + epilogue (M=1)
        __shared__ float sred[W][64];
        sred[wave][lane] = accf;
        __syncthreads();
        if (tid < 64) {
            float sf = 0.f;
#pragma unroll
            for (int w = 0; w < W; ++w) sf += sred[w][tid];
            const int nn = blockIdx.x * 64 + tid;
            if (nn < N) C[nn] = __float2half(sf * scale * __half2float(Bs[nn]));
        }
    }
}

extern "C" void w4a8_gemv_1_fq(const void* X, const void* B, const void* Bs, const void* Ws,
                               void* C, int N, int K, hipStream_t s) {
    const int W = pick_W(K, N, 1);
    const size_t shmem = (size_t)K + (size_t)(K >> 7) * sizeof(int);
    const dim3 grid((N + 63) / 64);
#define FQ(WW) w4a8_gemv_1_fq_k<WW><<<grid, dim3(64 * WW), shmem, s>>>( \
        (const __half*)X, (const uint4*)B, (const __half*)Bs, (const __half*)Ws, (__half*)C, N, K)
    switch (W) {
        case 16: FQ(16); break;
        case 12: FQ(12); break;
        case 10: FQ(10); break;
        case 8:  FQ(8);  break;
        case 5:  FQ(5);  break;
        default: FQ(4);  break;
    }
#undef FQ
}


// W4A4 (int4 x int4) GEMV on the SAME production tile (offset-binary u4, nibbles already
// relabeled by the single-layout bake). sdot8 reads each operand as SIGNED int4, and the
// offset-binary nibble IS the signed encoding of (u-8), so no zero-point correction is
// needed at all. A4 must be packed 8 nibbles/uint32 in the tile's stored order
// (per 8-group: k index order [0,4,1,5,2,6,3,7]), values in -8..7, scale = rmax/7.
template <int M, int W>
__global__ void __launch_bounds__(64 * W)
dot8_gemv_lc_w4a4f_gs_k(const uint4* __restrict__ A4, const uint4* __restrict__ B,
                        const __half* __restrict__ As, const __half* __restrict__ Bs,
                        const __half* __restrict__ Ws, __half* __restrict__ C,
                        int N, int K) {
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int n = blockIdx.x * 64 + lane;
    const int nchunk = K / (32 * W);
    const int kc0 = wave * nchunk;
    const int nl = (n < N) ? n : 0;

    int acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0;
    float accf[M];
#pragma unroll
    for (int m = 0; m < M; ++m) accf[m] = 0.f;

    const uint4* bp = B + (long)kc0 * N + nl;
    for (int c = 0; c + 4 <= nchunk; c += 4) {
        uint4 b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 av = A4[(long)m * (K / 32) + kc0 + c + u];
                acc[m] = __builtin_amdgcn_sdot8((int)av.x, (int)b[u].x, acc[m], false);
                acc[m] = __builtin_amdgcn_sdot8((int)av.y, (int)b[u].y, acc[m], false);
                acc[m] = __builtin_amdgcn_sdot8((int)av.z, (int)b[u].z, acc[m], false);
                acc[m] = __builtin_amdgcn_sdot8((int)av.w, (int)b[u].w, acc[m], false);
            }
        }
        const int gl = c >> 2;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float wsv = __half2float(Ws[(long)((kc0 >> 2) + gl) * N + nl]);
            accf[m] += (float)acc[m] * wsv;
            acc[m] = 0;
        }
    }
    __shared__ float sred[W][64];
    float tot = 0.f;
#pragma unroll
    for (int m = 0; m < M; ++m) tot += accf[m];
    sred[wave][lane] = tot;
    __syncthreads();
    if (tid < 64) {
        float sf = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) sf += sred[w][tid];
        const int nn = blockIdx.x * 64 + tid;
        if (nn < N) C[nn] = __float2half(sf * __half2float(As[0]) * __half2float(Bs[nn]));
    }
}

template <int MM>
static void run_w4a4(const uint4* A4, const uint4* B, const __half* As, const __half* Bs,
                     const __half* Ws, __half* C, int N, int K, hipStream_t s) {
    const int W = pick_W(K, N, MM);
    const dim3 g((N + 63) / 64);
#define RW(WW) dot8_gemv_lc_w4a4f_gs_k<MM, WW><<<g, dim3(64 * WW), 0, s>>>(A4, B, As, Bs, Ws, C, N, K)
    switch (W) {
        case 16: RW(16); break;
        case 12: RW(12); break;
        case 10: RW(10); break;
        case 8:  RW(8);  break;
        case 5:  RW(5);  break;
        default: RW(4);  break;
    }
#undef RW
}


extern "C" {

void w4a8_perm_rowsum(const void* AQ, void* AQp, void* Rsg, int M, int K, hipStream_t s) {
    const int ng = (K >> 7);
    const size_t shmem = (size_t)ng * 32 * sizeof(int);
    w4a8_perm_rowsum_k<<<dim3(M), BLOCK, shmem, s>>>(
        (const int8_t*)AQ, (int8_t*)AQp, (int*)Rsg, M, K);
}

#include <cstdio>
#include <cstdlib>

#define W4A8_GEMV(MM)                                                        \
void w4a8_gemv_##MM(const void* A, const void* B, const void* As,             \
                    const void* Bs, const void* Ws, const void* Rsg,          \
                    void* C, int Mact, int N, int K, hipStream_t s) {          \
    static long n_calls = 0;                                                  \
    if (getenv("VLLM_W4A8_TRACE")) {                                          \
        n_calls++;                                                            \
        if (n_calls <= 2000 || (n_calls % 5000) == 0)                          \
            fprintf(stderr, "[W4A8] gemv_%d call=%ld N=%d K=%d\n", MM, n_calls, N, K); \
    }                                                                         \
    run_gs<MM>((const int8_t*)A, (const uint4*)B, (const __half*)As,          \
               (const __half*)Bs, (const __half*)Ws, (const int*)Rsg,         \
               (__half*)C, Mact, N, K, s);                                     \
}


#define W4A4_GEMV(MM)                                                    \
void w4a4_gemv_##MM(const void* A4, const void* B, const void* As,        \
                    const void* Bs, const void* Ws, void* C,             \
                    int N, int K, hipStream_t s) {                       \
    run_w4a4<MM>((const uint4*)A4, (const uint4*)B, (const __half*)As,   \
                 (const __half*)Bs, (const __half*)Ws, (__half*)C, N, K, s); \
}
W4A4_GEMV(1)
W4A4_GEMV(8)
W4A4_GEMV(16)

W4A8_GEMV(1)
W4A8_GEMV(2)
W4A8_GEMV(4)
W4A8_GEMV(8)
W4A8_GEMV(16)

// BM=8 row-tiled entry: ONE launch for any M. Replaces the multi-pass loop (no extra
// tensors, no per-call allocations -> safe inside the CUDA-graph-captured op).
void w4a8_gemv_rows8(const void* A, const void* B, const void* As, const void* Bs,
                     const void* Ws, const void* Rsg, void* C,
                     int M, int N, int K, hipStream_t s) {
    run_rows((const int8_t*)A, (const uint4*)B, (const __half*)As, (const __half*)Bs,
             (const __half*)Ws, (const int*)Rsg, (__half*)C, M, N, K, s);
}


} // extern "C"
