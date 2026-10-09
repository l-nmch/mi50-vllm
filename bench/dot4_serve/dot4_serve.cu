// dot4_gemm v3: per-token/per-channel W8A8 — full-K int32 accumulation,
// single epilogue scale. c[m,n] = acc_i32[m,n] * a_s[m] * b_s[n].
// A [M,K] i8 (per-token scale), K-fast. B = TILED canonical [K/16][N][16B]
// (per-column scale), zp-pre-applied signed quads. Epilogue-only rescale frees the
// fp32 accumulator array -> big register tiles viable.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define ASM_DOT4(out, a, b, acc)            \
    asm("v_dot4_i32_i8 %0, %1, %2, %3"      \
        : "=v"(out)                          \
        : "v"(a), "v"(b), "v"(acc))

template <int TM, int TN>
__global__ void dot4_gemm(const int8_t* __restrict__ A,
                          const int8_t* __restrict__ B,
                          const __half* __restrict__ As,  // [M]
                          const __half* __restrict__ Bs,  // [N]
                          __half* __restrict__ C,
                          int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    const int bm = blockIdx.x * CM;
    const int bn = blockIdx.y * CN;
    const int tx = threadIdx.x;
    const int tm = tx >> 4;
    const int tn = tx & 15;

    __shared__ int sA[CM * 33];
    __shared__ int sB[CN * 33];

    const int Kq = K >> 2;
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
    // B = TILED canonical layout [K/16][N][16B]: 16B block (kc,n) at int4 index kc*N+n
    const int4* Bt4 = reinterpret_cast<const int4*>(B);

    int acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;

    int areg[TM], breg[TN], areg_n[TM], breg_n[TN];

    for (int kt = 0; kt < Kq; kt += 32) {
        __syncthreads();
        // vectorized: each thread moves 16B (int4 = 4 quads) per load
        for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
            int r = idx >> 3, q4 = (idx & 7) * 4;
            if (r < CM) {
                int row = bm + r;
                if (row < M) {
                    *(int4*)&sA[r * 33 + q4] =
                        *(const int4*)&A32[(long)row * Kq + kt + q4];
                } else {
                    *(int4*)&sA[r * 33 + q4] = make_int4(0, 0, 0, 0);
                }
            }
            if (r < CN) {
                int col = bn + r;
                if (col < N) {
                    const long kc = (long)((kt + q4) >> 2);
                    *(int4*)&sB[r * 33 + q4] = Bt4[kc * N + col];
                } else {
                    *(int4*)&sB[r * 33 + q4] = make_int4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < TM; i++)
            areg_n[i] = sA[(tm * TM + i) * 33 + 0];
#pragma unroll
        for (int j = 0; j < TN; j++)
            breg_n[j] = sB[(tn * TN + j) * 33 + 0];

#pragma unroll 16
        for (int kk = 0; kk < 32; kk++) {
#pragma unroll
            for (int i = 0; i < TM; i++) areg[i] = areg_n[i];
#pragma unroll
            for (int j = 0; j < TN; j++) breg[j] = breg_n[j];
            if (kk + 1 < 32) {
#pragma unroll
                for (int i = 0; i < TM; i++)
                    areg_n[i] = sA[(tm * TM + i) * 33 + kk + 1];
#pragma unroll
                for (int j = 0; j < TN; j++)
                    breg_n[j] = sB[(tn * TN + j) * 33 + kk + 1];
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++)
                    ASM_DOT4(acc[i][j], areg[i], breg[j], acc[i][j]);
        }
    }

    const int m0 = bm + tm * TM, n0 = bn + tn * TN;
#pragma unroll
    for (int i = 0; i < TM; i++) {
        if (m0 + i >= M) break;
        const float asi = __half2float(As[m0 + i]);
#pragma unroll
        for (int j = 0; j < TN; j++) {
            if (n0 + j >= N) break;
            const float bsj = __half2float(Bs[n0 + j]);
            C[(long)(m0 + i) * N + n0 + j] =
                __float2half((float)acc[i][j] * asi * bsj);
        }
    }
}

#define LAUNCH(SUF, TMv, TNv)                                          \
    extern "C" void dot4_gemm_##SUF(const void* A, const void* B,      \
                                    const void* As, const void* Bs,    \
                                    void* C, int M, int N, int K,      \
                                    hipStream_t s) {                   \
        dot4_gemm<TMv, TNv><<<dim3((M + 16 * TMv - 1) / (16 * TMv),    \
                                  (N + 16 * TNv - 1) / (16 * TNv)),    \
                             256, 0, s>>>(                             \
            (const int8_t*)A, (const int8_t*)B, (const __half*)As,     \
            (const __half*)Bs, (__half*)C, M, N, K);                   \
    }

LAUNCH(44, 4, 4)
LAUNCH(84, 8, 4)

// --- appended from dot4_pg: act-quant + exact per-group GEMM (LDS-reduce shfl-free) ---
// ---------------------------------------------------------------------------
// Act quant: x [M,K] f16 -> aq [M,K] i8 (K-fast, zp-free symmetric) + As [M] f16
// One block (256 thr) per row. Pass 1: row max-abs. Pass 2: quantize.
// ---------------------------------------------------------------------------
__global__ void dot4_act_quant(const __half* __restrict__ X,
                               int8_t* __restrict__ AQ,
                               __half* __restrict__ AS,
                               int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half* xrow = X + (long)m * K;
    int8_t* arow = AQ + (long)m * K;
    const int tx = threadIdx.x;

    // 16B-aligned vector: 8 f16 per thread per step (store side: 8 i8 = int2 @ 8B)
    float rmax = 0.f;
    const int K8 = K >> 3;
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
    // block reduce max — LDS-based, NO __shfl (shfl faults HW-exc 0x1016 on this
    // gfx906/ROCm7.2 stack), and wavefront-size-agnostic (gfx906 wavefront = 64)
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
    // scale so that max maps to 127; guard zero rows
    const float scale = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
    const float inv = 1.f / scale;
    if (tx == 0) AS[m] = __float2half(scale);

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
        *(int2*)(arow + i * 8) = *(const int2*)q;  // 8B store @ 8B-aligned
    }
}

// ---------------------------------------------------------------------------
// Per-group dot4 GEMM
// ---------------------------------------------------------------------------
template <int TM, int TN>
__global__ void dot4_gemm_pg(const int8_t* __restrict__ A,
                             const int8_t* __restrict__ B,
                             const __half* __restrict__ As,   // [M]
                             const __half* __restrict__ Bs,   // [K/128, N]
                             __half* __restrict__ C,
                             int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    const int bm = blockIdx.x * CM;
    const int bn = blockIdx.y * CN;
    const int tx = threadIdx.x;
    const int tm = tx >> 4;
    const int tn = tx & 15;

    __shared__ int sA[CM * 33];
    __shared__ int sB[CN * 33];

    const int Kq = K >> 2;          // quads per row
    const int G = K >> 7;           // groups (128 = 32 quads)
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
    const int4* Bt4 = reinterpret_cast<const int4*>(B);  // TILED [K/16][N][16B]

    int acc[TM][TN];
    float part[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) { acc[i][j] = 0; part[i][j] = 0.f; }

    int areg[TM], breg[TN], areg_n[TM], breg_n[TN];

    for (int g = 0; g < G; g++) {
        const int kt = g * 32;
        __syncthreads();
        for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
            int r = idx >> 3, q4 = (idx & 7) * 4;
            if (r < CM) {
                int row = bm + r;
                if (row < M)
                    *(int4*)&sA[r * 33 + q4] =
                        *(const int4*)&A32[(long)row * Kq + kt + q4];
                else
                    *(int4*)&sA[r * 33 + q4] = make_int4(0, 0, 0, 0);
            }
            if (r < CN) {
                int col = bn + r;
                if (col < N) {
                    const long kc = (long)((kt + q4) >> 2);
                    *(int4*)&sB[r * 33 + q4] = Bt4[kc * N + col];
                } else
                    *(int4*)&sB[r * 33 + q4] = make_int4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < TM; i++) areg_n[i] = sA[(tm * TM + i) * 33 + 0];
#pragma unroll
        for (int j = 0; j < TN; j++) breg_n[j] = sB[(tn * TN + j) * 33 + 0];

#pragma unroll 16
        for (int kk = 0; kk < 32; kk++) {
#pragma unroll
            for (int i = 0; i < TM; i++) areg[i] = areg_n[i];
#pragma unroll
            for (int j = 0; j < TN; j++) breg[j] = breg_n[j];
            if (kk + 1 < 32) {
#pragma unroll
                for (int i = 0; i < TM; i++)
                    areg_n[i] = sA[(tm * TM + i) * 33 + kk + 1];
#pragma unroll
                for (int j = 0; j < TN; j++)
                    breg_n[j] = sB[(tn * TN + j) * 33 + kk + 1];
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++)
                    ASM_DOT4(acc[i][j], areg[i], breg[j], acc[i][j]);
        }
        // per-group fold: part += acc * As[m] * Bs[g,n]
        const float* bs_g = reinterpret_cast<const float*>(Bs) + g * N;
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int mr = bm + tm * TM + i;
            if (mr >= M) break;
            const float asi = __half2float(As[mr]);
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const int nc = bn + tn * TN + j;
                if (nc >= N) break;
                part[i][j] += (float)acc[i][j] * asi *
                              __half2float(Bs[(long)g * N + nc]);
                (void)bs_g;
                acc[i][j] = 0;
            }
        }
    }

    const int m0 = bm + tm * TM, n0 = bn + tn * TN;
#pragma unroll
    for (int i = 0; i < TM; i++) {
        if (m0 + i >= M) break;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            if (n0 + j >= N) break;
            C[(long)(m0 + i) * N + n0 + j] = __float2half(part[i][j]);
        }
    }
}

#define LAUNCH_PG(SUF, TMv, TNv)                                          \
    extern "C" void dot4_pg_##SUF(const void* A, const void* B,          \
                                  const void* As, const void* Bs,        \
                                  void* C, int M, int N, int K,          \
                                  hipStream_t s) {                       \
        dot4_gemm_pg<TMv, TNv><<<dim3((M + 16 * TMv - 1) / (16 * TMv),   \
                                      (N + 16 * TNv - 1) / (16 * TNv)),  \
                                 256, 0, s>>>(                           \
            (const int8_t*)A, (const int8_t*)B, (const __half*)As,       \
            (const __half*)Bs, (__half*)C, M, N, K);                     \
    }

LAUNCH_PG(44, 4, 4)
LAUNCH_PG(84, 8, 4)
LAUNCH_PG(48, 4, 8)
LAUNCH_PG(88, 8, 8)
LAUNCH_PG(168, 16, 8)

extern "C" void dot4_act_quant_f16(const void* X, void* AQ, void* AS,
                                   int M, int K, hipStream_t s) {
    dot4_act_quant<<<dim3(M), 256, 0, s>>>((const __half*)X, (int8_t*)AQ,
                                           (__half*)AS, M, K);
}