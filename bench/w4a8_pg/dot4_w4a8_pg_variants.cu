// dot4_w4a8_pg_variants.cu — one file, each expert avenue as its own kernel, to measure them together.
//
//  V1: __launch_bounds__(256,WPB) + acc zeroed AFTER staging (acc dead across staging) + TIED asm
//      ("+v" so the compiler does not need a phantom out-register per dot)
//  V2: V1 + B staged PACKED in LDS (sB[CN*17], pure 16 B copy) and unpacked inside the kk loop
//      -> staging live-set ~4 like the reference; sB LDS halves; sB reads halve
//  CUR: the shipped structure (baseline A/B)
//
// A side: A is [M][K] int8, natural order. B: uint4 tile [K/32][N][16B], 32 offset-binary nibbles,
// single-layout relabel so lo||hi is natural k order.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define LO_NIB 0x0F0F0F0Fu
#define DOT_T(acc, a, b) \
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b))

// ---------------------------------------------------------------- V1: expanded sB, launch bounds, acc born late
template <int TM, int TN, int WPB>
__global__ void __launch_bounds__(256, WPB)
pg_v1(const int8_t* __restrict__ A, const uint4* __restrict__ B,
      const __half* __restrict__ As, const __half* __restrict__ Bs,
      const __half* __restrict__ Ws, const int* __restrict__ rsg,
      __half* __restrict__ C, int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    constexpr int CNSH = (TN == 4) ? 6 : 7;
    const int bm = blockIdx.x * CM, bn = blockIdx.y * CN;
    const int tx = threadIdx.x, tm = tx >> 4, tn = tx & 15;
    __shared__ int sA[CM * 33];
    __shared__ int sB[CN * 33];
    const int Kq = K >> 2, G = K >> 7;
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);

    int acc[TM][TN];
    float part[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) part[i][j] = 0.f;   // acc NOT initialised here (born after staging)
    int areg[TM], breg[TN], areg_n[TM], breg_n[TN];

    for (int g = 0; g < G; g++) {
        const int kt = g * 32;
        __syncthreads();
        for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
            int r = idx >> 3, q4 = (idx & 7) * 4;
            if (r < CM) {
                int row = bm + r;
                if (row < M) *(int4*)&sA[r * 33 + q4] = *(const int4*)&A32[(long)row * Kq + kt + q4];
                else         *(int4*)&sA[r * 33 + q4] = make_int4(0, 0, 0, 0);
            }
        }
        // two live temps per word, stored immediately (avenue: lower staging live-set)
        for (int idx = tx; idx < CN * 4; idx += 256) {
            const int r = idx & (CN - 1), c4 = idx >> CNSH;
            const int col = bn + r;
            uint4 p = (col < N) ? B[(long)(g * 4 + c4) * N + col] : make_uint4(0u, 0u, 0u, 0u);
            int* dst = &sB[r * 33 + c4 * 8];
            dst[0] = (int)(p.x & LO_NIB); dst[1] = (int)((p.x >> 4) & LO_NIB);
            dst[2] = (int)(p.y & LO_NIB); dst[3] = (int)((p.y >> 4) & LO_NIB);
            dst[4] = (int)(p.z & LO_NIB); dst[5] = (int)((p.z >> 4) & LO_NIB);
            dst[6] = (int)(p.w & LO_NIB); dst[7] = (int)((p.w >> 4) & LO_NIB);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++) acc[i][j] = 0;      // acc BORN here -> dead across staging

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
                for (int i = 0; i < TM; i++) areg_n[i] = sA[(tm * TM + i) * 33 + kk + 1];
#pragma unroll
                for (int j = 0; j < TN; j++) breg_n[j] = sB[(tn * TN + j) * 33 + kk + 1];
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) DOT_T(acc[i][j], areg[i], breg[j]);
        }
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int mr = bm + tm * TM + i;
            if (mr >= M) break;
            const int rgs = rsg[(long)mr * G + g];
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const int nc = bn + tn * TN + j;
                if (nc >= N) break;
                part[i][j] += (float)(acc[i][j] - 8 * rgs) * __half2float(Ws[(long)g * N + nc]);
            }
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
            C[(long)(m0 + i) * N + n0 + j] = __float2half(part[i][j] * asi * __half2float(Bs[n0 + j]));
        }
    }
}

// ---------------------------------------------------------------- V2: packed sB + unpack in the kk loop
template <int TM, int TN, int WPB>
__global__ void __launch_bounds__(256, WPB)
pg_v2(const int8_t* __restrict__ A, const uint4* __restrict__ B,
      const __half* __restrict__ As, const __half* __restrict__ Bs,
      const __half* __restrict__ Ws, const int* __restrict__ rsg,
      __half* __restrict__ C, int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    constexpr int CNSH = (TN == 4) ? 6 : 7;
    const int bm = blockIdx.x * CM, bn = blockIdx.y * CN;
    const int tx = threadIdx.x, tm = tx >> 4, tn = tx & 15;
    __shared__ int sA[CM * 33];
    __shared__ int sBp[CN * 17];                       // 16 packed words + 1 pad (HALF of CN*33)
    const int Kq = K >> 2, G = K >> 7;
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);

    int acc[TM][TN];
    float part[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) part[i][j] = 0.f;
    int areg0[TM], areg1[TM], breg[TN];

    for (int g = 0; g < G; g++) {
        const int kt = g * 32;
        __syncthreads();
        for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
            int r = idx >> 3, q4 = (idx & 7) * 4;
            if (r < CM) {
                int row = bm + r;
                if (row < M) *(int4*)&sA[r * 33 + q4] = *(const int4*)&A32[(long)row * Kq + kt + q4];
                else         *(int4*)&sA[r * 33 + q4] = make_int4(0, 0, 0, 0);
            }
        }
        // PURE 16 B COPY — no expansion, live-set = 1 uint4 (identical to the reference's staging shape)
        for (int idx = tx; idx < CN * 4; idx += 256) {
            const int r = idx & (CN - 1), c4 = idx >> CNSH;
            const int col = bn + r;
            *(uint4*)&sBp[r * 17 + c4 * 4] =
                (col < N) ? B[(long)(g * 4 + c4) * N + col] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++) acc[i][j] = 0;

        // 16 steps, each 8 k: a0 = k[8k..8k+3] (lo plane), a1 = k[8k+4..8k+7] (hi plane)
#pragma unroll 8
        for (int kk = 0; kk < 16; kk++) {
#pragma unroll
            for (int i = 0; i < TM; i++) {
                areg0[i] = sA[(tm * TM + i) * 33 + 2 * kk];
                areg1[i] = sA[(tm * TM + i) * 33 + 2 * kk + 1];
            }
#pragma unroll
            for (int j = 0; j < TN; j++) breg[j] = sBp[(tn * TN + j) * 17 + kk];
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const unsigned w = (unsigned)breg[j];
                const int lo = (int)(w & LO_NIB), hi = (int)((w >> 4) & LO_NIB);
#pragma unroll
                for (int i = 0; i < TM; i++) {
                    DOT_T(acc[i][j], areg0[i], lo);
                    DOT_T(acc[i][j], areg1[i], hi);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int mr = bm + tm * TM + i;
            if (mr >= M) break;
            const int rgs = rsg[(long)mr * G + g];
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const int nc = bn + tn * TN + j;
                if (nc >= N) break;
                part[i][j] += (float)(acc[i][j] - 8 * rgs) * __half2float(Ws[(long)g * N + nc]);
            }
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
            C[(long)(m0 + i) * N + n0 + j] = __float2half(part[i][j] * asi * __half2float(Bs[n0 + j]));
        }
    }
}

#define LAUNCH_V1(NAME, TMv, TNv, WPBv)                                       \
    extern "C" void pg_v1_##NAME(const void* A, const void* B, const void* As, \
        const void* Bs, const void* Ws, const void* rsg, void* C,              \
        int M, int N, int K, hipStream_t s) {                                  \
        pg_v1<TMv, TNv, WPBv><<<dim3((M + 16*TMv - 1)/(16*TMv),                \
                                     (N + 16*TNv - 1)/(16*TNv)), 256, 0, s>>>( \
            (const int8_t*)A, (const uint4*)B, (const __half*)As,              \
            (const __half*)Bs, (const __half*)Ws, (const int*)rsg,             \
            (__half*)C, M, N, K);                                              \
    }
#define LAUNCH_V2(NAME, TMv, TNv, WPBv)                                        \
    extern "C" void pg_v2_##NAME(const void* A, const void* B, const void* As,  \
        const void* Bs, const void* Ws, const void* rsg, void* C,               \
        int M, int N, int K, hipStream_t s) {                                   \
        pg_v2<TMv, TNv, WPBv><<<dim3((M + 16*TMv - 1)/(16*TMv),                 \
                                     (N + 16*TNv - 1)/(16*TNv)), 256, 0, s>>>(  \
            (const int8_t*)A, (const uint4*)B, (const __half*)(As),              \
            (const __half*)Bs, (const __half*)Ws, (const int*)rsg,              \
            (__half*)C, M, N, K);                                               \
    }

// V1: <4,4> 2 blk/CU · <8,4> 2 blk/CU · <8,8> 1 blk/CU
LAUNCH_V1(44, 4, 4, 2)
LAUNCH_V1(84, 8, 4, 2)
LAUNCH_V1(88, 8, 8, 1)
// V2 (packed sB): same three
LAUNCH_V2(44, 4, 4, 2)
LAUNCH_V2(84, 8, 4, 2)
LAUNCH_V2(88, 8, 8, 1)
