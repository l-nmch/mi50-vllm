// dot4_w4a8_pg.cu -- dense W4A8 per-group GEMM for M > W4A8_GEMV_MAX_M  (gfx906 / Vega20)
//
// Role:  the PREFILL half of the single-layout W4A8 pair. It consumes the SAME
//        `_w4a8_b` lane-per-column tile as the shipped decode GEMV, so the model
//        needs ONE resident 4-bit weight layout instead of two.
//
//   C[m,n] = f16( ( sum_g ( sum_k A[m,k]*u4[n,k] - 8*rsg[m,g] ) * Ws[g,n] ) * As[m] * Bs[n] )
//
//   A    [M][K]         int8, NATURAL k order     (w4a8_act_quant_rsg output)
//   B    [K/32][N][16B] uint4 per (chunk,column)  (the _w4a8_b tile: 32 offset-binary nibbles per 16 B)
//   Ws   [K/128][N]     f16   per-(group, column) scale
//   rsg  [M][K/128]     int32 per-(row, group) activation rowsum
//   As   [M] f16,  Bs [N] f16
//   Requires K % 128 == 0.
//
// WHAT IS IDENTICAL TO dot4_gemm_pg (the W8A8 production GEMM)
//   * <TM,TN> tiles, 256 threads = 16 x 16, CM = 16*TM, CN = 16*TN
//   * sA[CM*33] / sB[CN*33] int32 with the 33-word bank pad
//   * the 32-step inner kk loop, the areg/breg rotation, and the sdot4 count
//   * per-group fp32 fold, ascending g, sequential (no K-split)
//
// WHAT CHANGES -- one step only, the global->LDS staging of B:
//   * B global traffic halves: 16 B now carries 32 weights, not 16.
//   * the staging expands each packed word into two int8 words,
//         lo = w & 0x0F0F0F0F ,  hi = (w >> 4) & 0x0F0F0F0F
//     and the tile's SINGLE_LAYOUT relabel makes lo||hi the NATURAL k order
//     (lo = e0..e3, hi = e4..e7), so the inner loop needs no change at all.
//   * nibbles stay UNSIGNED 0..15 (v_dot4_i32_i8 reads them as +0..+15, valid signed
//     int8); the -8 offset is applied once per group as -8*rsg[m,g]. No xor-bake.
//   * B is loaded COLUMN-FAST across the wave (consecutive lanes = consecutive N),
//     matching the tile's [chunk][N][16B] layout -> 1 KB contiguous per wave load.
//
// EPILOGUE ORDER (matches w4a8_gemv_*, so the two paths agree to <=1 ULP)
//   per group : part += (float)(acc - 8*rsg[m,g]) * Ws[g,n]    <- As NOT applied here
//   store     : C = part * As[m] * Bs[n]                       <- factored out, GEMV order
//
// Build: hipcc -O3 --offload-arch=gfx906 --shared -fPIC dot4_w4a8_pg.cu -o w4a8_pg.so
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define ASM_DOT4(out, a, b, acc)            \
    asm("v_dot4_i32_i8 %0, %1, %2, %3"      \
        : "=v"(out)                          \
        : "v"(a), "v"(b), "v"(acc))

#define LO_NIB 0x0F0F0F0Fu

template <int TM, int TN>
__global__ void dot4_w4a8_pg(const int8_t* __restrict__ A,
                             const uint4* __restrict__ B,    // [K/32][N][16B]
                             const __half* __restrict__ As,  // [M]
                             const __half* __restrict__ Bs,  // [N]
                             const __half* __restrict__ Ws,  // [K/128][N]
                             const int* __restrict__ rsg,    // [M][K/128]
                             __half* __restrict__ C,
                             int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    constexpr int CNSH = (TN == 4) ? 6 : 7;     // log2(CN) = 6 or 7
    const int bm = blockIdx.x * CM;
    const int bn = blockIdx.y * CN;
    const int tx = threadIdx.x;
    const int tm = tx >> 4;
    const int tn = tx & 15;

    __shared__ int sA[CM * 33];
    __shared__ int sB[CN * 33];

    const int Kq = K >> 2;
    const int G  = K >> 7;
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);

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

        // ---- A staging: unchanged from dot4_gemm_pg (16-byte quads per row)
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
        }

        // ---- B staging: THE CHANGE. One uint4 per (chunk, column) -> 8 int8 words.
        // Chunk c4 covers k 32*c4..32*c4+31 = sB words [8c4 .. 8c4+7].
        // Word j of the chunk (j=0..3) -> sB words 8c4+2j (lo: k 8j..8j+3)
        //                                          and 8c4+2j+1 (hi: k 8j+4..8j+7).
        for (int idx = tx; idx < CN * 4; idx += 256) {
            const int r   = idx & (CN - 1);
            const int c4  = idx >> CNSH;
            const int col = bn + r;
            uint4 p = (col < N) ? B[(long)(g * 4 + c4) * N + col]
                                : make_uint4(0u, 0u, 0u, 0u);
            const int lo0 = (int)( p.x        & LO_NIB);
            const int hi0 = (int)((p.x >> 4)  & LO_NIB);
            const int lo1 = (int)( p.y        & LO_NIB);
            const int hi1 = (int)((p.y >> 4)  & LO_NIB);
            const int lo2 = (int)( p.z        & LO_NIB);
            const int hi2 = (int)((p.z >> 4)  & LO_NIB);
            const int lo3 = (int)( p.w        & LO_NIB);
            const int hi3 = (int)((p.w >> 4)  & LO_NIB);
            int* dst = &sB[r * 33 + c4 * 8];
            *(int4*)dst       = make_int4(lo0, hi0, lo1, hi1);   // k 0..15 of the chunk
            *(int4*)(dst + 4) = make_int4(lo2, hi2, lo3, hi3);   // k 16..31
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

        // per-group fold: u4 -> signed via the activation rowsum, then the group scale.
        // As is deliberately NOT applied here (see EPILOGUE ORDER).
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int mr = bm + tm * TM + i;
            if (mr >= M) break;
            const int rgs = rsg[(long)mr * G + g];
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const int nc = bn + tn * TN + j;
                if (nc >= N) break;
                part[i][j] += (float)(acc[i][j] - 8 * rgs) *
                              __half2float(Ws[(long)g * N + nc]);
                acc[i][j] = 0;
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
            C[(long)(m0 + i) * N + n0 + j] =
                __float2half(part[i][j] * asi * __half2float(Bs[n0 + j]));
        }
    }
}

#define LAUNCH_W4A8_PG(SUF, TMv, TNv)                                      \
    extern "C" void w4a8_gemm_pg_##SUF(                                    \
        const void* A, const void* B, const void* As, const void* Bs,      \
        const void* Ws, const void* rsg, void* C,                          \
        int M, int N, int K, hipStream_t s) {                              \
        dot4_w4a8_pg<TMv, TNv><<<dim3((M + 16 * TMv - 1) / (16 * TMv),     \
                                      (N + 16 * TNv - 1) / (16 * TNv)),    \
                                 256, 0, s>>>(                             \
            (const int8_t*)A, (const uint4*)B, (const __half*)As,          \
            (const __half*)Bs, (const __half*)Ws, (const int*)rsg,         \
            (__half*)C, M, N, K);                                          \
    }

LAUNCH_W4A8_PG(44, 4, 4)
LAUNCH_W4A8_PG(84, 8, 4)
LAUNCH_W4A8_PG(48, 4, 8)
LAUNCH_W4A8_PG(88, 8, 8)

// dispatch introspection: which tile does a given M route to?
extern "C" int w4a8_pg_template_id(int M) {
    if (M <= 64) return 44;
    return 88;
}

extern "C" const char* w4a8_pg_version(void) { return "w4a8_pg/1 staging-unpack"; }
