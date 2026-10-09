// dot4 GEMV v2 (corrected): skinny decode path for gfx906 (MI50 / Vega 20),
// M <= 8. Reads the SAME col-mode dot4 layout as dot4_gemm_44
// (../dot4_serve/dot4_serve.cu):
//   A [M,K] i8 (K-fast) + As [M] f16 (per-row scale)   -- dot4_act_quant_f16
//   B [N,K] i8 (K-fast) + Bs [N] f16 (per-column scale) -- _dot4_b/_dot4_bs
//   C [M,N] f16  =  (sum_k A[m,k]*B[n,k]) * As[m] * Bs[n]
//
// v2 vs v1: v1 staged ALL of A in LDS (sA[M][MAXKQ] = 40KB @ M=8) -> 1 block/CU
// -> M=8 was 9x slower than M=1. v2 reads A into REGISTERS (reused across the
// block's COLS columns) so LDS is only the M*COLS reduce buffer -> many
// blocks/CU. B is streamed from global exactly once per (col, quad).
//
// Correctness note (the bug this revision fixes): the per-thread partial must
// be [M][COLS] (one accumulator per output element), NOT [M] — collapsing the
// column dimension sums all of the block's B rows into one value (constant
// per-row offsets in the micro test).
//
// gfx906 constraints (from dot4_serve.cu + ISA page): NO __shfl (HW-exc 0x1016)
// -> LDS reduce; NO dynamic-shared opt-in (invalid-arg on this stack) -> static;
// v_dot4_i32_i8 inner (4 int8 MACs/VALU).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define ASM_DOT4(out, a, b, acc)            \
    asm("v_dot4_i32_i8 %0, %1, %2, %3"      \
        : "=v"(out)                          \
        : "v"(a), "v"(b), "v"(acc))

#define BLOCK 256   // threads per block

// M = activation rows this instantiation handles; COLS = output columns per
// block (grid.x = N/COLS). M*COLS == 8 keeps the accumulator array bounded.
template <int M, int COLS>
__global__ void dot4_gemv(const int8_t* __restrict__ A,
                          const int8_t* __restrict__ B,
                          const __half* __restrict__ As,  // [M]
                          const __half* __restrict__ Bs,  // [N]
                          __half* __restrict__ C,         // [M,N]
                          int Mact, int N, int K) {
    const int Kq = K >> 2;
    const int tx = threadIdx.x;
    const int n0 = blockIdx.x * COLS;
    const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
    const int32_t* B32 = reinterpret_cast<const int32_t*>(B);

    __shared__ int spart[M * COLS * BLOCK];
    int32_t partial[M * COLS];
#pragma unroll
    for (int i = 0; i < M * COLS; i++) partial[i] = 0;

    // K-split: thread tx handles quads tx, tx+256, ...
    for (int qt = tx; qt < Kq; qt += BLOCK) {
        int32_t areg[M];
#pragma unroll
        for (int m = 0; m < M; m++) areg[m] = A32[(long)m * Kq + qt];
#pragma unroll
        for (int cn = 0; cn < COLS; cn++) {
            const int n = n0 + cn;
            if (n >= N) break;
            const int32_t bq = B32[(long)n * Kq + qt];
#pragma unroll
            for (int m = 0; m < M; m++)
                ASM_DOT4(partial[cn * M + m], areg[m], bq, partial[cn * M + m]);
        }
    }

    // ---- LDS block reduce of partial[M*COLS] (no __shfl) ----
#pragma unroll
    for (int i = 0; i < M * COLS; i++) spart[i * BLOCK + tx] = partial[i];
    __syncthreads();
    if (tx < 4) {
        int32_t v[M * COLS];
#pragma unroll
        for (int i = 0; i < M * COLS; i++) v[i] = 0;
        for (int j = tx; j < BLOCK; j += 4)
#pragma unroll
            for (int i = 0; i < M * COLS; i++) v[i] += spart[i * BLOCK + j];
#pragma unroll
        for (int i = 0; i < M * COLS; i++) spart[i * BLOCK + tx] = v[i];
    }
    __syncthreads();
    if (tx == 0) {
#pragma unroll
        for (int cn = 0; cn < COLS; cn++) {
            const int n = n0 + cn;
            if (n >= N) break;
            const float bsn = __half2float(Bs[n]);
#pragma unroll
            for (int m = 0; m < M; m++) {
                int32_t s = 0;
                #pragma unroll
                for (int j = 0; j < 4; j++) s += spart[(cn * M + m) * BLOCK + j];
                if (m < Mact)
                    C[(long)m * N + n] =
                        __float2half((float)s * __half2float(As[m]) * bsn);
            }
        }
    }
}

#define LAUNCH_GEMV(MV, CV)                                                \
    extern "C" void dot4_gemv_m##MV(const void* A, const void* B,         \
                                    const void* As, const void* Bs,       \
                                    void* C, int M, int N, int K,         \
                                    hipStream_t s) {                      \
        dim3 grid((N + CV - 1) / CV);                                     \
        dot4_gemv<MV, CV><<<grid, BLOCK, 0, s>>>(                         \
            (const int8_t*)A, (const int8_t*)B, (const __half*)As,        \
            (const __half*)Bs, (__half*)C, M, N, K);                      \
    }

// M*COLS kept small; grid.x = N/COLS. More blocks (smaller COLS) = better
// MI50 latency hiding for M=1 (M=1/COLS=8 gave only 512 blocks -> 94us dip).
LAUNCH_GEMV(1, 2)
LAUNCH_GEMV(2, 4)
LAUNCH_GEMV(4, 2)
LAUNCH_GEMV(8, 1)

extern "C" void dot4_gemv(const void* A, const void* B, const void* As,
                          const void* Bs, void* C, int M, int N, int K,
                          hipStream_t s) {
    if (M <= 1) dot4_gemv_m1(A, B, As, Bs, C, M, N, K, s);
    else if (M <= 2) dot4_gemv_m2(A, B, As, Bs, C, M, N, K, s);
    else if (M <= 4) dot4_gemv_m4(A, B, As, Bs, C, M, N, K, s);
    else dot4_gemv_m8(A, B, As, Bs, C, M, N, K, s);
}