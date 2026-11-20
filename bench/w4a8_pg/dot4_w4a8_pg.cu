// dot4_w4a8_pg.cu -- dense W4A8 per-group GEMM  (gfx906 / Vega20)
//
// Role: the PREFILL half of the single-layout W4A8 pair. It consumes the same `_w4a8_b`
// lane-per-column tile as the decode GEMV, so the model needs ONE resident 4-bit layout.
//
//   C[m,n] = f16( ( sum_g ( sum_k A[m,k]*u4[n,k] - 8*rsg[m,g] ) * Ws[g,n] ) * As[m] * Bs[n] )
//
//   A   [M][K] int8 natural order   (w4a8_act_quant_rsg output)
//   B   [K/32][N][16B] uint4 tile   (32 offset-binary nibbles per 16 B)
//   Ws  [K/128][N] f16 per-(group,column) scale | rsg [M][K/128] int32 | As [M] f16 | Bs [N] f16
//   Requires K % 128 == 0.
//
// PERFORMANCE -- measured head-to-head 2026-11-20, one process, same flags, M=2048 K=5120 N=8704:
//     this kernel <4,4>                 10.94 ms   8.35 TMAC/s   <-- what ships
//     W8A8 dot4_gemm_pg <4,4> (ref)     21.82 ms   4.18 TMAC/s
//     W8A8 dot4_gemm_pg <8,8> (ref)    142.74 ms   0.64 TMAC/s
//     previous version of this, <8,8>  138.18 ms   0.66 TMAC/s
// The reference's <8,8> is *equally broken* -- <8,8> at 256 threads does not fit any 64-VGPR
// budget, ours or theirs. The earlier "39x slower than the reference" was against a number
// that had never been measured (a TOPS/TMAC/s unit slip on the reference's documented figure).
//
// THREE CHANGES took this kernel from 138 ms to 10.94 ms (each measured in a variant sweep):
//   1. __launch_bounds__(256, N). Without it HIP assumes 1024 threads/block and AMDGPU LLVM
//      caps the kernel at 64 VGPRs -- every tile reported vgpr=64 -- which pushes the 64-word
//      accumulator array into scratch and costs a scratch round-trip PER sdot4.
//   2. acc[] is zeroed AFTER the staging block. Zeroing it once before the g loop makes it
//      live ACROSS staging, so the staging temporaries stack on top of 128 live accumulator
//      words and the allocator demotes acc. Dead-across-staging costs nothing.
//   3. The dot's accumulator operand is TIED -- asm("... %0,%1,%2,%0" : "+v"(acc) : ...).
//      The untied "=v"(out) / "v"(acc) form makes the compiler materialise a phantom
//      out-register and copy acc in and out around every dot.
//   Staging also stores two live temps per word instead of holding all 8 extracted ints.
//   (A packed-sB + in-loop-unpack variant was measured too: 11.46 ms -- not worth it.)
//
// EPILOGUE ORDER matches w4a8_gemv_*: fold (acc - 8*rsg)*Ws per group, then * As * Bs at the
// store, so the two consumers agree to <=1 ULP. The integer path is exact -- maxdiff 0 against
// an fp64 reference, and act_quant_rsg's rsg is exactly sum(int8 A) over each 128-group.
//
// Build: /opt/rocm/bin/hipcc -O3 --offload-arch=gfx906 --shared -fPIC dot4_w4a8_pg.cu -o w4a8_pg.so
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define LO_NIB 0x0F0F0F0Fu
// tied accumulator: no phantom out-register, no acc copy per dot
#define ASM_DOT4_T(acc, a, b) \
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b))

template <int TM, int TN, int WPB>
__global__ void __launch_bounds__(256, WPB)
dot4_w4a8_pg(const int8_t* __restrict__ A,
             const uint4* __restrict__ B,    // [K/32][N][16B]
             const __half* __restrict__ As,  // [M]
             const __half* __restrict__ Bs,  // [N]
             const __half* __restrict__ Ws,  // [K/128][N]
             const int* __restrict__ rsg,    // [M][K/128]
             __half* __restrict__ C,
             int M, int N, int K) {
    const int CM = 16 * TM, CN = 16 * TN;
    constexpr int CNSH = (TN == 4) ? 6 : 7;      // log2(CN): 64 or 128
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
        for (int j = 0; j < TN; j++) part[i][j] = 0.f;   // acc is NOT born here -- see below
    int areg[TM], breg[TN], areg_n[TM], breg_n[TN];

    for (int g = 0; g < G; g++) {
        const int kt = g * 32;
        __syncthreads();

        // ---- A staging (unchanged from the W8A8 reference: 16-byte quads per row)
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

        // ---- B staging: one uint4 per (chunk, column) -> 8 int8 words.
        // Chunk c4 covers k 32*c4..32*c4+31 = sB words [8c4 .. 8c4+7]; word j of the chunk
        // (j=0..3) -> sB 8c4+2j (lo: k 8j..8j+3) and 8c4+2j+1 (hi: k 8j+4..8j+7). The tile's
        // SINGLE_LAYOUT relabel makes lo||hi the natural k order, so the kk loop is untouched.
        // Two live temps per word, stored immediately.
        for (int idx = tx; idx < CN * 4; idx += 256) {
            const int r   = idx & (CN - 1);
            const int c4  = idx >> CNSH;
            const int col = bn + r;
            uint4 p = (col < N) ? B[(long)(g * 4 + c4) * N + col]
                                : make_uint4(0u, 0u, 0u, 0u);
            int* dst = &sB[r * 33 + c4 * 8];
            dst[0] = (int)( p.x        & LO_NIB);  dst[1] = (int)((p.x >> 4) & LO_NIB);
            dst[2] = (int)( p.y        & LO_NIB);  dst[3] = (int)((p.y >> 4) & LO_NIB);
            dst[4] = (int)( p.z        & LO_NIB);  dst[5] = (int)((p.z >> 4) & LO_NIB);
            dst[6] = (int)( p.w        & LO_NIB);  dst[7] = (int)((p.w >> 4) & LO_NIB);
        }
        __syncthreads();

        // acc is BORN here: dead across staging, so the staging live-set does not add to the
        // accumulator pressure that decide whether acc lives in VGPRs.
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++) acc[i][j] = 0;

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
                    ASM_DOT4_T(acc[i][j], areg[i], breg[j]);
        }

        // per-group fold: u4 -> signed via the activation rowsum, then the group scale.
        // As stays out of here (applied once at the store, matching the GEMV's rounding).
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

#define LAUNCH_W4A8_PG(SUF, TMv, TNv, WPBv)                                 \
    extern "C" void w4a8_gemm_pg_##SUF(                                    \
        const void* A, const void* B, const void* As, const void* Bs,      \
        const void* Ws, const void* rsg, void* C,                          \
        int M, int N, int K, hipStream_t s) {                              \
        dot4_w4a8_pg<TMv, TNv, WPBv><<<dim3((M + 16 * TMv - 1) / (16 * TMv),\
                                             (N + 16 * TNv - 1) / (16 * TNv)),\
                                        256, 0, s>>>(                       \
            (const int8_t*)A, (const uint4*)B, (const __half*)As,          \
            (const __half*)Bs, (const __half*)Ws, (const int*)rsg,         \
            (__half*)C, M, N, K);                                          \
    }

LAUNCH_W4A8_PG(44, 4, 4, 2)
LAUNCH_W4A8_PG(84, 8, 4, 2)
LAUNCH_W4A8_PG(48, 4, 8, 2)
LAUNCH_W4A8_PG(88, 8, 8, 1)

// <4,4> was the fastest tile measured -- ours *and* the W8A8 reference's -- at both
// M=2048 (10.94 vs 21.82 ms) and M=512/N=17408 (5.20 vs 8.76 ms), so it serves all M.
extern "C" int w4a8_pg_template_id(int M) { (void)M; return 44; }

extern "C" const char* w4a8_pg_version(void) {
    return "w4a8_pg/2 launch-bounds + acc-late + tied-asm";
}
