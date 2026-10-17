// mgk_mlp_glue.cpp — fused b8 MLP built ON the stock dot4 kernels (attempt 8).
// Pipeline: stock dot4_act_quant -> stock dot4_gemv(gu) -> fused silu*up + per-row amax/127
// quant -> stock dot4_gemv(dn) -> f16 out. The GEMV math is bit-identical to stock by
// construction (same kernels, same tiled-B layout); the only change vs stock is that the
// silu+intermediate-quant happens in ONE fused kernel instead of two torch launches.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>

typedef int (*actq_fn)(const void*, void*, void*, int, int, hipStream_t);
typedef int (*gemv_fn)(const void*, const void*, const void*, const void*, void*, int, int, int, hipStream_t);

static actq_fn p_actq = nullptr;
static gemv_fn p_gemv = nullptr;

static int load_dot4() {
    if (p_gemv) return 0;
    void* h = dlopen("/usr/local/lib/dot4_serve.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("libdot4_serve.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return -1;
    p_actq = (actq_fn)dlsym(h, "dot4_act_quant_f16");
    p_gemv = (gemv_fn)dlsym(h, "dot4_gemv");
    return (p_actq && p_gemv) ? 0 : -2;
}

#define TB8 8
#define HID8 5120
#define MGU8 8704
#define MG8 4352
#define BLKQ 256

// silu(gate)*up in f16, then per-row amax/127 int8 quant (fork parity: __float2int_rn).
__global__ void silu_quant_kernel(const __half* __restrict__ gu, signed char* __restrict__ pq,
                                  __half* __restrict__ psc, int M, int N) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half* row = gu + (size_t)m * N;
    signed char* qrow = pq + (size_t)m * (N >> 1);   // product row is N/2 wide
    const int half_n = N >> 1;
    float amax = 0.f;
    for (int i = threadIdx.x; i < half_n; i += BLKQ) {
        const float g = __half2float(row[i]);
        const float u = __half2float(row[half_n + i]);
        const float s = g / (1.0f + __expf(-g));
        const float p = __half2float(__float2half(s * u));
        amax = fmaxf(amax, fabsf(p));
    }
    __shared__ float sh[BLKQ];
    sh[threadIdx.x] = amax; __syncthreads();
    for (int s = BLKQ / 2; s; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]); __syncthreads(); }
    const float scale = (sh[0] > 0.f) ? sh[0] / 127.f : 1.f;
    const float inv = 1.f / scale;
    if (threadIdx.x == 0) psc[m] = __float2half(scale);
    for (int i = threadIdx.x; i < half_n; i += BLKQ) {
        const float g = __half2float(row[i]);
        const float u = __half2float(row[half_n + i]);
        const float s = g / (1.0f + __expf(-g));
        const float p = __half2float(__float2half(s * u));
        qrow[i] = (signed char)__float2int_rn(p * inv);
    }
}

extern "C" int mgk_mlp_launch_glue(
        const void* x_f16, const void* wgu_tiled, const void* wgu_bs,
        const void* wdn_tiled, const void* wdn_bs,
        void* aq, void* asc, void* gu_f16, void* pq, void* psc, void* y_f16,
        void* stream) {
    if (load_dot4() != 0) return -10;
    hipStream_t s = (hipStream_t)stream;
    p_actq(x_f16, aq, asc, TB8, HID8, s);
    p_gemv(aq, wgu_tiled, asc, wgu_bs, gu_f16, TB8, MGU8, HID8, s);
    silu_quant_kernel<<<TB8, BLKQ, 0, s>>>((const __half*)gu_f16, (signed char*)pq, (__half*)psc, TB8, MGU8);
    p_gemv(pq, wdn_tiled, psc, wdn_bs, y_f16, TB8, HID8, MG8, s);
    return 0;
}
