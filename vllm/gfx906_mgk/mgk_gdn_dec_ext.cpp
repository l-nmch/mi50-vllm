// mgk_gdn_dec_ext.cpp — launcher for the gfx906 GDN recurrent decode kernel.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
extern "C" __global__ void mgk_gdn_dec_kernel(
        const __half*, const __half*, const __half*, const float*, const float*,
        float*, __half*, const int*, int, int, int, int, int, float, int);

extern "C" int mgk_gdn_dec_launch(
        const void* mixed_qkv, const void* a, const void* b,
        const void* A_log, const void* dt_bias,
        void* h, void* o, const void* state_idx,
        int B, int H, int HV, int K, int V, float scale, int l2norm, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    dim3 grid(HV, B);
    mgk_gdn_dec_kernel<<<grid, 256, 0, s>>>(
        (const __half*)mixed_qkv, (const __half*)a, (const __half*)b,
        (const float*)A_log, (const float*)dt_bias,
        (float*)h, (__half*)o, (const int*)state_idx,
        B, H, HV, K, V, scale, l2norm);
    hipError_t e = hipGetLastError();
    return (int)e;
}
