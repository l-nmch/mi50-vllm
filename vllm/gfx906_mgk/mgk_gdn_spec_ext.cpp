// mgk_gdn_spec_ext.cpp — launcher for the gfx906 GDN spec-verify kernel.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
extern "C" __global__ void mgk_gdn_spec_kernel(
        const __half*, const __half*, const __half*, const __half*, const __half*,
        const float*, const float*, float*, __half*, const int*, const int*, const int*,
        int, int, int, int, int, float, int, int);

extern "C" int mgk_gdn_spec_launch(
        const void* q, const void* k, const void* v, const void* a, const void* b,
        const void* A_log, const void* dt_bias, void* h, void* o,
        const void* cu_seqlens, const void* ssm_idx, const void* nacc,
        int T, int H, int HV, int K, int V, float scale, int width, int nreq, int stride_slot, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    dim3 grid(HV, nreq);
    mgk_gdn_spec_kernel<<<grid, 256, 0, s>>>(
        (const __half*)q, (const __half*)k, (const __half*)v, (const __half*)a, (const __half*)b,
        (const float*)A_log, (const float*)dt_bias, (float*)h, (__half*)o,
        (const int*)cu_seqlens, (const int*)ssm_idx, (const int*)nacc,
        T, H, HV, K, V, scale, width, stride_slot);
    return (int)hipGetLastError();
}
