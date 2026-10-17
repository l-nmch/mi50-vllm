// launcher for mgk_gdn_spec_r (registers-resident state)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifndef KNAME
#define KNAME mgk_gdn_spec_r_kernel
#endif
#ifndef LNAME
#define LNAME mgk_gdn_spec_p_launch
#endif
#ifndef BV
#define BV 32
#endif
#ifndef NT
#define NT 256
#endif
#ifndef OCC
#define OCC 4
#endif
extern "C" __global__ void __launch_bounds__(NT, OCC) KNAME(
        const __half*, const __half*, const __half*, const __half*, const __half*,
        const float*, const float*, float*, __half*, const int*, const int*, const int*,
        int, int, int, int, int, float, int, int);
extern "C" int LNAME(
        const void* q, const void* k, const void* v, const void* a, const void* b,
        const void* A_log, const void* dt_bias, void* h, void* o,
        const void* cu, const void* idx, const void* nacc,
        int T, int H, int HV, int K, int V, float scale, int width, int nreq, int stride_slot, void* stream) {
    dim3 grid(HV, nreq, V / BV);
    KNAME<<<grid, NT, 0, (hipStream_t)stream>>>(
        (const __half*)q, (const __half*)k, (const __half*)v, (const __half*)a, (const __half*)b,
        (const float*)A_log, (const float*)dt_bias, (float*)h, (__half*)o,
        (const int*)cu, (const int*)idx, (const int*)nacc, T, H, HV, K, V, scale, width, stride_slot);
    return (int)hipGetLastError();
}
