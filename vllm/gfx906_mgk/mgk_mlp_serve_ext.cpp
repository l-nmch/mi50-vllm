// mgk_mlp_serve_ext.cpp — servable wrapper for mlp_layer3 (mgk port rail, stage 2).
//
// Kernel source of truth: megakernel-proto/mlp_layer3.hip (verified bit-exact in the
// standalone vehicle gates). This wrapper exposes the kernel as an extern "C" entry
// taking raw device pointers + a stream, so the python rail (vllm/gfx906_mgk/mgk.py)
// can CDLL-load it and call it from a serving forward with torch-owned buffers.
#include <hip/hip_runtime.h>

// Forward decl of the kernel (defined in kernels/mgk_mlp_kernel.hip; compiled as a
// separate TU in the same link). Signature must match EXACTLY.
__global__ void __launch_bounds__(256, 2) mlp_layer3(
        const float* __restrict__ h8, const float* __restrict__ lnf, float* __restrict__ tmp8,
        signed char* __restrict__ xq, const signed char* __restrict__ wgu,
        const signed char* __restrict__ wgu_z, const float* __restrict__ wgu_s,
        const signed char* __restrict__ wdn, const signed char* __restrict__ wdn_z,
        const float* __restrict__ wdn_s,
        float* __restrict__ gu8, float* __restrict__ y8, signed char* __restrict__ pq8,
        int* __restrict__ xs16, int* __restrict__ xsp16);

extern "C" {
// Launch mlp_layer3 on the caller's stream. Returns the hipError_t of the launch.
// Buffers are raw device pointers owned by the caller (torch tensors in serving).
int mgk_mlp_launch(const void* h8, const void* lnf, void* tmp8,
                   void* xq,
                   const void* wgu, const void* wgu_z, const void* wgu_s,
                   const void* wdn, const void* wdn_z, const void* wdn_s,
                   void* gu8, void* y8, void* pq8, void* xs16, void* xsp16,
                   void* stream) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    mlp_layer3<<<120, 256, 0, s>>>(
        (const float*)h8, (const float*)lnf, (float*)tmp8,
        (signed char*)xq,
        (const signed char*)wgu, (const signed char*)wgu_z, (const float*)wgu_s,
        (const signed char*)wdn, (const signed char*)wdn_z, (const float*)wdn_s,
        (float*)gu8, (float*)y8, (signed char*)pq8, (int*)xs16, (int*)xsp16);
    return (int)hipGetLastError();
}
}
