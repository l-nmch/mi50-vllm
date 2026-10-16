// mgk_mlp_smoke.cpp — launch-path smoke for the mgk rail (no correctness; the numeric
// gate runs in the vehicle/poisoned checker). Allocates the exact mlp_layer3 buffer set,
// launches once, verifies hipSuccess + device sync.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" int mgk_mlp_launch(const void* h8, const void* lnf, void* tmp8,
                              void* xq, const void* wgu, const void* wgu_z, const void* wgu_s,
                              const void* wdn, const void* wdn_z, const void* wdn_s,
                              void* gu8, void* y8, void* pq8, void* xs16, void* xsp16,
                              void* stream);

#define A(sz, v) { if (hipMalloc(&v, sz) != hipSuccess) { printf("malloc fail %s\n", #v); return 1; } if (hipMemset(v, 0, sz) != hipSuccess) { printf("memset fail %s\n", #v); return 1; } }

int main() {
    void *h8, *tmp8, *xq, *wgu, *wguz, *wgus, *wdn, *wdnz, *wdns, *gu8, *y8, *pq, *xs16, *xsp16;
    A(8*5120*4, h8); A(8*5120*4, tmp8); A(8*5120, xq);
    A((size_t)8704*5120, wgu); A(40*8704, wguz); A(40*8704*4, wgus);
    A((size_t)5120*4352, wdn); A(34*5120, wdnz); A(34*5120*4, wdns);
    A(8*8704*4, gu8); A(8*5120*4, y8); A(8*4352, pq);
    A(8*320*4, xs16); A(8*272*4, xsp16);
    int e = mgk_mlp_launch(h8, NULL, tmp8, xq, wgu, wguz, wgus, wdn, wdnz, wdns,
                           gu8, y8, pq, xs16, xsp16, (void*)0);
    if (e != 0) { printf("launch FAILED: %d %s\n", e, hipGetErrorString((hipError_t)e)); return 1; }
    if (hipDeviceSynchronize() != hipSuccess) { printf("sync FAILED\n"); return 1; }
    printf("MGK_MLP_LAUNCH_OK\n");
    return 0;
}
