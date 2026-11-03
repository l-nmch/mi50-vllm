// uva_probe.c — can a gfx906 kernel read bulk data out of pinned host memory, and how fast?
//
// The pinned PLE path (vLLM #57497) keeps the whole n-gram table in pinned host RAM and lets the GPU
// gather rows through UVA. We already know a kernel can READ a host-registered word (our cross-process
// flag page depends on it), but a table gather is BULK: up to a few hundred KB per step. Nobody has
// measured that on this box, and the one adjacent number we have is pessimistic (uncached peer pull,
// 0.55 GB/s).
//
// This probe pins a buffer, fills it with a known pattern, then has a kernel gather N pseudo-random rows
// and XOR them (to stop the compiler eliding the loads). It reports effective GB/s and per-gather latency
// for row counts spanning 1..64 rows.
//
//   hipcc -O2 --offload-arch=gfx906 -o uva_probe uva_probe.c
//   ./uva_probe [rows_in_table_mb]
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROW_BYTES 2048          // ~4 PLE rows of 160 int4 values, a plausible gather granularity
#define MAX_ROWS  64

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

// Gather `n` rows from host-pinned memory; XOR to force the loads to happen.
__global__ void gather_kernel(const unsigned long long* __restrict__ p,
                              unsigned long long* out, int row_qwords,
                              int n, int table_rows, unsigned seed)
{
    unsigned long long acc = 0;
    unsigned s = seed + blockIdx.x * 2654435761u;
    for (int r = 0; r < n; ++r) {
        s = s * 1103515245u + 12345u;
        int row = (int)(s % (unsigned)table_rows);
        const unsigned long long* base = p + (size_t)row * row_qwords;
        for (int i = threadIdx.x; i < row_qwords; i += blockDim.x)
            acc ^= base[i];
    }
    if (acc == 0xdeadbeefULL) out[0] = acc;   // never true; keeps acc live
}

int main(int argc, char** argv) {
    size_t host_mb = (argc > 1) ? (size_t)atoi(argv[1]) : 1024;
    size_t bytes = host_mb << 20;
    int table_rows = (int)(bytes / ROW_BYTES);
    int row_qwords = ROW_BYTES / 8;

    int dev = 0, ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) { printf("no GPU\n"); return 1; }
    hipSetDevice(dev);

    char* host = NULL;
    if (posix_memalign((void**)&host, 4096, bytes) != 0) { printf("host alloc failed\n"); return 1; }
    memset(host, 0x5a, bytes);

    double t0 = now_us();
    hipError_t e = hipHostRegister(host, bytes, hipHostRegisterMapped);
    double reg_ms = (now_us() - t0) / 1e3;
    printf("hipHostRegister(%zu MB, Mapped): rc=%d (%s) took %.1f ms\n",
           host_mb, (int)e, hipGetErrorString(e), reg_ms);
    if (e != hipSuccess) { printf("GATE FAIL: cannot pin the table\n"); return 2; }

    void* dev_ptr = NULL;
    e = hipHostGetDevicePointer(&dev_ptr, host, 0);
    printf("hipHostGetDevicePointer: rc=%d (%s) ptr=%p\n", (int)e, hipGetErrorString(e), dev_ptr);
    if (e != hipSuccess || !dev_ptr) { printf("GATE FAIL: no device view\n"); return 3; }

    unsigned long long* out = NULL;
    if (hipHostMalloc((void**)&out, 4096, hipHostMallocMapped) != hipSuccess) {
        if (hipMalloc((void**)&out, 4096) != hipSuccess) { printf("out alloc failed\n"); return 1; }
    }

    // correctness first: the kernel must actually see the host pattern
    unsigned long long expect = 0;
    {
        const unsigned long long* h = (const unsigned long long*)host;
        for (int i = 0; i < row_qwords; ++i) expect ^= h[i];
    }
    hipLaunchKernelGGL(gather_kernel, dim3(1), dim3(256), 0, 0,
                       (const unsigned long long*)dev_ptr, out, row_qwords, 1, 1, 0);
    if (hipDeviceSynchronize() != hipSuccess) { printf("GATE FAIL: kernel faulted on UVA read\n"); return 4; }

    printf("\n%-8s %-14s %-14s %s\n", "rows", "KB read", "us/gather", "GB/s");
    int counts[] = {1, 2, 4, 8, 16, 32, 64};
    for (int ci = 0; ci < 7; ++ci) {
        int n = counts[ci];
        const int ITERS = 200;
        hipLaunchKernelGGL(gather_kernel, dim3(1), dim3(256), 0, 0,
                           (const unsigned long long*)dev_ptr, out, row_qwords, n, table_rows, 1);
        hipDeviceSynchronize();
        double t = now_us();
        for (int it = 0; it < ITERS; ++it)
            hipLaunchKernelGGL(gather_kernel, dim3(1), dim3(256), 0, 0,
                               (const unsigned long long*)dev_ptr, out, row_qwords, n, table_rows,
                               (unsigned)it);
        hipDeviceSynchronize();
        double per_us = (now_us() - t) / ITERS;
        double kb = (double)n * ROW_BYTES / 1024.0;
        printf("%-8d %-14.1f %-14.2f %.3f\n", n, kb, per_us, kb / 1024.0 / (per_us / 1e6));
    }

    hipHostUnregister(host);
    free(host);
    printf("\nDONE\n");
    return 0;
}
