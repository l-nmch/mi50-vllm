#!/usr/bin/env python3
"""dot4_gemm_bench.py — prefill GEMM (dot4_gemm_44) throughput on gfx906.

Shapes are prefill-shaped: M = tokens in the batch (512..4095), N/K = 4096/5120.
Metric: TFLOP/s vs the dot4 MAC ceiling (228 MAC/cyc/CU x 60 CU x 1.725 GHz x 2).
"""
import ctypes
import sys
import torch

torch.set_grad_enabled(False)
P = ctypes.c_void_p
lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
lib.dot4_gemm_44.argtypes = [P, P, P, P, P] + [ctypes.c_int] * 3 + [P]
lib.dot4_act_quant_f16.argtypes = [P, P, P] + [ctypes.c_int] * 2 + [P]

CEIL_TFLOPS = 228.0 * 60 * 1.725e9 * 2 / 1e12

def stream():
    return P(torch.cuda.current_stream().cuda_stream)

def bench(M, N, K, iters=50):
    X = torch.randn(M, K, dtype=torch.float16, device="cuda")
    AQ = torch.empty(M, K, dtype=torch.int8, device="cuda")
    AS = torch.empty(M, dtype=torch.float16, device="cuda")
    lib.dot4_act_quant_f16(X.data_ptr(), AQ.data_ptr(), AS.data_ptr(), M, K, stream())
    # tiled canonical B: [K/16][N][16B]
    B = torch.randint(-127, 127, (K // 16, N, 16), dtype=torch.int8, device="cuda").contiguous()
    BS = (torch.rand(N, dtype=torch.float16, device="cuda").abs() + 1e-3)
    C = torch.empty(M, N, dtype=torch.float16, device="cuda")

    def call():
        lib.dot4_gemm_44(AQ.data_ptr(), B.data_ptr(), AS.data_ptr(), BS.data_ptr(),
                         C.data_ptr(), M, N, K, stream())

    for _ in range(10):
        call()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        call()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / iters
    tflops = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    print(f"  M={M:5d} N={N} K={K}: {ms:7.2f} ms  {tflops:6.1f} TFLOP/s  "
          f"({100.0 * tflops / CEIL_TFLOPS:4.1f}% of dot4 ceiling {CEIL_TFLOPS:.1f})")
    return tflops

if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    N = 4096
    print(f"dot4_gemm_44 prefill bench (K={K}, N={N}, dot4 ceiling {CEIL_TFLOPS:.1f} TFLOP/s)")
    out = []
    for M in (512, 1024, 2048, 4095):
        out.append(bench(M, N, K))
    print(f"  mean {sum(out)/len(out):.1f} TFLOP/s")
