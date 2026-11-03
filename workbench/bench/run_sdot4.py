#!/usr/bin/env python3
"""run_sdot4.py — drive sdot4_peak.hip and report TOPS (8 int-ops per sdot4)."""
import ctypes
import time

import torch

lib = ctypes.CDLL("/tmp/sdot4_peak.so")
lib.sdot4_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_void_p, ctypes.c_void_p]

sink = torch.zeros(1, dtype=torch.int32, device="cuda")
stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

ITERS = 20000
print(f"{'blocks':>7}{'threads':>8}{'ms':>8}{'sdot4/s':>14}{'TOPS(8 ops)':>14}{'TOPS(16 ops)':>14}")
for blocks, threads in [(1024, 256), (2048, 256), (4096, 128), (8192, 64)]:
    lib.sdot4_run(blocks, threads, 100, ctypes.c_void_p(sink.data_ptr()), stream)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lib.sdot4_run(blocks, threads, ITERS, ctypes.c_void_p(sink.data_ptr()), stream)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    total = blocks * threads * ITERS * 4          # 4 sdot4 per iteration
    per_s = total / dt
    print(f"{blocks:>7}{threads:>8}{dt*1000:>8.1f}{per_s:>14.3e}{per_s*8/1e12:>14.2f}{per_s*16/1e12:>14.2f}")

print("\nreference: MI50 FP16 peak 26.5 TFLOPS x 4 = 106 TOPS (the '16 ops per slot' assumption)")
print("           FP32-FMA issue rate x 4 MACs   =  53 TOPS (the '4 MACs per slot' assumption)")
