#!/usr/bin/env python3
"""bench_gemm_tiles.py — dot4_gemm_44 (TM=4) vs dot4_gemm_84 (TM=8) at the fleet shapes.

Both are already compiled into dot4_serve.so and selected by VLLM_GFX906_DOT4_TILE.
Checks output equality too, so a faster-but-wrong tile cannot slip through.
"""
import ctypes

import torch

P = ctypes.c_void_p
argt = [P] * 5 + [ctypes.c_int] * 3 + [P]
lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
for sym in ("dot4_gemm_44", "dot4_gemm_84"):
    getattr(lib, sym).argtypes = argt
lib.dot4_act_quant_f16.argtypes = [P] * 3 + [ctypes.c_int] * 2 + [P]
stream = lambda: P(torch.cuda.current_stream().cuda_stream)  # noqa: E731


def bench(fn, reps=60, warm=15):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(4):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best * 1000


torch.manual_seed(0)
CASES = [("mlp gate+up", 5120, 8704, 64), ("lm_head", 5120, 62080, 1)]
print(f"{'op':>13}{'M':>5}{'44 us':>10}{'84 us':>10}{'speedup':>9}{'44 TFLOPS':>11}{'84 TFLOPS':>11}{'max|d|':>9}")
for label, K, N, _ in CASES:
    for M in (128, 540):
        w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
        bs = torch.randn(N, dtype=torch.float16, device="cuda").abs().clamp(min=1e-3)
        x = torch.randn(M, K, dtype=torch.float16, device="cuda")
        aq = torch.empty(M, K, dtype=torch.int8, device="cuda")
        asc = torch.empty(M, dtype=torch.float16, device="cuda")
        lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
        o44 = torch.zeros(M, N, dtype=torch.float16, device="cuda")
        o84 = torch.zeros(M, N, dtype=torch.float16, device="cuda")
        t44 = bench(lambda: lib.dot4_gemm_44(aq.data_ptr(), w.data_ptr(), asc.data_ptr(),
                                             bs.data_ptr(), o44.data_ptr(), M, N, K, stream()))
        t84 = bench(lambda: lib.dot4_gemm_84(aq.data_ptr(), w.data_ptr(), asc.data_ptr(),
                                             bs.data_ptr(), o84.data_ptr(), M, N, K, stream()))
        flops = 2.0 * M * N * K
        d = (o44.float() - o84.float()).abs().max().item()
        print(f"{label:>13}{M:>5}{t44:>10.1f}{t84:>10.1f}{t44/t84:>9.2f}"
              f"{flops/(t44*1e-6)/1e12:>11.1f}{flops/(t84*1e-6)/1e12:>11.1f}{d:>9.3f}")
        del w, bs, x, aq, asc, o44, o84
        torch.cuda.empty_cache()
