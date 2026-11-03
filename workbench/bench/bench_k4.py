#!/usr/bin/env python3
"""bench_k4.py — does K-aware wave selection help the K=1536 ops?

Times stock dot4_gemv (/usr/local/lib/dot4_serve.so) against the W=4 variant (dot4_gemv_k4.so)
on the two small-K shapes and on a K=5120 control shape. Weights are the real per-TP4 shard sizes.
"""
import ctypes

import torch

P = ctypes.c_void_p
argt = [P] * 5 + [ctypes.c_int] * 3 + [P]

stock = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
k4 = ctypes.CDLL("/tmp/dot4_gemv_k4.so")
for lib in (stock, k4):
    lib.dot4_gemv.argtypes = argt
stock.dot4_act_quant_f16.argtypes = [P] * 3 + [ctypes.c_int] * 2 + [P]


def stream():
    return P(torch.cuda.current_stream().cuda_stream)


def bench(fn, reps=300, warm=60):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best


torch.manual_seed(0)
CASES = [
    ("gdn out_proj / attn o  K=1536 N=5120", 1536, 5120, 48),
    ("attn qkv                K=5120 N=2048", 5120, 2048, 16),
    ("mlp gate+up (control)   K=5120 N=8704", 5120, 8704, 64),
]

print(f"{'shape':>40}{'M':>3}{'stock us':>10}{'k4 us':>9}{'gain':>8}{'x layers':>10}")
for label, K, N, layers in CASES:
    w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
    bs = torch.randn(N, dtype=torch.float16, device="cuda").abs().clamp(min=1e-3)
    for M in (1, 8):
        x = torch.randn(M, K, dtype=torch.float16, device="cuda")
        aq = torch.empty(M, K, dtype=torch.int8, device="cuda")
        asc = torch.empty(M, dtype=torch.float16, device="cuda")
        stock.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
        out_s = torch.zeros(M, N, dtype=torch.float16, device="cuda")
        out_k = torch.zeros(M, N, dtype=torch.float16, device="cuda")

        f_s = lambda: stock.dot4_gemv(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),  # noqa: E731
                                      out_s.data_ptr(), M, N, K, stream())
        f_k = lambda: k4.dot4_gemv(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),     # noqa: E731
                                   out_k.data_ptr(), M, N, K, stream())
        ms_s, ms_k = bench(f_s), bench(f_k)

        # correctness: the two kernels must agree
        maxd = (out_s.float() - out_k.float()).abs().max().item()
        gain = (ms_s / ms_k - 1) * 100
        print(f"{label:>40}{M:>3}{ms_s*1000:>10.2f}{ms_k*1000:>9.2f}{gain:>7.1f}%"
              f"{ms_s*layers*1000:>9.2f}ms   max|d|={maxd:.4f}")
