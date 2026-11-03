#!/usr/bin/env python3
"""why_k1536.py — is the K=1536 op really 40 us, or is the sweep perturbing it?

Times the identical stock dot4_gemv call on an identical (1536,5120) tensor three ways:
  A) alone, fresh process
  B) after allocating the earlier shapes like bench_ops does (qkv first)
  C) after pre-touching a large pool (simulating the sweep's memory footprint)
"""
import ctypes

import torch

P = ctypes.c_void_p
argt = [P] * 5 + [ctypes.c_int] * 3 + [P]
lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
lib.dot4_gemv.argtypes = argt
lib.dot4_act_quant_f16.argtypes = [P] * 3 + [ctypes.c_int] * 2 + [P]
stream = lambda: P(torch.cuda.current_stream().cuda_stream)  # noqa: E731


def time_call(K, N, M=1, reps=300, warm=60):
    x = torch.randn(M, K, dtype=torch.float16, device="cuda")
    aq = torch.empty(M, K, dtype=torch.int8, device="cuda")
    asc = torch.empty(M, dtype=torch.float16, device="cuda")
    lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
    w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device="cuda")
    bs = torch.randn(N, dtype=torch.float16, device="cuda").abs().clamp(min=1e-3)
    out = torch.zeros(M, N, dtype=torch.float16, device="cuda")
    f = lambda: lib.dot4_gemv(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),  # noqa: E731
                              out.data_ptr(), M, N, K, stream())
    for _ in range(warm):
        f()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(4):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            f()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best * 1000, w


a = time_call(1536, 5120)[0]
print(f"A) alone                                  : {a:7.2f} us")

# B: allocate qkv first, keep it alive, then measure attn o
qkv = time_call(5120, 2048)
b = time_call(1536, 5120)[0]
print(f"B) after allocating qkv (kept alive)      : {b:7.2f} us")

# C: hold ~12 GB of weights, then measure
pool = [torch.empty(2 << 30, dtype=torch.int8, device="cuda") for _ in range(6)]
c = time_call(1536, 5120)[0]
print(f"C) with ~12 GB of other tensors resident   : {c:7.2f} us")
gpu_free = torch.cuda.mem_get_info()[0] / 1e9
print(f"   (free VRAM during C: {gpu_free:.1f} GB)")


# D) reproduce bench_ops' bug: out allocated for N=2048 but kernel told N=5120
x = torch.randn(1, 1536, dtype=torch.float16, device="cuda")
aq = torch.empty(1, 1536, dtype=torch.int8, device="cuda")
asc = torch.empty(1, dtype=torch.float16, device="cuda")
lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), 1, 1536, stream())
w = torch.randint(-127, 127, (1536, 5120), dtype=torch.int8, device="cuda")
bs = torch.randn(5120, dtype=torch.float16, device="cuda").abs().clamp(min=1e-3)
out_small = torch.zeros(1, 2048, dtype=torch.float16, device="cuda")   # <- what bench_ops reuses
f = lambda: lib.dot4_gemv(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),
                          out_small.data_ptr(), 1, 5120, 1536, stream())
for _ in range(60):
    f()
torch.cuda.synchronize()
best = float("inf")
for _ in range(4):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(300):
        f()
    e.record()
    torch.cuda.synchronize()
    best = min(best, s.elapsed_time(e) / 300)
print(f"D) undersized out (bench_ops' bug)         : {best*1000:7.2f} us")
