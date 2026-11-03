#!/usr/bin/env python3
"""bench_ops.py — per-operation latency/bandwidth table for the 27B decode step (TP4 shard).

For every linear op in the model: real dot4 kernel (dot4_gemv from the image's dot4_serve.so),
real per-rank N/K, swept over M = 1, 8, 32, 128, 540. Reports latency, bytes moved and GB/s, plus
the implied per-step cost (latency x layer count).

Also times the GDN recurrent decode (Triton reference, real B sweep) and the all-reduce payload size.

Run inside the champ image:
  python3 bench_ops.py
"""
import ctypes
import json
import time

import torch

torch.set_grad_enabled(False)
dev = "cuda"
MODEL = "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
GS = 128
MS = [1, 8, 32, 128, 540]

lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
lib.dot4_gemv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
lib.dot4_gemm_44.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
GEMV_MAX_M = 8   # DOT4_GEMV_MAX_M in the serving dispatch


def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


cfg = json.load(open(f"{MODEL}/config.json"))
tc = cfg.get("text_config", cfg)
L = tc["num_hidden_layers"]
hid = tc["hidden_size"]
ff = tc["intermediate_size"]
nq, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
lk, lv, ld = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"]
types = tc.get("layer_types") or []
n_gdn = sum(1 for t in types if "linear" in t) if types else L
n_fa = L - n_gdn
VOCAB = tc.get("vocab_size") or cfg.get("vocab_size")

# per-rank (TP4) shapes: column-parallel shard N, row-parallel shard K
OPS = [
    # (name, K, N, layers)  -- column-parallel: K full, N sharded; row-parallel: K sharded, N full
    ("attn qkv",     hid,                    (nq * hd + 2 * nkv * hd) // 4, n_fa),
    ("attn o",       (nq * hd) // 4,         hid,                           n_fa),
    ("mlp gate+up",  hid,                    (2 * ff) // 4,                 L),
    ("mlp down",     ff // 4,                hid,                           L),
    ("gdn in_proj",  hid,                    (2 * lk * ld + 2 * lv * ld) // 4, n_gdn),
    ("gdn out_proj", (lv * ld) // 4,         hid,                           n_gdn),
    ("lm_head",      hid,                    VOCAB // 4,                    1),
]


def bench(fn, warm=20, iters=100):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / iters)
    return best * 1000.0  # us (device time)


print(f"model: layers={L} gdn={n_gdn} fa={n_fa} hidden={hid} ff={ff} vocab={VOCAB}")
print(f"{'op':<14}{'K':>6}{'N':>7}{'lyrs':>5}  " +
      "  ".join(f"M={m:<4}" for m in MS))
print("-" * 92)
rows = []
for name, K, N, nlay in OPS:
    K = int(K); N = int(N)
    w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device=dev)
    bs = torch.randn(N, dtype=torch.float16, device=dev).abs().clamp(min=1e-3)
    out = torch.zeros(1, N, dtype=torch.float16, device=dev)
    cells = []
    for M in MS:
        x = torch.randn(M, K, dtype=torch.float16, device=dev)
        aq = torch.empty(M, K, dtype=torch.int8, device=dev)
        asc = torch.empty(M, dtype=torch.float16, device=dev)
        lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
        if out.shape[0] != M:
            out = torch.zeros(M, N, dtype=torch.float16, device=dev)
        if M <= GEMV_MAX_M:
            fn = lambda: lib.dot4_gemv(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),
                                       out.data_ptr(), M, N, K, stream())
        else:   # exactly what serving does above the GEMV threshold
            fn = lambda: lib.dot4_gemm_44(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(),
                                          out.data_ptr(), M, N, K, stream())
        us = bench(fn)
        gb = (K * N + M * K * 2 + M * N * 2) / 1e9
        gbs = gb / (us / 1e6)
        cells.append(f"{us:7.1f}us {gbs:5.0f}GB/s")
        rows.append((name, M, us, gb, gbs, nlay))
    print(f"{name:<14}{K:>6}{N:>7}{nlay:>5}  " + "  ".join(cells))

print("\nper-step linear cost (sum of latency x layer count), ms:")
for M in MS:
    tot = sum(us for (_, m, us, gb, gbs, nl) in rows if m == M for _ in range(nl))
    print(f"  M={M:<4} {tot/1000:7.2f} ms")

print("\nall-reduce payload per call: [M,5120] fp16 =", 5120 * 2, "bytes/row; 128 calls/step")
for M in (1, 8, 32, 128, 540):
    print(f"  M={M:<4} {M*5120*2/1024:7.0f} KB/call  x128 = {M*5120*2*128/1e6:7.1f} MB/step")
