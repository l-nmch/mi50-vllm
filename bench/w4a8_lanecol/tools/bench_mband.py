#!/usr/bin/env python3
"""W4A8 kernel M-band bench — the missing measurement.

Calls the SHIPPED kernels directly via ctypes, exactly as the production loader does:
  M <= 8  -> w4a8_gemv_{1,2,4,8}   (lane-per-column, SERVE_LIB)
  M >  8  -> w4a8_gemm_pg_44       (per-group staging GEMM, PG_LIB; what the loader picks)

Signatures taken from vllm/.../mixed_precision/w4a8_lanecol.py:
  gemv : (aqp, b, asc, bs1, ws, rsg, out, n, k, stream)
  gemm : (aqp, b, asc, bs1, ws, rsg, out, m, n, k, stream)
  b is the [K/32][N][16B] offset-binary tile = 0.5 B/weight.

Gates on the anchors first (roofline rules: fp16 4096^3 >= 10 TFLOPS, 1 GiB copy >= 700 GB/s).
"""
import ctypes
import os
import sys

import torch

WALL_GBS = 775.0
SERVE_LIB = os.getenv("W4A8_SERVE_LIB", "/usr/local/lib/w4a8_lanecol.so")
PG_LIB = os.getenv("W4A8_PG_LIB", "/usr/local/lib/w4a8_pg.so")

SHAPES = [
    ("qkv",     5120,  4096),
    ("o_proj",  3072,  5120),
    ("gate_up", 5120, 17408),
    ("down",    8704,  5120),
    ("gdn_in",  5120,  8192),
    ("gdn_out", 3072,  5120),
]
GEMV_M = (1, 2, 4, 8)
GEMM_M = (9, 16, 32, 64)


def anchors(dev):
    a = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    b = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    for _ in range(3):
        torch.mm(a, b)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(10):
        torch.mm(a, b)
    ev1.record()
    torch.cuda.synchronize()
    tf = 10 * 2 * 4096**3 / (ev0.elapsed_time(ev1) / 1e3) / 1e12

    n = 1 << 27  # 1 GiB of fp16
    src = torch.empty(n, dtype=torch.float16, device=dev)
    dst = torch.empty_like(src)
    for _ in range(2):
        dst.copy_(src)
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(10):
        dst.copy_(src)
    ev1.record()
    torch.cuda.synchronize()
    gbs = 10 * 2 * n * 2 / (ev0.elapsed_time(ev1) / 1e3) / 1e9
    del a, b, src, dst
    torch.cuda.empty_cache()
    return tf, gbs


def main():
    dev = "cuda"
    name = torch.cuda.get_device_name(0)
    print(f"device: {name}")
    tf, gbs = anchors(dev)
    print(f"anchor fp16 4096^3 : {tf:.2f} TFLOPS   (need >= 10.0)  {'OK' if tf >= 10 else 'FAIL'}")
    print(f"anchor 1 GiB copy  : {gbs:.0f} GB/s     (need >= 700)   {'OK' if gbs >= 700 else 'FAIL'}")
    if tf < 10 or gbs < 700:
        sys.exit("ANCHOR FAIL — numbers would not be comparable")

    sk = ctypes.CDLL(SERVE_LIB)
    pg = ctypes.CDLL(PG_LIB)
    for mm in (1, 2, 4, 8):
        f = getattr(sk, f"w4a8_gemv_{mm}")
        f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    f = pg.w4a8_gemm_pg_44
    f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def tpl(m):
        for t in (1, 2, 4, 8):
            if m <= t:
                return t
        return 0

    def run(shape, K, N, M, iters=20):
        ng = K // 128
        aqp = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
        b = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
        asc = torch.ones(M, dtype=torch.float16, device=dev)
        bs1 = torch.ones(N, dtype=torch.float16, device=dev)
        ws = torch.ones(ng, N, dtype=torch.float16, device=dev)
        rsg = torch.zeros(M, ng, dtype=torch.int32, device=dev)
        out = torch.empty(M, N, dtype=torch.float16, device=dev)

        if M <= 8:
            fn = getattr(sk, f"w4a8_gemv_{tpl(M)}")
            call = lambda: fn(aqp.data_ptr(), b.data_ptr(), asc.data_ptr(), bs1.data_ptr(),
                              ws.data_ptr(), rsg.data_ptr(), out.data_ptr(), N, K, stream)
            path = f"gemv<{tpl(M)}>"
        else:
            call = lambda: pg.w4a8_gemm_pg_44(
                aqp.data_ptr(), b.data_ptr(), asc.data_ptr(), bs1.data_ptr(),
                ws.data_ptr(), rsg.data_ptr(), out.data_ptr(), M, N, K, stream)
            path = "pg_44"

        for _ in range(5):
            call()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            call()
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1) / iters
        us = ms * 1e3

        bytes_moved = K * N / 2                      # 0.5 B/weight tile
        bgs = bytes_moved / (ms / 1e3) / 1e9
        macs = 2 * M * K * N
        tmacs = macs / (ms / 1e3) / 1e12
        del aqp, b, asc, bs1, ws, rsg, out
        torch.cuda.empty_cache()
        return us, bgs, tmacs, path

    print(f"\n{'shape':<9}{'K':>6}{'N':>7}{'M':>4}  {'path':<8}{'us':>9}{'GB/s':>8}{'%wall':>7}{'TMAC/s':>9}")
    rows = []
    for shape, K, N in SHAPES:
        for M in GEMV_M + GEMM_M:
            us, bgs, tmacs, path = run(shape, K, N, M)
            rows.append((shape, K, N, M, path, us, bgs, tmacs))
            print(f"{shape:<9}{K:>6}{N:>7}{M:>4}  {path:<8}{us:>9.1f}{bgs:>8.0f}"
                  f"{bgs/WALL_GBS*100:>6.0f}%{tmacs:>9.2f}")

    import json
    out_p = os.environ.get("OUT", "/work/mband_results.json")
    json.dump([dict(shape=s, K=K, N=N, M=M, path=p, us=u, gbs=g, tmacs=t)
               for s, K, N, M, p, u, g, t in rows], open(out_p, "w"), indent=1)
    print(f"\nwrote {out_p}")


if __name__ == "__main__":
    main()
