#!/usr/bin/env python3
"""Multi-pass gemv<8> vs pg_44 for the mid-M band — google's zero-new-kernel hypothesis.

pg_44 runs a full BM=64 tile regardless of M, so M=9..32 wastes most of its work.
Hypothesis: ceil(M/8) sequential passes of the EXISTING w4a8_gemv_8 beat it, with
identical SGPR/LDS footprint (no new kernel, no rebuild).

Rows beyond M are computed but discarded, exactly as the loader would mask them.
"""
import ctypes
import os
import sys

import torch

WALL = 775.0
CEIL = 22.88  # TMAC/s
SERVE_LIB = "/usr/local/lib/w4a8_lanecol.so"
PG_LIB = "/usr/local/lib/w4a8_pg.so"

SHAPES = [("qkv", 5120, 4096), ("o_proj", 3072, 5120), ("gate_up", 5120, 17408),
          ("down", 8704, 5120), ("gdn_in", 5120, 8192), ("gdn_out", 3072, 5120)]


def anchors(dev):
    a = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    b = torch.randn_like(a)
    for _ in range(3):
        torch.mm(a, b)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(10):
        torch.mm(a, b)
    e1.record()
    torch.cuda.synchronize()
    tf = 10 * 2 * 4096**3 / (e0.elapsed_time(e1) / 1e3) / 1e12
    n = 1 << 27
    s = torch.empty(n, dtype=torch.float16, device=dev)
    d = torch.empty_like(s)
    for _ in range(2):
        d.copy_(s)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(10):
        d.copy_(s)
    e1.record()
    torch.cuda.synchronize()
    gbs = 10 * 2 * n * 2 / (e0.elapsed_time(e1) / 1e3) / 1e9
    del a, b, s, d
    torch.cuda.empty_cache()
    return tf, gbs


def main():
    dev = "cuda"
    print("device:", torch.cuda.get_device_name(0))
    tf, gbs = anchors(dev)
    ok = tf >= 10 and gbs >= 700
    print(f"anchors: {tf:.2f} TFLOPS, {gbs:.0f} GB/s  {'OK' if ok else 'FAIL'}")
    if not ok:
        sys.exit("ANCHOR FAIL")

    sk = ctypes.CDLL(SERVE_LIB)
    pg = ctypes.CDLL(PG_LIB)
    for mm in (1, 2, 4, 8):
        f = getattr(sk, f"w4a8_gemv_{mm}")
        f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    pg.w4a8_gemm_pg_44.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def timeit(fn, iters=20):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / iters

    print(f"\n{'shape':<9}{'M':>4}{'route':<16}{'us':>9}{'TMAC/s':>9}{'vs pg_44':>10}")
    wins = []
    for shape, K, N in SHAPES:
        ng = K // 128
        B = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
        # one big A/out so we can slice rows for multi-pass without realloc
        MAXM = 32
        A = torch.randint(-127, 127, (MAXM, K), dtype=torch.int8, device=dev)
        asc = torch.ones(MAXM, dtype=torch.float16, device=dev)
        rsg = torch.zeros(MAXM, ng, dtype=torch.int32, device=dev)
        bs1 = torch.ones(N, dtype=torch.float16, device=dev)
        ws = torch.ones(ng, N, dtype=torch.float16, device=dev)
        OUT = torch.empty(MAXM, N, dtype=torch.float16, device=dev)
        g8 = sk.w4a8_gemv_8

        for M in (16, 32):
            # pg_44 reference
            def run_pg(M=M):
                pg.w4a8_gemm_pg_44(A.data_ptr(), B.data_ptr(), asc.data_ptr(),
                                   bs1.data_ptr(), ws.data_ptr(), rsg.data_ptr(),
                                   OUT.data_ptr(), M, N, K, stream)
            t_pg = timeit(run_pg)

            # ceil(M/8) passes of gemv_8, rows offset by 8 each pass
            npass = (M + 7) // 8

            def run_mp(npass=npass, K=K, N=N, ng=ng):
                for p in range(npass):
                    g8(A.data_ptr() + p * 8 * K,
                       B.data_ptr(),
                       asc.data_ptr() + p * 8 * 2,
                       bs1.data_ptr(),
                       ws.data_ptr(),
                       rsg.data_ptr() + p * 8 * ng * 4,
                       OUT.data_ptr() + p * 8 * N * 2,
                       N, K, stream)
            t_mp = timeit(run_mp)

            for label, us in ((f"pg_44", t_pg), (f"gemv8 x{npass}", t_mp)):
                tmac = M * K * N / (us * 1e-6) / 1e12
                ratio = f"{t_pg/us:.2f}x" if label.startswith("gemv") else "-"
                print(f"{shape:<9}{M:>4}{label:<16}{us:>9.1f}{tmac:>9.2f}{ratio:>10}")
            wins.append((shape, M, t_pg / t_mp))
        del B, A, asc, rsg, bs1, ws, OUT
        torch.cuda.empty_cache()

    print("\n=== multi-pass gemv<8> speedup over pg_44 ===")
    for s, M, r in wins:
        print(f"  {s:<9} M={M:<3} {r:5.2f}x")
    avg = sum(r for _, _, r in wins) / len(wins)
    print(f"  mean {avg:.2f}x   min {min(r for _,_,r in wins):.2f}x   max {max(r for _,_,r in wins):.2f}x")


if __name__ == "__main__":
    main()
