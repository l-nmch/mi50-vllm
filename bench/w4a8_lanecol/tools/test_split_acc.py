#!/usr/bin/env python3
"""2-way accumulator split: bit-exactness + speed, new .so vs the shipped one.

Integer addition is associative, so splitting acc[m] into acc[m][0]/acc[m][1] and summing
in the epilogue MUST be bit-identical. If it is not, the patch is wrong.

Loads both libraries side by side and compares w4a8_gemv_{1,2,4,8} outputs on identical inputs.
"""
import ctypes
import sys

import torch

OLD = "/work/w4a8_lanecol.so"          # the shipped kernel
NEW = "/w/w4a8_lanecol_split.so"       # the 2-way split build

SHAPES = [("qkv", 5120, 4096), ("o_proj", 3072, 5120), ("gate_up", 5120, 17408),
          ("down", 8704, 5120), ("gdn_in", 5120, 8192), ("gdn_out", 3072, 5120)]
MS = (1, 2, 4, 8)


def load(path):
    lib = ctypes.CDLL(path)
    for mm in MS:
        f = getattr(lib, f"w4a8_gemv_{mm}")
        f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    return lib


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
    tf, gbs = anchors(dev)
    print(f"anchors: {tf:.2f} TFLOPS, {gbs:.0f} GB/s  {'OK' if tf >= 10 and gbs >= 700 else 'FAIL'}")
    if tf < 10 or gbs < 700:
        sys.exit("ANCHOR FAIL")

    old, new = load(OLD), load(NEW)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    print(f"{'shape':<9}{'M':>3}{'exact':>7}{'old us':>9}{'new us':>9}{'speedup':>9}{'GB/s new':>10}")

    worst = 0.0
    gains = []
    for shape, K, N in SHAPES:
        ng = K // 128
        B = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
        ws = torch.rand(ng, N, dtype=torch.float16, device=dev) + 0.5
        bs1 = torch.rand(N, dtype=torch.float16, device=dev) + 0.5
        for M in MS:
            A = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
            asc = torch.rand(M, dtype=torch.float16, device=dev) + 0.5
            rsg = torch.randint(-50, 50, (M, ng), dtype=torch.int32, device=dev)
            o_old = torch.empty(M, N, dtype=torch.float16, device=dev)
            o_new = torch.empty(M, N, dtype=torch.float16, device=dev)

            def call(lib, o):
                fn = getattr(lib, f"w4a8_gemv_{M}")
                fn(A.data_ptr(), B.data_ptr(), asc.data_ptr(), bs1.data_ptr(),
                   ws.data_ptr(), rsg.data_ptr(), o.data_ptr(), N, K, stream)

            call(old, o_old)
            call(new, o_new)
            torch.cuda.synchronize()
            d = (o_old.float() - o_new.float()).abs().max().item()
            exact = d == 0.0
            worst = max(worst, d)

            def timeit(lib, o, iters=30):
                for _ in range(5):
                    call(lib, o)
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record()
                for _ in range(iters):
                    call(lib, o)
                e1.record()
                torch.cuda.synchronize()
                return e0.elapsed_time(e1) / iters * 1e3

            t_old = timeit(old, o_old)
            t_new = timeit(new, o_new)
            gb = (K * N / 2) / (t_new * 1e-6) / 1e9
            gains.append((shape, M, t_old / t_new))
            print(f"{shape:<9}{M:>3}{'YES' if exact else f'{d:.4f}':>7}{t_old:>9.1f}{t_new:>9.1f}"
                  f"{t_old/t_new:>9.2f}{gb:>10.0f}")
            del A, asc, rsg, o_old, o_new
        del B, ws, bs1
        torch.cuda.empty_cache()

    print(f"\nworst |diff| across all: {worst:.6f}")
    print("BIT-EXACT" if worst == 0.0 else "*** NOT EXACT - do not ship ***")
    byM = {}
    for s, M, g in gains:
        byM.setdefault(M, []).append(g)
    print("\nspeedup by M (mean / min / max):")
    for M in MS:
        v = byM[M]
        print(f"  M={M}: {sum(v)/len(v):5.2f}x   min {min(v):5.2f}  max {max(v):5.2f}")


if __name__ == "__main__":
    main()
