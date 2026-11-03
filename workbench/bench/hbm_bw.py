#!/usr/bin/env python3
"""hbm_bw.py — raw HBM bandwidth on the MI50s (copy = read+write, sum = read-only)."""
import time

import torch

dev = "cuda"
N = 1 << 28          # 268 MB per buffer (fits comfortably, large enough to stream)


def timeit(fn, iters=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters)
    return best


def main():
    a = torch.empty(N, dtype=torch.uint8, device=dev)
    b = torch.empty(N, dtype=torch.uint8, device=dev)
    a.fill_(1)

    t = timeit(lambda: b.copy_(a))
    copy_gbs = 2 * N / t / 1e9

    f = a.view(torch.float32)
    t2 = timeit(lambda: f.sum())
    read_gbs = N / t2 / 1e9

    # bigger buffers to rule out cache effects
    N2 = 1 << 29     # 537 MB
    c = torch.empty(N2, dtype=torch.uint8, device=dev)
    d = torch.empty(N2, dtype=torch.uint8, device=dev)
    t3 = timeit(lambda: d.copy_(c), iters=30)
    copy2 = 2 * N2 / t3 / 1e9

    print(f"copy 256MB: {copy_gbs:7.1f} GB/s (read+write)   time {t*1e3:.2f} ms")
    print(f"copy 512MB: {copy2:7.1f} GB/s (read+write)   time {t3*1e3:.2f} ms")
    print(f"read 256MB (sum): {read_gbs:7.1f} GB/s")


if __name__ == "__main__":
    main()
