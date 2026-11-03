#!/usr/bin/env python3
"""p2p_bw.py — measured PCIe peer-copy bandwidth between the MI50s.

The custom-AR prize depends on how fast one GPU can pull from another. torch's D2D copy uses the same
PCIe DMA path a pull kernel would, so it gives the ceiling. GPU2 is the x4 link that paces every ring.
"""
import time

import torch

torch.cuda.init()
MB = 256
n = MB << 20


def bw(src, dst, reps=5):
    a = torch.empty(n, dtype=torch.uint8, device=f"cuda:{src}")
    b = torch.empty(n, dtype=torch.uint8, device=f"cuda:{dst}")
    b.copy_(a)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        b.copy_(a)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    del a, b
    torch.cuda.empty_cache()
    return best


print(f"peer copy of {MB} MB, best of 5 (PCIe DMA both directions)")
print(f"{'pair':>10}{'ms':>9}{'GB/s (one-way)':>17}")
for src, dst in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 3), (3, 1), (0, 3), (2, 3)]:
    try:
        dt = bw(src, dst)
        print(f"{src}->{dst:<7}{dt*1000:>9.2f}{MB/1e3/dt:>17.2f}")
    except Exception as exc:  # noqa: BLE001
        print(f"{src}->{dst}: FAILED {exc}")
