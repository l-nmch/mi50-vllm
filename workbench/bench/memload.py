#!/usr/bin/env python3
"""memload.py — saturate HBM (and optionally compute) so clocks can be sampled under load."""
import sys
import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "mem"
dev = "cuda"
if mode == "mem":
    a = torch.empty(1 << 28, dtype=torch.uint8, device=dev)   # 256 MB
    b = torch.empty_like(a)
    for _ in range(2000):
        b.copy_(a)
else:
    x = torch.randn(8192, 8192, device=dev, dtype=torch.float16)
    for _ in range(200):
        x = x @ x
        x = x / x.norm()
torch.cuda.synchronize()
print("done", mode)
