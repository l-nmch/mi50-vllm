#!/usr/bin/env python3
"""Put real load on every GPU and report achieved throughput, so clock behaviour can be judged under work.

Two passes on each device: compute-bound fp16 matmul (drives sclk) and a bandwidth-bound pass (drives mclk).
Prints per-device TFLOPS/GB/s so 'is the clock right' has a measurable answer rather than a number read at idle.
"""
import os
import sys
import time

import torch

SECONDS = float(os.environ.get("LOAD_SECONDS", "20"))
N = 4096


def compute_load(dev, seconds):
    a = torch.randn(N, N, dtype=torch.float16, device=dev)
    b = torch.randn(N, N, dtype=torch.float16, device=dev)
    torch.cuda.synchronize()
    iters = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        c = a @ b
        iters += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    flops = 2 * N ** 3 * iters
    return flops / dt / 1e12, iters / dt


def bandwidth_load(dev, seconds):
    x = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)  # 256 MB
    y = torch.empty_like(x)
    torch.cuda.synchronize()
    iters = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        y.copy_(x)
        iters += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gb = 2 * x.numel() * iters / dt / 1e9        # read + write
    return gb


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    dev = f"cuda:{idx}"
    torch.cuda.set_device(idx)
    name = torch.cuda.get_device_name(idx)
    tflops, hz = compute_load(dev, SECONDS)
    gbs = bandwidth_load(dev, SECONDS)
    print(f"GPU{idx} {name}: {tflops:7.2f} TFLOPS fp16  ({hz:.1f} matmul/s)  copy {gbs:7.1f} GB/s", flush=True)
