#!/usr/bin/env python3
"""ar2.py — TP4 all-reduce latency at decode shapes, launched via torchrun (env-based init)."""
import os
import time

import torch
import torch.distributed as dist


def bench(fn, iters=300, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / iters)
    return best * 1e6  # us


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.cuda.synchronize()

    out = {}
    rows_list = [int(x) for x in os.environ.get("ROWS", "8,135,540").split(",")]
    for rows in rows_list:
        x = torch.ones(rows, 5120, dtype=torch.float16, device=dev)
        out[rows] = bench(lambda: dist.all_reduce(x))
    if rank == 0:
        for rows, us in out.items():
            per_step = us * 2 * 64 / 1000.0
            print(f"allreduce [{rows:>4},5120] fp16: {us:7.1f} us/call -> 128 calls/step = {per_step:6.2f} ms")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
