#!/usr/bin/env python3
"""Re-measure the RCCL all-reduce floor with the SAME method recorded in the wiki
(2026-10-18: plain eager dist.all_reduce, fp16 [rows,5120], 30 reps, best of 3 rounds, no graphs).

Purpose: reconcile two numbers that currently contradict each other.
  wiki floor, 10 KB, Ring, 1x x4 present:   93.7 us
  today's bench/rccl_ar_test.py, 5 KB:     144-192 us  (median ~150)

If this reproduces ~94 us -> today's harness/serving path carries overhead worth chasing (~5.6 ms/step at ~100 calls).
If this also shows ~150 us -> the floor genuinely degraded with the current topology/card placement.

Run: torchrun --nproc_per_node=4 bench_ar_floor.py
Env: NCCL_P2P_DISABLE=1 to match production.
"""
import os
import time

import torch
import torch.distributed as dist

SHAPES = [(1, 5120), (8, 5120), (135, 5120), (540, 5120)]
REPS = 30
ROUNDS = 3


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    if rank == 0:
        print(f"[FLOOR] world={dist.get_world_size()} p2p_disabled={os.environ.get('NCCL_P2P_DISABLE','0')} "
              f"reps={REPS} rounds={ROUNDS}", flush=True)

    results = {}
    for rows, cols in SHAPES:
        x = torch.randn(rows, cols, dtype=torch.float16, device=dev)
        best = float("inf")
        for _ in range(ROUNDS):
            for _ in range(5):                       # warmup
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(REPS):
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / REPS * 1e6
            best = min(best, dt)
        kb = rows * cols * 2 / 1024.0
        results[(rows, cols)] = best
        if rank == 0:
            print(f"[FLOOR] [{rows},{cols}] {kb:9.1f} KB  best {best:9.1f} us", flush=True)

    if rank == 0:
        print("\n=== compare against the wiki floor (2026-10-18) ===", flush=True)
        wiki = {(1, 5120): 93.7, (8, 5120): 107.1, (135, 5120): 1000.0, (540, 5120): 4311.0}
        for k, v in results.items():
            w = wiki.get(k)
            delta = (v / w - 1) * 100 if w else float("nan")
            print(f"  {str(k):14s} now {v:8.1f} us   wiki {w:8.1f} us   {delta:+6.1f} %", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
