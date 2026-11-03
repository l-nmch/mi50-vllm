#!/usr/bin/env python3
"""bench_a2a.py — measure the EP all-to-all cost that the +48-layer accounting is missing.

Why: 90 ms / 48 layers = 1.875 ms per layer, but measured compute per layer is ~325 us
(MoE GEMM 133 + GDN 150 + attention 40). So ~1.55 ms/layer is unaccounted.

With --enable-expert-parallel every MoE layer performs a token DISPATCH (all-to-all) and a COMBINE
(all-to-all) in addition to any all-reduce. Those were never measured -- the collective campaign only
benchmarked all-reduce at 5 KB. With NCCL_P2P_DISABLE=1 both are host-staged, and all-to-all moves a
token-shaped payload (em x hidden) rather than 5 KB.

Payload at production: em=40 slots x hidden 2560 x 2 B = 204.8 KB per dispatch.

Run: torchrun --nproc_per_node=4 bench_a2a.py
"""
import os
import time

import torch
import torch.distributed as dist

ITERS = 30
SHAPES = [
    ("dispatch em40", (40, 2560)),      # 204.8 KB fp16
    ("dispatch em128", (128, 2560)),    # 655 KB, in-code sweep's em=128
    ("allreduce 5KB", (2560,)),         # the classic 5 KB all-reduce for comparison
]


def timeit(fn, iters=ITERS):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    if rank == 0:
        print(f"[A2A] world={dist.get_world_size()} p2p_disabled={os.environ.get('NCCL_P2P_DISABLE','0')} "
              f"iters={ITERS}", flush=True)

    for label, shape in SHAPES:
        if len(shape) == 1:
            x = torch.randn(*shape, dtype=torch.float16, device=dev)
            us = timeit(lambda: dist.all_reduce(x, op=dist.ReduceOp.SUM))
        else:
            x = torch.randn(*shape, dtype=torch.float16, device=dev)
            us = timeit(lambda: dist.all_to_all_single(x, x))
        mb = x.numel() * 2 / 1e6
        if rank == 0:
            print(f"[A2A] {label:16s} {mb:8.2f} MB   {us:9.1f} us", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
