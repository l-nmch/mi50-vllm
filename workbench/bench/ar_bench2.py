#!/usr/bin/env python3
"""ar_bench2.py — plain eager RCCL all-reduce latency, no CUDA graphs (those deadlock on this box).

Prints one line per shape as soon as it is measured, so a hang is visible immediately.
Usage: python3 ar_bench2.py [reps]
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HID = 5120
SHAPES = [(1, HID), (8, HID), (135, HID), (540, HID)]
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 50


def bench(fn, reps=REPS, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best


def worker(rank, world, out_q, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            init_method=f"tcp://127.0.0.1:{port}")
    dev = torch.device(f"cuda:{rank}")
    for rows, k in SHAPES:
        t = torch.ones(rows, k, dtype=torch.float16, device=dev)
        ms = bench(lambda: dist.all_reduce(t, op=dist.ReduceOp.SUM))
        valid = bool((t == world).all().item())
        if rank == 0:
            out_q.put((rows, ms, valid))
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    world = int(os.environ.get("AR_WORLD", "4"))
    port = int(os.environ.get("AR_PORT", "29591"))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, q, port)) for r in range(world)]
    for p in ps:
        p.start()
    proto = os.environ.get("NCCL_PROTO", "<default>")
    algo = os.environ.get("NCCL_ALGO", "<default>")
    print(f"# NCCL_PROTO={proto} NCCL_ALGO={algo} reps={REPS}", flush=True)
    for _ in range(len(SHAPES)):
        try:
            rows, ms, valid = q.get(timeout=120)
        except Exception as exc:  # noqa: BLE001
            print(f"  HANG/FAIL after {exc} — aborting", flush=True)
            for p in ps:
                p.terminate()
            break
        print(f"[{rows:3d},5120]  {ms:8.4f} ms/call  {ms*128:8.2f} ms per 128 calls  sum_ok={valid}",
              flush=True)
    for p in ps:
        p.join(timeout=5)
