#!/usr/bin/env python3
"""ar_bench.py — price TP4 allreduce on gfx906 at the shapes our decode pays.

Launches 4 ranks (one per GPU), NCCL/RCCL backend, fp16 payloads:
  [1, 5120]  -> non-spec token, one RowParallel reduce
  [8, 5120]  -> spec-verify batch (8 tokens)
  [80, 5120] -> profile/warmup shape (10 seqs x 8 tokens)
Times eager loop and CUDA-graph replay, reports ms/call and the implied
per-step cost (64 layers).
"""
import os, statistics as st, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HID = 5120
LAYERS = 64
SHAPES = [(1, HID), (8, HID), (135, HID), (540, HID)]   # C1, C1-verify, C16-verify, C64-verify

def bench_call(fn, reps=200, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / reps)
    return best

def worker(rank, world, q):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            init_method="tcp://127.0.0.1:29577")
    dev = torch.device(f"cuda:{rank}")
    out = {}
    for shape in SHAPES:
        t = torch.ones(*shape, dtype=torch.float16, device=dev)
        def ar():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        eager = bench_call(ar)
        # graph replay
        try:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    ar()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                ar()
            def replay():
                g.replay()
            graph_ms = bench_call(replay)
        except Exception as e:  # noqa: BLE001
            graph_ms = float("nan")
        out[shape[0]] = (eager, graph_ms)
    if rank == 0:
        q.put(out)
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    world = 4
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, q)) for r in range(world)]
    for p in ps: p.start()
    res = q.get()
    for p in ps: p.join()
    import os
    print(f"# NCCL_PROTO={os.environ.get('NCCL_PROTO','<default>')} "
          f"NCCL_ALGO={os.environ.get('NCCL_ALGO','<default>')}")
    print(f"{'shape':>10} {'eager ms':>10} {'graph ms':>10} {'x64 layers':>12}")
    for rows, (eager, graph) in sorted(res.items()):
        use = graph if graph == graph else eager
        print(f"[{rows:3d},5120] {eager*1:10.4f} {graph:10.4f} {use*LAYERS:11.2f} ms/step")
