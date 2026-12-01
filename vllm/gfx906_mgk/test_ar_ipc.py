#!/usr/bin/env python3
"""test_ar_ipc.py — measure the one-shot IPC all-reduce against RCCL at decode shapes.

Run: torchrun --standalone --nproc_per_node=4 test_ar_ipc.py
"""
import ctypes
import os
import statistics as st
import time

import torch
import torch.distributed as dist

LIB = os.environ.get("ARLIB", "/tmp/ar_ipc.so")
lib = ctypes.CDLL(LIB)
lib.mgk_ar_get_handle.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.mgk_ar_open_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.mgk_ar_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.cuda.synchronize()

    MAXH = 540 * 5120
    buf = torch.zeros(MAXH, dtype=torch.float16, device=dev)
    out = torch.zeros(MAXH, dtype=torch.float16, device=dev)

    # exchange IPC handles
    h = ctypes.create_string_buffer(64)
    rc = lib.mgk_ar_get_handle(ctypes.c_void_p(buf.data_ptr()), h)
    assert rc == 0, f"get_handle rc={rc}"
    handles = [None] * world
    dist.all_gather_object(handles, h.raw)

    ptrs = []
    for r in range(world):
        if r == rank:
            continue
        p = ctypes.c_void_p()
        rc = lib.mgk_ar_open_handle(handles[r], ctypes.byref(p))
        assert rc == 0, f"open_handle rank {r} rc={rc}"
        ptrs.append(p.value)
    dev_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=dev).contiguous()

    stream = torch.cuda.current_stream().cuda_stream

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
        return best * 1e6

    print(f"rank {rank}: local + {len(ptrs)} peer buffers wired")
    results = {}
    for rows in (8, 135, 540):
        n = rows * 5120
        buf[:n] = float(rank + 1)

        def rccl():
            dist.all_reduce(buf[:n])

        def ipc():
            lib.mgk_ar_launch(ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(buf.data_ptr()),
                              ctypes.c_void_p(dev_ptrs.data_ptr()), n, len(ptrs), stream)

        us_rccl = bench(rccl)
        # correctness FIRST, with a hard barrier so every rank has written its input
        buf[:n] = float(rank + 1)
        dist.barrier()
        torch.cuda.synchronize()
        _rc = lib.mgk_ar_launch(ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(buf.data_ptr()),
                                ctypes.c_void_p(dev_ptrs.data_ptr()), n, len(ptrs), stream)
        torch.cuda.synchronize()
        dist.barrier()
        ref = sum(r + 1 for r in range(world))
        ok = bool(torch.allclose(out[:n].float(), torch.full_like(out[:n], float(ref)).float(), atol=0.5))
        if rank == 0:
            print(f"   debug rows={rows}: ref={ref} out[:4]={out[:4].tolist()} rc_launch={_rc} ok={ok}")
        dist.barrier()
        us_ipc = bench(ipc)
        torch.cuda.synchronize()
        results[rows] = (us_rccl, us_ipc, ok)
        if rank == 0:
            print(f"[{rows:>4},5120] rccl={us_rccl:7.1f} us   ipc={us_ipc:6.1f} us   "
                  f"speedup={us_rccl/us_ipc:5.2f}x   correct={ok}")
        dist.barrier()

    if rank == 0:
        print("\nper step (x128):")
        for rows, (r, i, ok) in results.items():
            print(f"  [{rows:>4}] rccl={128*r/1000:6.1f} ms   ipc={128*i/1000:6.1f} ms   correct={ok}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
