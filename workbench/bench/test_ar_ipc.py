#!/usr/bin/env python3
"""test_ar_ipc.py — one-shot IPC all-reduce with DEVICE-side barrier (no host sync per call).

Run: torchrun --standalone --nproc_per_node=4 test_ar_ipc.py
"""
import ctypes
import os
import time

import torch
import torch.distributed as dist

LIB = os.environ.get("ARLIB", "/tmp/ar_ipc.so")
lib = ctypes.CDLL(LIB)
lib.mgk_ar_get_handle.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.mgk_ar_open_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.mgk_ar_call_streamsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.mgk_ar_call.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

MAXH = 550 * 5120          # data halves
FLAG_OFF = MAXH            # flags live after the data


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.cuda.synchronize()

    my_buf = torch.zeros(MAXH + 64, dtype=torch.float16, device=dev)
    inp = torch.zeros(MAXH, dtype=torch.float16, device=dev)
    out = torch.zeros(MAXH, dtype=torch.float16, device=dev)

    h = ctypes.create_string_buffer(64)
    assert lib.mgk_ar_get_handle(ctypes.c_void_p(my_buf.data_ptr()), h) == 0
    handles = [None] * world
    dist.all_gather_object(handles, h.raw)

    ptrs = []
    for r in range(world):
        if r == rank:
            continue
        p = ctypes.c_void_p()
        assert lib.mgk_ar_open_handle(handles[r], ctypes.byref(p)) == 0
        ptrs.append(p.value)
    peers_dev = torch.tensor(ptrs, dtype=torch.int64, device=dev).contiguous()
    stream = torch.cuda.current_stream().cuda_stream
    print(f"rank {rank}: local + {len(ptrs)} peer buffers wired", flush=True)

    def call(n, epoch):
        return lib.mgk_ar_call_streamsync(ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(inp.data_ptr()),
                               ctypes.c_void_p(my_buf.data_ptr()), ctypes.c_void_p(peers_dev.data_ptr()),
                               n, len(ptrs), FLAG_OFF, epoch, stream)

    results = {}
    epoch = 0
    for rows in (8, 135, 540):
        n = rows * 5120
        inp[:n] = float(rank + 1)
        torch.cuda.synchronize()
        dist.barrier()
        rc = 0
        for _ in range(200):          # 200 back-to-back calls, no host sync between them
            epoch += 1
            rc = call(n, epoch)
        torch.cuda.synchronize()
        ref = sum(r + 1 for r in range(world))
        ok = bool(torch.allclose(out[:n].float(), torch.full((n,), float(ref), device=dev), atol=0.5))
        if rank == 0:
            print(f"   rows={rows}: rc={rc} out[:4]={out[:4].tolist()} expect={ref} ok={ok}", flush=True)

        for _ in range(50):
            epoch += 1
            call(n, epoch)
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(300):
                epoch += 1
                call(n, epoch)
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t0) / 300)
        us = best * 1e6

        x = torch.ones(n, dtype=torch.float16, device=dev)
        for _ in range(50):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        rbest = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(300):
                dist.all_reduce(x)
            torch.cuda.synchronize()
            rbest = min(rbest, (time.perf_counter() - t0) / 300)
        rus = rbest * 1e6

        results[rows] = (rus, us, ok)
        if rank == 0:
            print(f"[{rows:>4},5120] rccl={rus:7.1f} us   ipc+bar={us:6.1f} us   "
                  f"speedup={rus/us:5.2f}x   correct={ok}", flush=True)
        dist.barrier()

    if rank == 0:
        print("\nper step (x128):")
        for rows, (r, i, ok) in results.items():
            print(f"  [{rows:>4}] rccl={128*r/1000:6.1f} ms   ipc={128*i/1000:6.1f} ms   correct={ok}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
