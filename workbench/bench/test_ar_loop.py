#!/usr/bin/env python3
"""test_ar_loop.py — N back-to-back one-shot AR calls at [8,5120], no host sync, with progress."""
import ctypes
import os
import time

import torch
import torch.distributed as dist

lib = ctypes.CDLL(os.environ.get("ARLIB", "/tmp/ar_ipc.so"))
P = ctypes.c_void_p
lib.mgk_ar_get_handle.argtypes = [P, ctypes.c_char_p]
lib.mgk_ar_open_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(P)]
lib.mgk_ar_call_streamsync.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
lib.mgk_ar_call_counter.argtypes = [P, P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_uint, P]

MAXH = 550 * 5120
FLAG_OFF = MAXH
N = 200


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    my_buf = torch.zeros(MAXH + 64, dtype=torch.float16, device=dev)
    inp = torch.zeros(MAXH, dtype=torch.float16, device=dev)
    out = torch.zeros(MAXH, dtype=torch.float16, device=dev)
    h = ctypes.create_string_buffer(64)
    assert lib.mgk_ar_get_handle(P(my_buf.data_ptr()), h) == 0
    handles = [None] * world
    dist.all_gather_object(handles, h.raw)
    all_ptrs = [0] * world
    all_ptrs[rank] = my_buf.data_ptr()
    for r in range(world):
        if r == rank:
            continue
        p = P()
        assert lib.mgk_ar_open_handle(handles[r], ctypes.byref(p)) == 0
        all_ptrs[r] = p.value
    ptrs = [all_ptrs[r] for r in range(world) if r != rank]
    peers = torch.tensor(ptrs, dtype=torch.int64, device=dev).contiguous()
    counter_ptr = all_ptrs[0] + FLAG_OFF * 2 + 64      # rank 0's counter, same address for everyone
    n = 8 * 5120
    inp[:n] = float(rank + 1)
    torch.cuda.synchronize()
    dist.barrier()

    counter_off = FLAG_OFF * 2 + 64          # bytes: past the per-rank flag slots
    stream = torch.cuda.current_stream().cuda_stream
    t0 = time.perf_counter()
    for e in range(1, N + 1):
        rc = lib.mgk_ar_call_counter(P(out.data_ptr()), P(inp.data_ptr()), P(my_buf.data_ptr()),
                                     P(peers.data_ptr()), P(counter_ptr),
                                     n, len(ptrs), e, stream)
        if rc != 0:
            print(f"rank {rank}: launch rc={rc} at iter {e}", flush=True)
            break
        if e % 50 == 0:
            print(f"rank {rank}: iter {e} queued", flush=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ok = bool(torch.allclose(out[:n].float(), torch.full((n,), 10.0, device=dev), atol=0.5))
    if rank == 0:
        print(f"{N} calls: {dt*1000/N:.1f} us/call wall, out[:3]={out[:3].tolist()} ok={ok}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
