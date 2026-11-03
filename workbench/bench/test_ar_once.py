#!/usr/bin/env python3
"""test_ar_once.py — single call of the barriered one-shot AR, verbose. Diagnoses the hang."""
import ctypes
import os
import sys

import torch
import torch.distributed as dist

lib = ctypes.CDLL(os.environ.get("ARLIB", "/tmp/ar_ipc.so"))
lib.mgk_ar_get_handle.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.mgk_ar_open_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.mgk_ar_call.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.mgk_ar_call_streamsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.mgk_ar_host_flags.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
lib.mgk_ar_call_hostflags.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_void_p]

MAXH = 550 * 5120
FLAG_OFF = MAXH


def log(r, msg):
    print(f"[rank {r}] {msg}", flush=True)


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    my_buf = torch.zeros(MAXH + 64, dtype=torch.float16, device=dev)
    inp = torch.zeros(MAXH, dtype=torch.float16, device=dev)
    out = torch.zeros(MAXH, dtype=torch.float16, device=dev)

    h = ctypes.create_string_buffer(64)
    log(rank, f"get_handle rc={lib.mgk_ar_get_handle(ctypes.c_void_p(my_buf.data_ptr()), h)}")
    handles = [None] * world
    dist.all_gather_object(handles, h.raw)
    ptrs = []
    for r in range(world):
        if r == rank:
            continue
        p = ctypes.c_void_p()
        rc = lib.mgk_ar_open_handle(handles[r], ctypes.byref(p))
        log(rank, f"open peer {r} rc={rc} ptr={hex(p.value or 0)}")
        ptrs.append(p.value)
    peers_dev = torch.tensor(ptrs, dtype=torch.int64, device=dev).contiguous()

    fp = ctypes.c_void_p()
    rc_f = lib.mgk_ar_host_flags(world, ctypes.byref(fp))
    log(rank, f"host_flags rc={rc_f} va={hex(fp.value or 0)}")
    dist.barrier()
    n = 8 * 5120
    inp[:n] = float(rank + 1)
    torch.cuda.synchronize()
    dist.barrier()
    log(rank, "calling mgk_ar_call epoch=1")
    rc = lib.mgk_ar_call_streamsync(ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(inp.data_ptr()),
                         ctypes.c_void_p(my_buf.data_ptr()), ctypes.c_void_p(peers_dev.data_ptr()),
                         n, len(ptrs), FLAG_OFF, 1, torch.cuda.current_stream().cuda_stream)
    log(rank, f"launched rc={rc}")
    torch.cuda.synchronize()
    log(rank, f"out[:4]={out[:4].tolist()}")
    dist.barrier()
    if rank == 0:
        print("EXPECTED 10.0 ->", "PASS" if abs(out[0].item() - 10.0) < 0.5 else "FAIL", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
