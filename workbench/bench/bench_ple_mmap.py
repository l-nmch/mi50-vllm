#!/usr/bin/env python3
"""bench_ple_mmap.py — measure what a PLE n-gram lookup actually costs at production access rates.

Why: after isolating MoE (6.4 ms), GDN (7.0 ms) and attention (1.8 ms), ~60 ms of the ~90 ms step is
unattributed and must be structural. PLE is the prime candidate: it reads a ~96 GiB host-mmap'd table by
random row, it is the reason the engine refuses FULL cudagraph (blocking D2H mid-graph), and a per-step host
sync is exactly the signature of an overhead-bound step (c1 and c4 cost the same per call).

What this measures, on the REAL checkpoint shard:
  * per-row read cost with three memory-advice policies:
      none            -- default (page cache decides)
      MADV_RANDOM     -- what production applies at load
      WILLNEED+read   -- what production's prefetch_rows() does before the gather
  * major/minor page faults incurred, so the cost is attributable to I/O rather than arithmetic
  * extrapolation to a decode step using heads_per_ngram=8 x M=4 tokens = 32 rows/step

The table is mmap'd lazily, so this does not load 96 GiB into RAM.

Usage: bench_ple_mmap.py [--rows 400] [--file PATH]
"""
import argparse
import ctypes
import json
import mmap
import os
import random
import resource
import struct
import time

DEFAULT_FILE = "/srv/models/Qwen3.8-Flash-Next-GPTQ-W4A8-gs128/model-00002-of-00020.safetensors"
PAGE = 4096
_MADV_RANDOM, _MADV_WILLNEED = 1, 3


def find_tensor(path, want_dims=2):
    """Return (data_offset, shape, dtype) for the biggest 2-D tensor in the safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    best = None
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        shp = meta.get("shape") or []
        if len(shp) != want_dims:
            continue
        offs = meta.get("data_offsets") or [0, 0]
        size = offs[1] - offs[0]
        if best is None or size > best[3]:
            best = (name, offs, shp, size, meta.get("dtype"))
    if best is None:
        raise SystemExit("no 2-D tensor found")
    name, offs, shp, size, dtype = best
    return name, 8 + n + offs[0], shp, dtype, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--rows", type=int, default=400)
    a = ap.parse_args()

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    name, base, shape, dtype, size = find_tensor(a.file)
    rows, width = shape
    row_bytes = width * 2 if dtype in ("F16", "BF16") else width
    print(f"table: {name}  shape={shape}  dtype={dtype}  data={size/2**30:.1f} GiB  row={row_bytes} B")
    print(f"rows addressable: {rows}   sampling {a.rows} random rows per policy\n")

    fd = os.open(a.file, os.O_RDONLY)
    # ACCESS_COPY gives a writable buffer object (needed for from_buffer) without ever writing through
    # to the checkpoint; MAP_PRIVATE keeps the pages backed by the file, so page faults behave as in production.
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))

    def sample(policy):
        idx = [random.randrange(rows) for _ in range(a.rows)]
        f0 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        t0 = time.perf_counter()
        for r in idx:
            off = base + r * row_bytes
            page = addr + (off - off % PAGE)
            if policy == "willneed":
                libc.madvise(ctypes.c_void_p(page), ctypes.c_size_t(PAGE), _MADV_WILLNEED)
            elif policy == "random":
                libc.madvise(ctypes.c_void_p(page), ctypes.c_size_t(PAGE), _MADV_RANDOM)
            # touch the row: one byte per 64 B cacheline, like a real gather's first pass
            s = 0
            for o in range(0, row_bytes, 64):
                s += mm[off + o]
        dt = time.perf_counter() - t0
        f1 = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        return dt / a.rows * 1e6, (f1 - f0) / a.rows, s

    for policy in ("none", "random", "willneed"):
        us, majf, _ = sample(policy)
        print(f"  policy={policy:9s}  {us:8.1f} us/row   major_faults/row={majf:5.2f}   "
              f"-> 32 rows/step = {us*32/1000.0:6.2f} ms")

    print("\nProduction reference: PLE_MEMS=0,1 uses a monolithic table with MADV_RANDOM applied at load and")
    print("prefetch_rows() issuing MADV_WILLNEED per id before the gather.")
    os.close(fd)


if __name__ == "__main__":
    main()
