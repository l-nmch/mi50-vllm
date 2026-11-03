#!/usr/bin/env python3
"""probe_triton_launch.py — what does a Triton kernel LAUNCH cost in Python on this stack?

Why: py-spy sampling of a TP worker during decode landed repeatedly in
`triton/backends/amd/driver.py:371 __call__` and across many small QSA/PLE/GDN ops, with no single hot
function. If Triton's Python launcher costs tens of microseconds per launch, then a few hundred launches per
step *is* the ~45 ms of host time that no kernel measurement explained.

This times ONLY the launch path: a trivial kernel with one element of work, launched N times, with a single
synchronise at the end. Compare against a native torch op of the same size (e.g. add_) to see the ratio.

Run inside the serving image with /dev/kfd and /dev/dri.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _noop_kernel(x_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs))


def timeit(fn, n=2000, warmup=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def main():
    n = torch.cuda.device_count() or 4
    print(f"devices: {n} (device_count reported {torch.cuda.device_count()})")
    x = torch.zeros(1024, dtype=torch.float32, device="cuda")
    y = torch.zeros(1024, dtype=torch.float32, device="cuda")

    # warm the kernels so JIT compile is excluded from the measurement
    for _ in range(5):
        _noop_kernel[(1,)](x, BLOCK=1024)
        x.add_(1.0)
    torch.cuda.synchronize()

    triton_us = timeit(lambda: _noop_kernel[(1,)](x, BLOCK=1024))
    add_us = timeit(lambda: x.add_(1.0))
    copy_us = timeit(lambda: y.copy_(x))
    print(f"\nlaunch-only costs (N=2000 each, single sync at end):")
    print(f"  triton kernel launch (1 block, 1024 elems) : {triton_us:8.2f} us")
    print(f"  torch add_ (native op, same size)          : {add_us:8.2f} us")
    print(f"  torch copy_                                : {copy_us:8.2f} us")
    print(f"\n  triton / native ratio                      : {triton_us/max(add_us,0.01):5.1f}x")
    print(f"\n  if a decode step issues ~N launches, host cost = N x {triton_us:.1f} us:")
    for nlaunch in (100, 200, 500, 1000):
        print(f"    {nlaunch:5d} launches -> {nlaunch*triton_us/1000.0:6.1f} ms")


if __name__ == "__main__":
    main()
