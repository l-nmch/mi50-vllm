#!/usr/bin/env python3
"""p2p_probe.py — does peer-to-peer actually work on this 4x MI50 / PLX box?

Why this decides a port: rumoured/ported "one-shot" all-reduce kernels (leapdragon rdna_ar_oneshot, and our
own B16) are built entirely on **peer STORES** — their header states peer store 14.3 GB/s vs peer load
5.7 GB/s, and they stage into uncached device memory that peers write directly. If peer access is
unavailable or slow across our PLX, such a kernel cannot work here and the port is pointless.

What this measures, for every ordered GPU pair:
  * can_device_access_peer (is P2P even permitted)
  * peer copy bandwidth: dst.copy_(src) where src lives on the peer device, timed over N reps
  * for contrast, the same-size copy through host memory (the path RCCL falls back to when P2P is off)

Run: python3 p2p_probe.py [--mb 4] [--reps 50]
"""
import argparse
import torch


def timeit(fn, reps, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(reps):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / reps * 1e6  # us per call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=4.0)
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()

    # NOTE: torch.cuda.device_count() returns 0 in this container even though the runtime has 4 devices
    # (_cuda_getDeviceCount() == 4) and HIP can set/malloc on each. Use the low-level count, with a
    # fallback, so the probe cannot silently iterate over zero pairs and report nothing.
    try:
        n = torch._C._cuda_getDeviceCount()
    except Exception:
        n = torch.cuda.device_count()
    if n == 0:
        import os
        n = len([d for d in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",") if d.strip()]) or 4
    print(f"devices: {n}  (device_count()={torch.cuda.device_count()}, _cuda_getDeviceCount()={n})")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} {p.name} {p.total_memory/2**30:.1f} GiB")

    elems = int(a.mb * 1024 * 1024 / 2)  # fp16
    print(f"\npayload: {a.mb} MB fp16 ({elems} elems), {a.reps} reps\n")
    print(f"{'pair':10s} {'peer_ok':8s} {'peer_copy_us':>13s} {'GB/s':>8s}   {'host_staged_us':>14s} {'GB/s':>8s}")

    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    for i, j in pairs:
        ok = torch.cuda.can_device_access_peer(i, j)
        src = torch.randn(elems, dtype=torch.float16, device=f"cuda:{j}")
        dst = torch.empty(elems, dtype=torch.float16, device=f"cuda:{i}")
        row = [f"({i},{j})".ljust(10), str(ok).ljust(8)]
        try:
            us = timeit(lambda: dst.copy_(src), a.reps)
            gbs = (a.mb / 1024) / (us / 1e6)
            row += [f"{us:13.1f}", f"{gbs:8.2f}"]
        except Exception as ex:
            row += [f"{'FAIL':>13s}", f"{'-':>8s}"]
        # host-staged path: stage through a CPU tensor (what RCCL does with P2P disabled)
        try:
            cpu = torch.empty(elems, dtype=torch.float16)
            def staged():
                cpu.copy_(src, non_blocking=False)
                dst.copy_(cpu, non_blocking=False)
            us2 = timeit(staged, max(5, a.reps // 5))
            gbs2 = (a.mb / 1024) / (us2 / 1e6)
            row += [f"{us2:14.1f}", f"{gbs2:8.2f}"]
        except Exception:
            row += [f"{'FAIL':>14s}", f"{'-':>8s}"]
        print("  ".join(row))
        del src, dst
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
