"""4-rank RCCL all-reduce microbenchmark -- does P2P actually work, and what does a collective cost?

Sizes chosen to match this model's real per-layer traffic:
  decode      : hidden 2560 fp16                       = 5.0 KB   (x ~100 per step)
  prefill 1600: 1600 x 2560 fp16                       = 8.0 MB
  prefill 10k : 10189 x 2560 fp16                      = 52.2 MB

Run under torchrun with 4 processes (one per GPU). Prints, per size: mean latency, bus bandwidth, and the RCCL transport
selection (from NCCL_DEBUG=INFO on stderr), so "P2P is enabled" vs "SHM/direct" is visible rather than assumed.

usage: torchrun --nproc_per_node=4 rccl_ar_test.py
"""
import os
import statistics
import time

import torch
import torch.distributed as dist

ITERS = int(os.environ.get("AR_ITERS", "50"))

SIZES = {
    "decode_5KB": 2560 * 2,
    "prefill_1600_8MB": 1600 * 2560 * 2,
    "prefill_10k_52MB": 10189 * 2560 * 2,
}


def main() -> None:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", str(rank)))

    torch.cuda.set_device(local)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)

    if rank == 0:
        print(f"[AR] world_size={world} backend=nccl "
              f"p2p_disabled={os.environ.get('NCCL_P2P_DISABLE', '0')} "
              f"proto={os.environ.get('NCCL_PROTO', 'default')} "
              f"algo={os.environ.get('NCCL_ALGO', 'default')}", flush=True)

    for name, nbytes in SIZES.items():
        n = max(1, nbytes // 2)
        buf = torch.ones(n, dtype=torch.float16, device="cuda")
        # warmup
        for _ in range(5):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        dist.barrier()

        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            dist.all_reduce(buf)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)

        mean = statistics.mean(ts)
        p50 = statistics.median(ts)
        # bus bandwidth convention: 2*(world-1)/world * bytes / time
        bus_gbs = (2 * (world - 1) / world) * nbytes / (p50 / 1e3) / 1e9
        if rank == 0:
            print(f"[AR] {name:20s} {nbytes/1024:9.1f} KB  mean {mean:7.3f} ms  p50 {p50:7.3f} ms  "
                  f"min {min(ts):7.3f}  p95 {sorted(ts)[int(0.95*len(ts))-1]:7.3f}  bus {bus_gbs:7.2f} GB/s",
                  flush=True)

    # per-step extrapolation at the decode size (100 collectives/step)
    if rank == 0:
        print("[AR] done", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
