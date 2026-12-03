#!/usr/bin/env python3
"""verify_repack.py — golden test against the PATCHED fork's `_repack_w4a16_wna16_layout`.

Reference = verbatim copy of the pre-patch whole-set implementation (in chunk_repack_proto).
PASS requires torch.equal on wq/sc/zp at all three shapes, and reports peak transient.
"""
import sys

sys.path.insert(0, "/repo")
import torch

from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    _repack_w4a16_wna16_layout as patched_wna16,
)
from chunk_repack_proto import SHAPES, original_wna16, peak


def main():
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(1234)
    all_ok = True
    for E, N, K, G_size, label in SHAPES:
        w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g).to(dev)
        scales = (torch.rand((E, G_size, N), generator=g) * 0.1 + 0.9).to(dev)
        qz = torch.randint(0, 256, (E, N // 2, G_size), dtype=torch.uint8, generator=g).to(dev)

        (wq0, sc0, zp0), p0 = peak(original_wna16, w, scales, qz)
        (wq1, sc1, zp1), p1 = peak(patched_wna16, w, scales, qz)
        ok = (torch.equal(wq0, wq1) and torch.equal(sc0, sc1)
              and ((zp0 is None) == (zp1 is None))
              and (zp0 is None or torch.equal(zp0, zp1)))
        all_ok &= ok
        print(f"[{label}] bit-exact={ok}  peak old={p0/2**20:.1f} MiB  patched={p1/2**20:.1f} MiB"
              f"  ({p0/p1:.1f}x lower)")
        assert ok, "GOLDEN FAIL"
    print("\nPATCHED FORK: bit-exact vs pre-patch implementation on all shapes" if all_ok else "FAIL")


if __name__ == "__main__":
    main()
