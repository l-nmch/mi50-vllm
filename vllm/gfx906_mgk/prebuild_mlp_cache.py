#!/usr/bin/env python3
"""Prebuild the megakernel MLP shard cache for all layers (one rank per process).
Cache: <model_dir>/.mgk_cache/rank{r}/L{layer}.npz  (gu,gu_z,gu_sc,dn,dn_z,dn_sc)
Run:  python3 prebuild_mlp_cache.py <rank> [layers_start] [layers_end]
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from weights import build_mlp_shards  # noqa: E402

P = os.environ.get("VLLM_GFX906_MGK_MODEL", "~/nvme2/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR")
rank = int(sys.argv[1]) if len(sys.argv) > 1 else 0
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
hi = int(sys.argv[3]) if len(sys.argv) > 3 else 64
out = f"{P}/.mgk_cache/rank{rank}"
os.makedirs(out, exist_ok=True)
t0 = time.time()
for layer in range(lo, hi):
    fn = f"{out}/L{layer}.npz"
    if os.path.exists(fn):
        continue
    sh = build_mlp_shards(P, layer, rank)
    np.savez(fn, **sh)
    print(f"rank{rank} L{layer} done {time.time()-t0:.1f}s", flush=True)
print(f"RANK{rank}_CACHE_DONE {time.time()-t0:.1f}s", flush=True)
