#!/usr/bin/env python3
"""strip_invented.py -- remove gptqmodel's invented lm_head / embed_tokens from a drafter build.

gptqmodel maps the drafter onto a plain causal-LM and "helpfully" adds `lm_head.weight` and
`model.embed_tokens.weight`, freshly initialised (the loader prints them as MISSING). A spec
drafter has neither -- it reuses the target's embedding and has no output head -- so leaving them
in ships random tensors. The working reference inventory is exactly 186 tensors:
140 quant (qweight/qzeros/scales/g_idx) + 46 dense, with no lm_head and no embed_tokens.

Usage: python3 strip_invented.py --ckpt <dir> [--expect-quant 140 --expect-dense 46]
"""
import argparse, json, os, sys, collections
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--expect-quant", type=int, default=140)
    ap.add_argument("--expect-dense", type=int, default=46)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    idx_p = os.path.join(a.ckpt, "model.safetensors.index.json")
    idx = json.load(open(idx_p)) if os.path.exists(idx_p) else None
    shards = sorted(set(idx["weight_map"].values())) if idx else \
             sorted(f for f in os.listdir(a.ckpt) if f.endswith(".safetensors"))

    dropped = []
    keep_by_shard = {}
    for sh in shards:
        with safe_open(os.path.join(a.ckpt, sh), framework="pt") as f:
            keep = {}
            for k in f.keys():
                if k == "lm_head.weight" or k.endswith(".lm_head.weight") or "embed_tokens" in k:
                    dropped.append(f"{sh}:{k}")
                    continue
                keep[k] = f.get_tensor(k)
        keep_by_shard[sh] = keep

    total = sum(len(v) for v in keep_by_shard.values())
    quant = sum(1 for sh in keep_by_shard for k in keep_by_shard[sh]
                if k.endswith(("qweight", "qzeros", "scales", "g_idx")))
    dense = total - quant
    print(f"dropped {len(dropped)} invented tensor(s):")
    for d in dropped:
        print("   -", d)
    print(f"remaining: {total} total = {quant} quant + {dense} dense "
          f"(expected {a.expect_quant} + {a.expect_dense} = {a.expect_quant + a.expect_dense})")

    if a.dry_run:
        print("[dry-run] nothing written")
        return
    if (quant, dense) != (a.expect_quant, a.expect_dense):
        print("WARNING: inventory differs from the reference build — check before shipping")

    newmap = {}
    for sh, keep in keep_by_shard.items():
        p = os.path.join(a.ckpt, sh)
        tmp = p + ".tmp"
        save_file(keep, tmp, metadata={"format": "pt"})
        os.replace(tmp, p)
        for k in keep:
            newmap[k] = sh
    if idx:
        idx["weight_map"] = newmap
        json.dump(idx, open(idx_p, "w"), indent=2)
    print(f"rewrote {len(shards)} shard(s)" + (" + index" if idx else ""))
    print("DONE")


if __name__ == "__main__":
    main()
