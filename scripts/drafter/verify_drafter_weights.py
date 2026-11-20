#!/usr/bin/env python3
"""verify_drafter_weights.py -- RTN vs GPTQ reconstruction error, per module.

The drafter's class (DFlash2DraftModel) lives in the vLLM fork, not in transformers, so we do
not run a forward here. Instead we dequantize each qweight with its own scales and compare
against the dense bf16 source. A drafter has to predict the target's exact next tokens, so the
reconstruction error of its linears is the honest predictor of whether it can draft at all:
the RTN drafter scored 0 / 1792 accepted tokens in prod.

Usage:
  python3 verify_drafter_weights.py --dense <bf16 source> --a <RTN ckpt> --b <GPTQ ckpt>
"""
import argparse, json, os, re, sys
import torch
from safetensors import safe_open


def load_ckpt(path):
    """{module: {'qw': int32, 'qz': int32|None, 'sc': fp16, 'dense': fp16|None}}"""
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        shards = sorted(set(json.load(open(idx))["weight_map"].values()))
    else:
        shards = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    tensors = {}
    for sh in shards:
        with safe_open(os.path.join(path, sh), framework="pt") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    mods = {}
    for k, v in tensors.items():
        m = re.sub(r"\.(qweight|qzeros|scales|g_idx|weight)$", "", k)
        d = mods.setdefault(m, {})
        if k.endswith(".qweight"):
            d["qw"] = v
        elif k.endswith(".qzeros"):
            d["qz"] = v
        elif k.endswith(".scales"):
            d["sc"] = v
        elif k.endswith(".weight"):
            d["dense"] = v
    return mods


def dequant_int4(qw, qz, sc, gs=128):
    """qweight [K/8, N] int32 (8 nibbles/word, little-endian) -> [K, N] float32.
    Values are offset-binary (+8) when qz is absent or symmetric."""
    K8, N = qw.shape
    K = K8 * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    nib = ((qw.unsqueeze(-1) >> shifts) & 0xF).to(torch.int16)          # [K/8, N, 8]
    w = nib.permute(0, 2, 1).reshape(K, N).to(torch.float32) - 8.0      # offset-binary
    s = sc.to(torch.float32)
    G = s.shape[0]
    s = s.reshape(G, 1, -1)                                             # [G,1,N]
    w = w.reshape(G, K // G, N) * s
    return w.reshape(K, N)


def stats(a, b):
    a = a.float(); b = b.float()
    err = (a - b).norm() / (b.norm() + 1e-9)
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    return float(err), float(cos)


def score(path, dense_mods, limit=None):
    mods = load_ckpt(path)
    rows = []
    for m, d in mods.items():
        if "qw" not in d or "sc" not in d:
            continue
        ref = dense_mods.get(m, {}).get("dense")
        if ref is None:
            continue
        deq = dequant_int4(d["qw"], d.get("qz"), d["sc"])
        # dense Linear.weight is [out, in] = [N, K]; the dequantised qweight is [K, N]
        if ref.shape != deq.shape:
            if ref.shape == deq.t().shape:
                ref = ref.t()
            else:
                continue
        e, c = stats(deq, ref)
        rows.append((e, c, m))
    rows.sort(reverse=True)
    if limit:
        rows = rows[:limit]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--a", required=True, help="checkpoint A (e.g. RTN)")
    ap.add_argument("--b", required=True, help="checkpoint B (e.g. GPTQ)")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    print(f"dense source: {a.dense}")
    dm = load_ckpt(a.dense)
    dense_mods = {m: d for m, d in dm.items() if "dense" in d}
    print(f"  dense linears: {len(dense_mods)}")

    out = {}
    for tag, path in (("RTN", a.a), ("GPTQ", a.b)):
        if not os.path.isdir(path):
            print(f"\n{tag}: MISSING {path}")
            continue
        rows = score(path, dense_mods)
        if not rows:
            print(f"\n{tag}: no comparable modules")
            continue
        mean_e = sum(r[0] for r in rows) / len(rows)
        mean_c = sum(r[1] for r in rows) / len(rows)
        out[tag] = (mean_e, mean_c, len(rows), rows)
        print(f"\n{tag}  ({path})")
        print(f"  modules compared : {len(rows)}")
        print(f"  mean relL2 error : {mean_e:.4f}")
        print(f"  mean cosine      : {mean_c:.5f}")
        print(f"  worst {a.top}:")
        for e, c, m in rows[:a.top]:
            print(f"    {e:8.4f}  cos={c:.4f}  {m}")

    if "RTN" in out and "GPTQ" in out:
        r, g = out["RTN"], out["GPTQ"]
        print("\n=== verdict")
        print(f"  RTN  mean relL2 {r[0]:.4f} | GPTQ mean relL2 {g[0]:.4f}  -> "
              f"{'GPTQ better' if g[0] < r[0] else 'NO improvement'} ({r[0]/max(g[0],1e-9):.2f}x)")
        print("  a drafter needs this error LOW: RTN scored 0/1792 accepted tokens in prod,"
              " the 8-bit PTQR drafter scored 86.5 %.")


if __name__ == "__main__":
    main()
