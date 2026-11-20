#!/usr/bin/env python3
"""assemble_drafter.py -- graft a GPTQ-quantized drafter onto the drafter's real module tree.

gptqmodel quantizes the draft as a *plain qwen3 causal LM*: it emits `model.`-prefixed names,
invents `lm_head` / `embed_tokens`, and **never sees** the drafter-only modules
(`candidate_selector.*`, `fc.*`, `layers.N.attention_conv.*`, `layers.N.mlp_conv.*`).
Loading that as DFlash2DraftModel leaves 25 modules uninitialised.

The drafter's real inventory (the working RTN build) is exactly 186 tensors:
  140 quant (35 linears x qweight/qzeros/scales/g_idx)  +  46 dense
and 81 - 35 = 46, so the rule is mechanical:

  output = {SRC dense tensors whose module was NOT quantized}  U  {GPTQ quant tensors, `model.` stripped}

config.json is taken from the SOURCE (it carries the drafter arch + dflash_config) and only
`quantization_config` is injected from the GPTQ output. `quantize_config.json` is deliberately
NOT copied -- a stale one in the tree is what made gptqmodel take the from_quantized path and
demand qweights that don't exist.

Usage: python3 assemble_drafter.py --src <dense drafter> --gptq <quantized output> --out <dir>
"""
import argparse, json, os, re, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file


def load_all(path):
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        shards = sorted(set(json.load(open(idx))["weight_map"].values()))
    else:
        shards = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    t = {}
    for sh in shards:
        with safe_open(os.path.join(path, sh), framework="pt") as f:
            for k in f.keys():
                t[k] = f.get_tensor(k)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dense bf16 drafter (module tree of record)")
    ap.add_argument("--gptq", required=True, help="gptqmodel output (may be missing drafter modules)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="model.safetensors")
    a = ap.parse_args()

    src = load_all(a.src)
    q = load_all(a.gptq)
    print(f"src : {len(src)} tensors")
    print(f"gptq: {len(q)} tensors")

    # GPTQ quant tensors -> drafter names (drop the invented `model.` prefix, drop invented tensors)
    quant = {}
    dropped = []
    for k, v in q.items():
        if not k.endswith(("qweight", "qzeros", "scales", "g_idx")):
            dropped.append(k)
            continue
        nk = re.sub(r"^model\.", "", k)
        quant[nk] = v
    print(f"quant tensors kept: {len(quant)} | invented dropped: {len(dropped)} {dropped}")

    # modules that are now quantized -> their dense `.weight` must NOT come from src
    qmods = {re.sub(r"\.(qweight|qzeros|scales|g_idx)$", "", k) for k in quant}
    keep_dense = {k: v for k, v in src.items()
                  if not (k.endswith(".weight") and re.sub(r"\.weight$", "", k) in qmods)}
    print(f"dense kept from src: {len(keep_dense)} (src {len(src)} - {len(src)-len(keep_dense)} superseded)")

    out = {}
    out.update(keep_dense)
    out.update(quant)
    print(f"assembled: {len(out)} = {len(quant)} quant + {len(keep_dense)} dense")

    missing = [m for m in qmods if f"{m}.qweight" not in out]
    if missing:
        sys.exit(f"ABORT: quantized module missing qweight: {missing[:3]}")
    for bad in ("lm_head.weight", "model.embed_tokens.weight", "embed_tokens.weight"):
        if bad in out:
            sys.exit(f"ABORT: {bad} should not exist on a drafter")

    # ---- write
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, a.name), metadata={"format": "pt"})
    idx = {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in out.values())},
           "weight_map": {k: a.name for k in out}}
    json.dump(idx, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=2)

    # non-weight files from the source
    for f in os.listdir(a.src):
        if f.endswith((".json", ".jinja", ".model", ".txt", ".py")) and f not in (
                "model.safetensors.index.json", "quantize_config.json"):
            srcf, dstf = os.path.join(a.src, f), os.path.join(a.out, f)
            if not os.path.exists(dstf):
                shutil.copy2(srcf, dstf)
    # config: source tree + the GPTQ quantization_config
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    gcfg = json.load(open(os.path.join(a.gptq, "config.json")))
    cfg["quantization_config"] = gcfg.get("quantization_config")
    cfg["architectures"] = ["DFlash2DraftModel"]
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)

    c = json.load(open(os.path.join(a.out, "config.json")))
    qq = c.get("quantization_config") or {}
    print("\noutput:", a.out)
    print("  arch:", c.get("architectures"), "| dflash_config:", bool(c.get("dflash_config")))
    print("  quant:", {k: qq.get(k) for k in ("quant_method", "bits", "group_size", "sym", "desc_act", "lm_head")})
    print("  files:", sorted(os.listdir(a.out)))
    print("DONE")


if __name__ == "__main__":
    main()
