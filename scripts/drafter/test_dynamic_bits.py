#!/usr/bin/env python3
"""test_dynamic_bits.py -- does gptqmodel's `dynamic` actually apply per-module BITS?

If yes, a mixed-precision drafter (4-bit MLP, 8-bit attention) is expressible inside one
checkpoint and our per-module kernel dispatch already handles it -- no loader work.

Method: resolve the override for representative module names, then quantize a small model and
check the packed qweight shapes, which betray the bit width:
    bits 8 -> qweight [K/4, N]   (4 uint8  per int32)
    bits 4 -> qweight [K/8, N]   (8 nibbles per int32)
"""
import inspect, json, os, sys

import torch

from gptqmodel.quantization import GPTQConfig
from gptqmodel.quantization.config import _resolve_dynamic_override

DYN = {
    r".*self_attn.*": {"bits": 8},   # POSITIVE pattern: include, with an override
    r"-:.*selector.*": {},
    r"-:.*conv1d.*": {},
}

cfg = GPTQConfig(bits=4, group_size=128, sym=True, desc_act=False, lm_head=False,
                 dynamic=dict(DYN), true_sequential=True, offload_to_disk=False, device="cpu")
print("config bits:", cfg.bits, "| group:", cfg.group_size)
for name in ("layers.0.self_attn.q_proj", "layers.0.self_attn.o_proj",
             "layers.0.mlp.gate_proj", "layers.0.mlp.down_proj",
             "candidate_selector.hidden_projection", "layers.0.attention_conv.kernel_projection"):
    print(f"  {name:44s} -> {_resolve_dynamic_override(cfg.dynamic, name)}")

if "--quantize" not in sys.argv:
    print("\n[dry] resolver only; pass --quantize <model_dir> <out_dir> to prove it end to end")
    sys.exit(0)

base, out = sys.argv[sys.argv.index("--quantize") + 1], sys.argv[sys.argv.index("--quantize") + 2]

from datasets import Dataset
from gptqmodel import GPTQModel

rows = []
with open("/srv/patch-stage/quant/calib_hermes_v3_clean.jsonl") as f:
    for line in f:
        d = json.loads(line)
        t = d.get("text") or ""
        if len(t) > 200:
            rows.append({"text": t})
        if len(rows) >= 16:
            break
print(f"\nquantizing {base} with dynamic bits (16 samples) ...", flush=True)
m = GPTQModel.load(base, quantize_config=cfg, trust_remote_code=True)
m.quantize(calibration=Dataset.from_list(rows), batch_size=1)
m.save(out)
print("saved ->", out)

from safetensors import safe_open
import glob, struct, collections
shapes = {}
for f in sorted(glob.glob(out + "/*.safetensors")):
    with safe_open(f, framework="pt") as fh:
        for k in fh.keys():
            if k.endswith("qweight"):
                shapes[k] = tuple(fh.get_slice(k).get_shape())
def width(name, shape):
    return "?"  # unknown without K
groups = collections.Counter()
for k, sh in shapes.items():
    groups[("self_attn" in k, sh[0])] += 1
print("\nqweight first-dim by module kind (self_attn?, K/words) x count:")
for (isattn, kdim), c in sorted(groups.items()):
    print(f"  self_attn={isattn}  qweight.shape[0]={kdim}  x{c}")
print("\nsample:", list(shapes.items())[:4])
