#!/usr/bin/env python3
"""Bit-exactness gate: build_mlp_shards(layer 3, rank r) vs the verified real_mlp bins."""
import sys
import numpy as np
sys.path.insert(0, ".")
from weights import build_mlp_shards  # noqa: E402

P = "/srv/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
REF = "/srv/patch-stage/megakernel-proto/real_mlp"
refs = {"gu": "gu_i8.bin", "gu_z": "gu_z_i8.bin", "gu_sc": "gu_sc_f32.bin",
        "dn": "dn_i8.bin", "dn_z": "dn_z_i8.bin", "dn_sc": "dn_sc_f32.bin"}
ok = True
for rank in range(4):
    sh = build_mlp_shards(P, 3, rank)
    for name, fn in refs.items():
        ref = np.fromfile(f"{REF}/rank{rank}/{fn}", dtype=sh[name].dtype).reshape(sh[name].shape)
        same = np.array_equal(sh[name], ref)
        ok &= same
        print(f"rank{rank} {name:6s} {sh[name].shape} exact={same}")
print("BRIDGE_BITEXACT" if ok else "BRIDGE_MISMATCH")
sys.exit(0 if ok else 1)
