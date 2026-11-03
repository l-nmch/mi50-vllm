#!/usr/bin/env python3
"""bench_gdn_core.py — time the GDN recurrent core (the non-fused decode path) in isolation.

The decode path that actually runs on gfx906 is `_forward_core_decode_non_spec` ->
`fused_recurrent_gated_delta_rule_packed_decode` (the `fused_gdn_decode_post_conv_mtp` op is NOT registered
here; `enable_fused_gdn_decode` is False because gdn_decode_kernel resolves to 'triton').

This is the last big unknown: ~63 ms of the ~90 ms step is unattributed, GDN covers 36 of 48 layers, and
nothing else per-step is large enough to hold it.

Shapes from config.json: q,k = 16 heads x 128 = 2048 each; v = 48 heads x 128 = 6144; mixed_qkv 10240;
state [slots, 48, 128, 128]; decode tokens M = 4.
"""
import time

import torch

from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
)

CH = 10240
KD, VD, VH = 128, 128, 48
import os as _os
M = int(_os.environ.get("BENCH_M", "4"))   # their decode budget used MTP=0 => M=1; ours is M=4 (spec k=3)
SLOTS = 8
REPS = 50
# production forces fp32 recurrent state (--mamba-ssm-cache-dtype float32). Measure whether the per-call
# cost is state-traffic-bound by comparing against fp16 state.
_STATE_DTYPE = torch.float32 if _os.environ.get("BENCH_STATE_DTYPE", "float32") == "float32" else torch.float16


def mk(dev="cuda"):
    t = {}
    t["mixed_qkv"] = (torch.randn(M, CH, dtype=torch.float16, device=dev) * 0.1)
    t["a"] = torch.randn(M, VH, dtype=torch.float32, device=dev) * 0.1
    t["b"] = torch.randn(M, VH, dtype=torch.float32, device=dev) * 0.1
    t["A_log"] = torch.randn(VH, dtype=torch.float32, device=dev)
    t["dt_bias"] = torch.randn(VH, dtype=torch.float32, device=dev) * 0.1
    t["state"] = torch.randn(SLOTS, VH, KD, VD, dtype=_STATE_DTYPE, device=dev) * 0.01
    t["out"] = torch.zeros(M, 1, VH, VD, dtype=torch.float16, device=dev)   # (T, 1, VH, VD) per the op
    t["idx"] = torch.arange(M, dtype=torch.int32, device=dev)
    return t


def main():
    t = mk()
    def call():
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=t["mixed_qkv"], a=t["a"], b=t["b"],
            A_log=t["A_log"], dt_bias=t["dt_bias"], scale=KD ** -0.5,
            initial_state=t["state"], out=t["out"],
            ssm_state_indices=t["idx"], use_qk_l2norm_in_kernel=True,
        )
    try:
        call(); torch.cuda.synchronize()
        print("call OK")
    except Exception as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        import inspect
        try:
            print("signature:", inspect.signature(fused_recurrent_gated_delta_rule_packed_decode))
        except Exception:
            pass
        return
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(REPS):
        call()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / REPS * 1e6
    print(f"fused_recurrent_gated_delta_rule_packed_decode  {us:8.1f} us/call")
    print(f"  -> x36 GDN layers = {us*36/1000.0:.2f} ms/step")


if __name__ == "__main__":
    main()
