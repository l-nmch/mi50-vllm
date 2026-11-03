#!/usr/bin/env python3
"""bench_gdn_decode.py — time the GDN decode path in isolation at production shapes.

Why: after retiring the MoE bucket (6.4 ms, at roofline) and attention (~2 ms via the context split),
~66 ms of the ~90 ms step is unattributed and must be per-step/context-independent. GDN runs on 36 of
48 layers via a Triton/custom path (the fused kernel is ineligible on gfx906/fp16), so it is the prime
suspect. Instrumentation does not work on this stack (kineto gives no device events; CUDA-event ledgers
produce impossible numbers), so this measures the kernel directly — the method that worked for the MoE GEMM.

Shapes from config.json:
    linear_num_key_heads 16 x linear_key_head_dim 128   -> q,k width 2048
    linear_num_value_heads 48 x linear_value_head_dim 128 -> v width 6144
    linear_conv_kernel_dim 4  -> conv_state [slots, 10240, 3], conv_weights [10240, 4]
    mixed_qkv width = 2048 + 2048 + 6144 = 10240
    recurrent state   [slots, 48, 128, 128]
    decode tokens M = 4 (spec k=3 verify)
"""
import time

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

CH = 10240          # mixed_qkv channels
KV = 4              # conv kernel width
VH, KD, VD = 48, 128, 128
M = 4               # tokens per decode step (1 + spec k)
SLOTS = 8           # state slots (>= max seqs)
REPS = 30


def mk(dev="cuda"):
    t = {}
    t["mixed_qkv"] = torch.randn(M, CH, dtype=torch.float16, device=dev) * 0.1
    t["conv_state"] = torch.randn(SLOTS, CH, KV - 1, dtype=torch.float16, device=dev) * 0.1
    t["conv_w"] = torch.randn(CH, KV, dtype=torch.float16, device=dev) * 0.1
    t["conv_b"] = torch.randn(CH, dtype=torch.float16, device=dev) * 0.1
    t["a"] = torch.randn(M, VH, dtype=torch.float32, device=dev) * 0.1
    t["b"] = torch.randn(M, VH, dtype=torch.float32, device=dev) * 0.1
    t["A_log"] = torch.randn(VH, dtype=torch.float32, device=dev)
    t["dt_bias"] = torch.randn(VH, dtype=torch.float32, device=dev) * 0.1
    t["state"] = torch.randn(SLOTS, VH, KD, VD, dtype=torch.float32, device=dev) * 0.01
    t["output_gate"] = torch.randn(M, VH * VD, dtype=torch.float16, device=dev) * 0.1
    t["norm_w"] = torch.randn(VD, dtype=torch.float16, device=dev) * 0.1
    t["out"] = torch.zeros(M, VH * VD, dtype=torch.float16, device=dev)
    t["state_indices"] = torch.arange(M, dtype=torch.int32, device=dev).view(1, M)
    t["cu_seqlens"] = torch.tensor([0, M], dtype=torch.int32, device=dev)
    t["num_accepted"] = torch.tensor([M], dtype=torch.int32, device=dev)
    return t


def timeit(fn, reps=REPS):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e6


def main():
    dev = "cuda"
    print(f"GDN decode isolation: M={M} tokens, channels={CH}, v_heads={VH}, k_dim={KD}, v_dim={VD}, reps={REPS}")

    # 1) causal_conv1d_update
    t = mk()
    try:
        fn_conv = lambda: causal_conv1d_update(
            t["mixed_qkv"], t["conv_state"], t["conv_w"], t["conv_b"], "silu",
            conv_state_indices=t["state_indices"][:, 0],
            num_accepted_tokens=t["num_accepted"],
            query_start_loc=t["cu_seqlens"],
            max_query_len=M, validate_data=False,
        )
        us = timeit(fn_conv)
        print(f"  causal_conv1d_update            {us:8.1f} us")
    except Exception as ex:
        print(f"  causal_conv1d_update FAILED: {type(ex).__name__}: {ex}")

    # 2) fused_gdn_decode_post_conv_mtp (the recurrent core)
    t = mk()
    try:
        fn_core = lambda: ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=t["mixed_qkv"], a=t["a"], b=t["b"], A_log=t["A_log"], dt_bias=t["dt_bias"],
            state_indices=t["state_indices"], cu_seqlens=t["cu_seqlens"],
            num_accepted_tokens=t["num_accepted"], state=t["state"],
            output_gate=t["output_gate"], norm_weight=t["norm_w"], out=t["out"],
            scale=KD ** -0.5, norm_eps=1e-5, output_gate_activation="silu",
        )
        us = timeit(fn_core)
        print(f"  fused_gdn_decode_post_conv_mtp  {us:8.1f} us")
        print(f"  -> per step, 36 GDN layers: {(us * 36) / 1000.0:.2f} ms")
    except Exception as ex:
        print(f"  fused_gdn_decode_post_conv_mtp FAILED: {type(ex).__name__}: {ex}")
        import inspect
        try:
            print("  signature:", inspect.signature(ops.fused_gdn_decode_post_conv_mtp))
        except Exception:
            pass


if __name__ == "__main__":
    main()
