#!/usr/bin/env python3
"""op_test.py — numerical equivalence of mgk_gdn_decode vs FLA, INCLUDING strided (padded) layouts.

The real serving path hands the op a non-contiguous mixed_qkv view and a state whose slot stride is
padded (measured stride=(200704, 16384, 128, 1)). This test reproduces that.
"""
import torch

torch.manual_seed(0)
dev = "cuda"
B, H, HV, K, V = 4, 2, 16, 128, 128          # TP4 serving shape (HV/H = 8)
SLOTS = 8
PAD_QKV = 128                                  # row padding for mixed_qkv

W = 2 * H * K + HV * V
qkv_big = torch.randn(B, W + PAD_QKV, device=dev, dtype=torch.float16) * 0.1
mixed = qkv_big[:, :W]                         # non-contiguous row view (stride0 = W+PAD_QKV)

a = torch.randn(B, HV, device=dev, dtype=torch.float16) * 0.5
b = torch.randn(B, HV, device=dev, dtype=torch.float16) * 0.5
A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.5
dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.5

st_big = torch.randn(2 * SLOTS, HV, V, K, device=dev, dtype=torch.float32) * 0.05
state0 = st_big[::2]                           # slot stride 2*HV*V*K (non-contiguous)
idx = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int32)
scale = float(K) ** -0.5

from vllm.gfx906_mgk import gdn_dec_op  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (  # noqa: E402
    fused_recurrent_gated_delta_rule_packed_decode as fla,
)

print(f"mixed strides={mixed.stride()}  state strides={state0.stride()}  contig={state0.is_contiguous()}")

out_ref = torch.empty(B, 1, HV, V, device=dev, dtype=torch.float16)
st_ref_big = st_big.clone()
st_ref = st_ref_big[::2]
fla(mixed, a, b, A_log, dt_bias, scale, st_ref, out_ref, idx, use_qk_l2norm_in_kernel=True)

out_gdn = torch.empty_like(out_ref)
st_gdn_big = st_big.clone()
st_gdn = st_gdn_big[::2]
gdn_dec_op._impl(mixed, a, b, A_log, dt_bias, st_gdn, out_gdn, idx, scale)

d_out = (out_ref.float() - out_gdn.float()).abs()
d_st = (st_ref - st_gdn).abs()
print(f"out   max|d|={d_out.max().item():.3e} mean|d|={d_out.mean().item():.3e}")
print(f"state max|d|={d_st.max().item():.3e} mean|d|={d_st.mean().item():.3e}")
print("out ref:", [round(float(x), 5) for x in out_ref[0, 0, 0, :6]])
print("out gdn:", [round(float(x), 5) for x in out_gdn[0, 0, 0, :6]])
print("VERDICT:", "PASS" if d_out.max().item() < 1e-3 and d_st.max().item() < 1e-4 else "FAIL")
