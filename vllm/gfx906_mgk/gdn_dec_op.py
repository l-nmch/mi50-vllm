"""Registered op for the gfx906 GDN recurrent decode kernel (row16 geometry).

Call site: qwen_gdn_linear_attn.py::_forward_core_decode_non_spec replaces the FLA
packed-decode call with torch.ops.vllm.mgk_gdn_decode(...). The op call is
UNCONDITIONAL in traced code; the gate (VLLM_GFX906_MGK_GDN=1) lives inside the
body (compile-cache-safe across arms). Fallback = the stock FLA Triton kernel.

Numerics: not bit-exact vs Triton (fp32 reduction order) but drift-bounded over
64 sequential steps (state ratio 0.95), 2.7x faster at TP4/b8 shapes.
"""
import ctypes
import logging
import os

import torch

from vllm.gfx906_mgk import mgk

logger = logging.getLogger(__name__)

_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB if _LIB is not False else None
    lib = mgk.mgk_lib()
    if lib is None or not hasattr(lib, "mgk_gdn_dec_launch"):
        _LIB = False
        return None
    lib.mgk_gdn_dec_launch.restype = ctypes.c_int
    lib.mgk_gdn_dec_launch.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    )
    _LIB = lib
    return lib


def _enabled():
    return os.environ.get("VLLM_GFX906_MGK_GDN", "0") == "1"


def _impl(mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor,
          dt_bias: torch.Tensor, state: torch.Tensor, out: torch.Tensor,
          state_idx: torch.Tensor, scale: float) -> torch.Tensor:
    """mutates state (in place) and out. Returns out."""
    lib = _lib()
    ok = (
        _enabled()
        and lib is not None
        and mixed_qkv.dtype == torch.float16
        and mixed_qkv.dim() == 2
        and state.dim() == 4
        and mixed_qkv.is_contiguous()
        and state.dtype == torch.float32
    )
    if not getattr(_impl, "_diag", False):
        _impl._diag = True
        logger.info(
            "MGK GDN diag: enabled=%s lib=%s dtype=%s dim=%s contig=%s state=%s shape=%s",
            _enabled(), lib is not None, mixed_qkv.dtype, mixed_qkv.dim(),
            mixed_qkv.is_contiguous(), state.dtype, tuple(mixed_qkv.shape),
        )
    if ok:
        B = int(mixed_qkv.shape[0])
        HV = int(state.shape[1])
        V = int(state.shape[2])
        K = int(state.shape[3])
        row = int(mixed_qkv.shape[1])
        H = (row - HV * V) // (2 * K)
        if H > 0 and 2 * H * K + HV * V == row and V == 128 and K == 128:
            if not getattr(_impl, "_logged", False):
                logger.info("MGK GDN decode kernel FIRST RUN (B=%d H=%d HV=%d)", B, H, HV)
                _impl._logged = True
            rc = lib.mgk_gdn_dec_launch(
                mixed_qkv.data_ptr(), a.data_ptr(), b.data_ptr(),
                A_log.data_ptr(), dt_bias.data_ptr(),
                state.data_ptr(), out.data_ptr(), state_idx.data_ptr(),
                B, H, HV, K, V, float(scale), 1,
                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
            )
            if rc != 0:
                raise RuntimeError(f"mgk_gdn_dec_launch failed rc={rc}")
            return out
    # stock fallback: the FLA Triton packed decode (same semantics, in place on `state`)
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode as _fla,
    )
    _o, _ht = _fla(mixed_qkv, a, b, A_log, dt_bias, float(scale), state, out,
                   state_idx, use_qk_l2norm_in_kernel=True)
    return out


def _fake(mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor,
          dt_bias: torch.Tensor, state: torch.Tensor, out: torch.Tensor,
          state_idx: torch.Tensor, scale: float) -> torch.Tensor:
    return out


from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op(
    "mgk_gdn_decode", _impl,
    mutates_args=["state", "out"], fake_impl=_fake,
)
