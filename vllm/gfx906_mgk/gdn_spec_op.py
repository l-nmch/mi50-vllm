"""Registered op: gfx906 GDN spec-verify kernel (row16, registers-resident state).

Replaces fused_sigmoid_gating_delta_rule_update for the DFlash2 verify shape.
Two compiled geometries, picked by sequence count at call time:
  r64  (BV=64)  -> N < 10   (measured up to 5x vs Triton at N=1..8)
  r128 (BV=128) -> N >= 10  (measured 1.23x at the warmup/profile shape)
Gate: VLLM_GFX906_MGK_GDN=1 and no /tmp/mgk_gdn_off. Fallback = FLA Triton reference.
A shape histogram logs the real (T, N) mix every 512 calls.
"""
import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)
_LIB = None
_LAUNCH = {}


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB if _LIB is not False else None
    lib = None
    try:
        from vllm.gfx906_mgk import mgk
        lib = mgk.mgk_lib()
    except Exception:  # noqa: BLE001
        lib = None
    if lib is None:
        _lp = os.environ.get("VLLM_GFX906_MGK_LIB", "")
        if _lp and os.path.exists(_lp):
            try:
                lib = ctypes.CDLL(_lp)
            except OSError as e:
                logger.warning("MGK GDN spec: direct load failed: %s", e)
    if lib is None:
        _LIB = False
        return None
    ARG = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    for name in ("mgk_gdn_spec_r64_launch", "mgk_gdn_spec_r128_launch", "mgk_gdn_spec_launch"):
        if hasattr(lib, name):
            fn = getattr(lib, name)
            fn.restype = ctypes.c_int
            fn.argtypes = ARG
            _LAUNCH[name] = fn
    _LIB = lib if _LAUNCH else False
    return _LIB if _LIB is not False else None


def _enabled():
    return os.environ.get("VLLM_GFX906_MGK_GDN", "0") == "1" and not os.path.exists("/tmp/mgk_gdn_off")


def _ref(A_log, a, b, dt_bias, q, k, v, scale, initial_state, cu_seqlens,
         ssm_state_indices, num_accepted_tokens):
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update as _f,
    )
    return _f(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, scale=scale,
              initial_state=initial_state, inplace_final_state=True,
              cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices,
              num_accepted_tokens=num_accepted_tokens, use_qk_l2norm_in_kernel=True)


def _pick(nseq):
    if nseq >= 10 and "mgk_gdn_spec_r128_launch" in _LAUNCH:
        return "mgk_gdn_spec_r128_launch"
    if "mgk_gdn_spec_r64_launch" in _LAUNCH:
        return "mgk_gdn_spec_r64_launch"
    return "mgk_gdn_spec_launch"


def _impl(A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
          q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial_state: torch.Tensor,
          cu_seqlens: torch.Tensor, ssm_state_indices: torch.Tensor,
          num_accepted_tokens: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _lib()
    if q.dim() == 3 and v.dim() == 3:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    ok = (
        _enabled() and lib is not None
        and q.dtype == torch.float16 and v.dtype == torch.float16
        and initial_state.dtype == torch.float32
        and q.dim() == 4 and v.dim() == 4 and q.shape[0] == 1
        and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        and initial_state.stride(1) == initial_state.shape[2] * initial_state.shape[3]
        and initial_state.stride(2) == initial_state.shape[3]
        and initial_state.stride(3) == 1
    )
    if ok:
        T = int(q.shape[1]); H = int(q.shape[2]); K = int(q.shape[3])
        HV = int(v.shape[2]); V = int(v.shape[3])
        N = int(cu_seqlens.shape[0]) - 1
        width = int(ssm_state_indices.stride(0)) if ssm_state_indices.dim() == 2 else int(ssm_state_indices.shape[1])
        if K == 128 and V == 128 and q.shape[1] == k.shape[1]:
            hist = getattr(_impl, "_hist", None)
            if hist is None:
                hist = _impl._hist = {}
            key = (T, N)
            hist[key] = hist.get(key, 0) + 1
            n = sum(hist.values())
            if n % 512 == 0:
                top = sorted(hist.items(), key=lambda kv: -kv[1])[:6]
                logger.info("MGK GDN spec shape histogram (calls=%d): %s", n,
                            ", ".join(f"T{t}/N{nseq}x{c}" for (t, nseq), c in top))
            a = a.contiguous(); b = b.contiguous()
            A_log = A_log.contiguous(); dt_bias = dt_bias.contiguous()
            cu_i = cu_seqlens.to(torch.int32).contiguous()
            idx_i = ssm_state_indices.to(torch.int32).contiguous()
            nacc_i = num_accepted_tokens.to(torch.int32).contiguous()
            out = torch.empty(T, HV * V, dtype=torch.float16, device=q.device)
            if not getattr(_impl, "_logged", False):
                _impl._logged = True
                logger.info("MGK GDN spec kernel FIRST RUN (T=%d H=%d HV=%d N=%d geom=%s)",
                            T, H, HV, N, _pick(N))
            launch = _LAUNCH[_pick(N)]
            rc = launch(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
                A_log.data_ptr(), dt_bias.data_ptr(), initial_state.data_ptr(), out.data_ptr(),
                cu_i.data_ptr(), idx_i.data_ptr(), nacc_i.data_ptr(),
                T, H, HV, K, V, float(scale), width, N, int(initial_state.stride(0)),
                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
            )
            if rc != 0:
                raise RuntimeError(f"mgk_gdn_spec_launch failed rc={rc}")
            return out.view(1, T, HV, V), initial_state
    return _ref(A_log, a, b, dt_bias, q, k, v, scale, initial_state, cu_seqlens,
                ssm_state_indices, num_accepted_tokens)


def _fake(A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
          q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial_state: torch.Tensor,
          cu_seqlens: torch.Tensor, ssm_state_indices: torch.Tensor,
          num_accepted_tokens: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    if q.dim() == 3:
        T, HV, V = q.shape[0], v.shape[1], v.shape[2]
    else:
        T, HV, V = q.shape[1], v.shape[2], v.shape[3]
    return torch.empty(1, T, HV, V, dtype=q.dtype, device=q.device), initial_state


from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op(
    "mgk_gdn_spec", _impl,
    mutates_args=["initial_state"], fake_impl=_fake,
)
