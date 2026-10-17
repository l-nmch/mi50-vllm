"""Registered op: gfx906 GDN spec-verify recurrent kernel (row16) replacing
fused_sigmoid_gating_delta_rule_update on this stack, runtime-gated.

Call site: qwen_gdn_linear_attn.py::_forward_core (spec branch). Gate:
VLLM_GFX906_MGK_GDN=1 enables the kernel; otherwise the FLA Triton reference runs.
Debug: create /tmp/mgk_gdn_dbg to log an in-situ kernel-vs-reference comparison
for the first calls (clone before launch; clones are expensive, debug only).
"""
import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)
_LIB = None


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
    if lib is None or not hasattr(lib, "mgk_gdn_spec_launch"):
        _LIB = False
        return None
    lib.mgk_gdn_spec_launch.restype = ctypes.c_int
    lib.mgk_gdn_spec_launch.argtypes = (
        [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    )
    _LIB = lib
    return lib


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


def _impl(A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
          q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial_state: torch.Tensor,
          cu_seqlens: torch.Tensor, ssm_state_indices: torch.Tensor,
          num_accepted_tokens: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _lib()
    if not getattr(_impl, "_diag0", False):
        _impl._diag0 = True
        try:
            logger.info(
                "MGK GDN spec raw: q=%s%s k=%s v=%s a=%s b=%s st=%s/%s cs=%s idx=%s nacc=%s lib=%s",
                tuple(q.shape), tuple(q.stride()), tuple(k.stride()), tuple(v.stride()),
                tuple(a.stride()), tuple(b.stride()), tuple(initial_state.shape),
                tuple(initial_state.stride()), initial_state.is_contiguous(),
                tuple(ssm_state_indices.shape), tuple(num_accepted_tokens.shape), lib is not None,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("MGK GDN spec raw log failed: %s", e)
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
            if not getattr(_impl, "_diag2", False):
                _impl._diag2 = True
                logger.info(
                    "MGK GDN spec tensors: cu=%s ssmidx=%s nacc=%s state=%s/%s strides=%s qstride=%s",
                    tuple(cu_seqlens.shape), tuple(ssm_state_indices.shape),
                    tuple(num_accepted_tokens.shape), initial_state.dtype,
                    tuple(initial_state.shape), tuple(initial_state.stride()), tuple(q.stride()),
                )
                logger.info(
                    "MGK GDN spec strides2: a=%s b=%s v=%s A_log=%s dt_bias=%s", tuple(a.stride()), tuple(b.stride()), tuple(v.stride()),
                    tuple(A_log.stride()), tuple(dt_bias.stride()),
                )
            a = a.contiguous(); b = b.contiguous()
            A_log = A_log.contiguous(); dt_bias = dt_bias.contiguous()
            cu_i = cu_seqlens.to(torch.int32).contiguous()
            idx_i = ssm_state_indices.to(torch.int32).contiguous()
            nacc_i = num_accepted_tokens.to(torch.int32).contiguous()
            out = torch.empty(T, HV * V, dtype=torch.float16, device=q.device)
            _dbg = os.path.exists("/tmp/mgk_gdn_dbg") and getattr(_impl, "_cmp", 0) < 3
            _st_pre = initial_state.clone() if _dbg else None
            if not getattr(_impl, "_logged", False):
                logger.info("MGK GDN spec kernel FIRST RUN (T=%d H=%d HV=%d N=%d)", T, H, HV, N)
                _impl._logged = True
            rc = lib.mgk_gdn_spec_launch(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(),
                A_log.data_ptr(), dt_bias.data_ptr(), initial_state.data_ptr(), out.data_ptr(),
                cu_i.data_ptr(), idx_i.data_ptr(), nacc_i.data_ptr(),
                T, H, HV, K, V, float(scale), width, N, int(initial_state.stride(0)),
                ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
            )
            if rc != 0:
                raise RuntimeError(f"mgk_gdn_spec_launch failed rc={rc}")
            _impl._n = getattr(_impl, "_n", 0) + 1
            if _impl._n % 2000 == 0:
                logger.info("MGK GDN spec calls=%d", _impl._n)
            if _dbg:
                _impl._cmp = getattr(_impl, "_cmp", 0) + 1
                try:
                    o2, _ = _ref(A_log, a, b, dt_bias, q, k, v, scale, _st_pre,
                                 cu_i, idx_i, nacc_i)
                    d_o = (out - o2.reshape(T, HV * V)).abs().max().item()
                    d_s = (initial_state - _st_pre).abs().max().item()
                    logger.info(
                        "MGK GDN spec CMP: max|d_o|=%.3e max|d_state|=%.3e nacc=%s cs=%s",
                        d_o, d_s, nacc_i.tolist()[:10], cu_i.tolist()[:11],
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("MGK GDN spec CMP failed: %s", e)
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
