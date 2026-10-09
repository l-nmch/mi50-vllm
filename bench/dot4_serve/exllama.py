# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import os

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx906
else:

    def on_gfx906() -> bool:
        return False


# ---------------------------------------------------------------------------
# gfx906 dot4 W8A8 engine (port of brad/v029-dot4 onto the v0.31 line)
#
#   VLLM_GFX906_DOT4=col|pg   build the canonical [N,K] i8 layout + dispatch
#                             dot4 GEMM for M >= VLLM_GFX906_DOT4_MIN_M.
#   VLLM_GFX906_SINGLE_LAYOUT=1  THE 0-EXTRA-VRAM CUTOVER: after conversion,
#                             free the exllama packed tensors (w_q/w_zp/w_s)
#                             per layer; from then on EVERY shape runs dot4 —
#                             M <= 8 on the TG GEMV kernel, everything else on
#                             the dot4 GEMM. One resident weight copy.
#
# The vLLM cudagraph partition compiles with fullgraph semantics: any
# data-dependent branch or torch.compiler.disable break inside apply_weights
# aborts boot. The dispatch is therefore a registered custom op (opaque to
# dynamo/inductor, eager inside) with an in-place `out` (piecewise-capture
# convention). _DOT4_DISPATCH / _SINGLE_LAYOUT are module constants => the
# traced branch folds exactly like upstream's shape specialization.
# ---------------------------------------------------------------------------
_dot4_mode = os.getenv("VLLM_GFX906_DOT4", "0").strip().lower()  # 0|col|pg
DOT4_MIN_M = int(os.getenv("VLLM_GFX906_DOT4_MIN_M", "256"))
DOT4_TILE = os.getenv("VLLM_GFX906_DOT4_TILE", "44")
_SINGLE_LAYOUT = os.getenv("VLLM_GFX906_SINGLE_LAYOUT", "0") == "1"
DOT4_GEMV_MAX_M = int(os.getenv("VLLM_GFX906_DOT4_GEMV_MAX_M", "8"))
_dot4_lib = None


def _dot4_load_lib():
    global _dot4_lib
    if _dot4_lib is not None:
        return _dot4_lib
    if _dot4_mode not in ("col", "pg"):
        return None
    import ctypes

    path = os.getenv("VLLM_GFX906_DOT4_LIB", "/usr/local/lib/dot4_serve.so")
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    for pre in ("dot4_gemm_", "dot4_pg_"):
        for nm in ("44", "84", "48", "88", "168"):
            f = getattr(lib, pre + nm, None)
            if f is not None:
                # MUST set argtypes: ctypes truncates 64-bit data_ptrs to
                # 32-bit otherwise (sign-extended fault, 0xffffXXXX pattern).
                f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    g = getattr(lib, "dot4_gemv", None)
    if g is not None:
        g.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    _dot4_lib = lib
    return lib


def _build_dot4_layout(layer: torch.nn.Module, wq_name: str, ws_name: str, c) -> None:
    """Build the dot4 weight layouts from the RAW checkpoint tensors.

    Must run before the exllama in-place transforms. Sets layer._dot4_b
    ([N,K] i8 signed, K-fast) and layer._dot4_bs ([N] f16 for col mode,
    [K/128, N] f16 for pg mode); nothing is set if the gate/shape don't fit.

    col mode is chunked over K in two passes (absmax accumulate, then
    requant) so the per-layer transient peak is a K-slice of fp32, not
    K*N*4 (the SINGLE_LAYOUT 0-extra rule).
    """
    lib = _dot4_load_lib()
    if lib is None:
        return
    wq = getattr(layer, wq_name, None)
    ws = getattr(layer, ws_name, None)
    if not (isinstance(wq, torch.Tensor) and wq.dtype == torch.int32
            and isinstance(ws, torch.Tensor)):
        return
    K, N = wq.shape[0] * 4, wq.shape[1]
    if K % c.group_size != 0 or K % 4 != 0 or N < 32:
        return
    # unpack packed uint8 quads -> signed i8 [K, N].
    # CRITICAL: the permute(0,2,1) of [R,N,4] followed by reshape(K,N)
    # collapses to a VIEW (the [4,N] block is a contiguous region), so the
    # in-place sub_(128) would corrupt the checkpoint qweight in place
    # (observed: NaN exllama outputs + GPU page faults). Force the copy
    # with .contiguous() BEFORE the in-place op.
    w_i8 = (wq.view(torch.int8).reshape(wq.shape[0], N, 4)
                 .permute(0, 2, 1).contiguous().reshape(K, N).sub_(128))
    if _dot4_mode == "col":
        # exact gs128 dequant -> per-column requant (the lossy step; col mode
        # is a speed variant, quality-gated end-to-end before use).
        gs = c.group_size
        CH = 1024  # K-chunk (multiple of gs); fp32 slab = CH*N*4 bytes
        ws_rep = ws.repeat_interleave(gs, dim=0).float()  # [K,N] f32 (reused)
        col_amax = torch.zeros(N, dtype=torch.float32, device=w_i8.device)
        for k0 in range(0, K, CH):
            k1 = min(k0 + CH, K)
            dq = w_i8[k0:k1].to(torch.float32) * ws_rep[k0:k1]
            col_amax = torch.maximum(col_amax, dq.abs().amax(dim=0))
            del dq
        col_scale = (col_amax / 127.0).clamp_min(1e-12).to(torch.float16)
        del col_amax
        # TILED canonical layout [K/16][N][16B]: flat byte index (kc*N + n)*16 + j.
        # Both the lane-per-column GEMV and the reworked dot4 GEMM read this.
        b_nk = torch.empty(K // 16, N, 16, dtype=torch.int8, device=w_i8.device)
        inv = (1.0 / col_scale.float())
        for k0 in range(0, K, CH):
            k1 = min(k0 + CH, K)
            dq = w_i8[k0:k1].to(torch.float32) * ws_rep[k0:k1]
            chunk = torch.round(dq * inv).clamp_(-127, 127).to(torch.int8).t()
            nc = (k1 - k0) // 16
            b_nk[k0 // 16 : k1 // 16] = chunk.reshape(N, nc, 16).permute(1, 0, 2)
            del dq, chunk
        del ws_rep, inv
        bs = col_scale
    else:  # pg: exact group scales, no requant
        # TILED canonical [K/16][N][16B] (same layout as col mode above).
        b_nk = (
            w_i8.view(K // 16, 16, N).permute(0, 2, 1)
            .reshape(K // 16, N, 16).contiguous()
        )
        # clone: ws.contiguous() would alias the scales param, which the
        # in-place exllama v2 repack below then destroys.
        bs = ws.clone().contiguous()
    del w_i8
    setattr(layer, "_dot4_b", b_nk)
    setattr(layer, "_dot4_bs", bs)


def _dot4_act_quant(x: torch.Tensor):
    """x [M,K] f16 -> (aq [M,K] i8, asc [M] f16) via the shared kernel."""
    import ctypes

    lib = _dot4_lib
    M2, K2 = x.shape
    aq = torch.empty(M2, K2, dtype=torch.int8, device=x.device)
    asc = torch.empty(M2, dtype=torch.float16, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M2, K2, stream)
    return aq, asc


def _dot4_gemm_call(
    x: torch.Tensor, b_nk: torch.Tensor, bs: torch.Tensor, bias, out: torch.Tensor
) -> None:
    """Eager ctypes call into `out` — only ever invoked from inside
    _dot4_apply_op's body (eager context, never traced)."""
    import ctypes

    lib = _dot4_lib
    assert lib is not None, "_dot4_gemm_call requires VLLM_GFX906_DOT4=col|pg"
    M2, K2 = x.shape
    N2 = b_nk.shape[1]  # tiled [K/16, N, 16]
    aq, asc = _dot4_act_quant(x)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    fn = getattr(lib, ("dot4_gemm_" if _dot4_mode == "col" else "dot4_pg_") + DOT4_TILE)
    fn(aq.data_ptr(), b_nk.data_ptr(), asc.data_ptr(), bs.data_ptr(),
       out.data_ptr(), M2, N2, K2, stream)
    if bias is not None:
        out.add_(bias.to(torch.float16))


def _dot4_gemv_call(
    x: torch.Tensor, b_nk: torch.Tensor, bs: torch.Tensor, bias, out: torch.Tensor
) -> None:
    """TG skinny path (M <= 8): same layout/contract as the GEMM, reads the
    col-mode [N] per-column scales. Eager ctypes into `out`."""
    import ctypes

    lib = _dot4_lib
    assert lib is not None, "_dot4_gemv_call requires VLLM_GFX906_DOT4=col|pg"
    M2, K2 = x.shape
    N2 = b_nk.shape[1]  # tiled [K/16, N, 16]
    aq, asc = _dot4_act_quant(x)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.dot4_gemv(aq.data_ptr(), b_nk.data_ptr(), asc.data_ptr(), bs.data_ptr(),
                  out.data_ptr(), M2, N2, K2, stream)
    if bias is not None:
        out.add_(bias.to(torch.float16))


_DOT4_DISPATCH = _dot4_mode in ("col", "pg")


def _dot4_apply_body(
    x: torch.Tensor,
    dot4_b: torch.Tensor | None,
    dot4_bs: torch.Tensor | None,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    bits: int,
    v2: bool,
    out: torch.Tensor,
) -> None:
    if x.device.type != "cuda":
        raise RuntimeError("vllm_dot4::apply requires CUDA/HIP tensors")
    if _dot4_lib is not None and dot4_b is not None and dot4_bs is not None:
        x16 = x if x.dtype == torch.float16 else x.to(torch.float16)
        if _SINGLE_LAYOUT:
            # No exllama fallback exists (packed tensors freed): every shape
            # must run dot4 — GEMV for the skinny rows, GEMM for the rest.
            if x16.shape[0] <= DOT4_GEMV_MAX_M:
                _dot4_gemv_call(x16, dot4_b, dot4_bs, bias, out)
            else:
                _dot4_gemm_call(x16, dot4_b, dot4_bs, bias, out)
            return
        if x16.shape[0] >= DOT4_MIN_M:
            _dot4_gemm_call(x16, dot4_b, dot4_bs, bias, out)
            return
    # dual-mode exllama fallback — same math as the traced path below; result
    # is copied into the caller's out (tiny cost: only dot4-mode decode
    # M<MIN_M).
    x16 = x.to(torch.float16) if (on_gfx906() and x.dtype == torch.float32) else x
    tmp = ops.gptq_gemm(x16, w_q, w_zp, w_s, True, v2, bits)
    out.copy_(tmp)
    if bias is not None:
        out.add_(bias)


_dot4_apply_op = torch.library.custom_op(
    "vllm_dot4::apply", _dot4_apply_body, mutates_args=("out",)
)


@_dot4_apply_op.register_fake
def _dot4_apply_fake(x, dot4_b, dot4_bs, w_q, w_zp, w_s, bias, bits, v2, out):
    return None


class ExllamaLinearKernel(MPLinearKernel):
    SUPPORTED_QUANT_TYPES = [
        scalar_types.uint4b8,
        scalar_types.uint8b128,
        scalar_types.uint4,
    ]
    # In theory supports `scalar_types.uint2b2, scalar_types.uint3b4` too but
    # currently untested so not added to the list

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda_alike():
            return (
                False,
                "Exllama is only supported on CUDA and ROCm",
            )

        if c.partition_weight_shape[1] % (32 // c.weight_type.size_bits) != 0:
            return (
                False,
                "Output features must be a multiple of the pack "
                "factor (32 / num_bits) so that we can correctly "
                "pack the zero points",
            )

        if c.act_type != torch.float16 and not (
            on_gfx906() and c.act_type == torch.float32
        ):
            return False, "Exllama only supports float16 activations"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                f"Quant type ({c.weight_type}) not supported by "
                "Exllama, supported types are: "
                f"{cls.SUPPORTED_QUANT_TYPES}",
            )
        if c.weight_type == scalar_types.uint4 and not on_gfx906():
            return False, "AWQ Exllama routing is only enabled on gfx906"

        if c.group_size <= 0:
            return (
                False,
                f"Group size ({c.group_size}) must be positive, "
                "Exllama does not support channelwise quantization",
            )

        if c.full_weight_shape[0] % c.group_size != 0:
            return (
                False,
                f"Group size ({c.group_size}) does not evenly divide"
                " the number of input features "
                f"({c.full_weight_shape[0]})",
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        c = self.config
        device = getattr(layer, self.w_q_name).device

        if c.zero_points:
            def transform_w_zp(x):
                permute_param_layout_(x, input_dim=0, output_dim=1)
                return x.data.contiguous()

            self._transform_param(layer, self.w_zp_name, transform_w_zp)
        else:
            # For Exllama, we need to set a zero-point tensor if there is not one
            self.w_zp_name = "qzeros"
            assert c.weight_type.has_bias()
            groups = c.partition_weight_shape[0] // c.group_size
            out_features = c.partition_weight_shape[1]
            zero_bias = c.weight_type.bias if on_gfx906() else c.weight_type.bias - 1
            zeros = torch.full(
                (groups, out_features),
                zero_bias,
                dtype=torch.int32,
                device=device,
            )
            zeros = pack_quantized_values_into_int32(zeros, c.weight_type, packed_dim=1)
            setattr(
                layer, self.w_zp_name, torch.nn.Parameter(zeros, requires_grad=False)
            )

        # gfx906 dot4 W8A8 (VLLM_GFX906_DOT4=col|pg): build the [N,K] i8
        # weights + scales from the RAW layout. Must run before the in-place
        # transforms below (they mutate w_q in place and would corrupt it).
        if (
            c.weight_type == scalar_types.uint8b128
            and c.group_size == 128
        ):
            _build_dot4_layout(layer, self.w_q_name, self.w_s_name, c)

        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            x_cont = x.data.contiguous()
            ops.gptq_shuffle(x_cont, c.weight_type.size_bits)
            return x_cont

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = x.data.contiguous()
            dtype = (
                torch.float16
                if on_gfx906() and c.act_type == torch.float32
                else c.act_type
            )
            return x.to(dtype=dtype)

        # Repack weights and scales for Machete
        self._transform_param(layer, self.w_q_name, transform_w_q)
        self._transform_param(layer, self.w_s_name, transform_w_s)

        # SINGLE-LAYOUT cutover: the packed/dual tensors have no remaining
        # consumer — free them per layer (0 permanent extra vs exllama alone).
        if _SINGLE_LAYOUT and getattr(layer, "_dot4_b", None) is not None:
            for nm in (self.w_q_name, self.w_s_name, self.w_zp_name):
                if nm and getattr(layer, nm, None) is not None:
                    replace_parameter(
                        layer,
                        nm,
                        torch.nn.Parameter(
                            torch.empty(0, dtype=torch.int32, device=device),
                            requires_grad=False,
                        ),
                    )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config

        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        # dot4 W8A8 dispatch (VLLM_GFX906_DOT4=col|pg). The whole dispatch is
        # a compiler-opaque custom op — no runtime branch in traced code (the
        # cudagraph partition compiles fullgraph; a break here aborts boot).
        # _DOT4_DISPATCH / _SINGLE_LAYOUT are module constants => folded at
        # trace time; env off leaves the rest of this function byte-identical.
        # With _SINGLE_LAYOUT every M takes the op (the packed tensors are
        # freed; there is no traced fallback). Otherwise keep the
        # fastest-path shape check: decode graphs (M < DOT4_MIN_M) compile the
        # direct traced exllama path below, prefill graphs keep dot4.
        if (
            _DOT4_DISPATCH
            and c.group_size == 128
            and (_SINGLE_LAYOUT or int(x_2d.shape[0]) >= DOT4_MIN_M)
        ):
            w_q, w_s, w_zp = self._get_weight_params(layer)
            output = torch.empty(
                x_2d.shape[0],
                c.partition_weight_shape[1],
                device=x.device,
                dtype=torch.float16,
            )
            _dot4_apply_op(
                x_2d,
                getattr(layer, "_dot4_b", None),
                getattr(layer, "_dot4_bs", None),
                w_q,
                w_zp,
                w_s,
                bias,
                c.weight_type.size_bits,
                on_gfx906(),
                output,
            )
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            return output.reshape(out_shape)

        w_q, w_s, w_zp = self._get_weight_params(layer)
        # gfx906: AWQ (uint4) routing keeps fp16 scales and uses the GPTQv2
        # zero-point format; every other path keeps upstream's GPTQv1.
        use_v2_format = on_gfx906()

        assert w_zp is not None, "Zero points are required by Exllama"

        x_2d_fp16 = (
            x_2d.to(torch.float16)
            if on_gfx906() and x_2d.dtype == torch.float32
            else x_2d
        )

        output = ops.gptq_gemm(
            x_2d_fp16,
            w_q,
            w_zp,
            w_s,
            True,
            use_v2_format,
            c.weight_type.size_bits,
        )

        if output.dtype != x.dtype:
            output = output.to(x.dtype)

        if bias is not None:
            output.add_(bias)
        return output.reshape(out_shape)
