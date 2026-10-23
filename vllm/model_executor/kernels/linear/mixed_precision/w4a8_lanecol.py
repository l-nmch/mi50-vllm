# SPDX-License-Identifier: Apache-2.0
# W4A8 gs128 lane-per-column GEMV kernel (gfx906 dot4 family).
#
# ADDITIVE kernel: selected only for uint4 + symmetric + group_size 128
# checkpoints on gfx906. The W8A8 path (ExllamaLinearKernel + dot4_serve.so)
# is untouched; this module ships its own lib (w4a8_lanecol.so) and reuses the
# PROVEN dot4 act-quant (dot4_act_quant_f16 from dot4_serve.so).
#
#   M <= 8  : w4a8_gemv_{1,2,4,8}  (gs128 kernel, bit-exact vs int64 CPU ref;
#             1.56x/1.70x/1.41x/1.01x vs the W8A8 i8 kernel at M=1/2/4/8)
#   M > 8   : ops.gptq_gemm fallback on the resident packed tensors (the stock
#             path benchmarked at PP 1904->545 tok/s on the 4B W4A8)
#
# Kernel weight contract (dot4_w4a8_lanecol_gs.cu):
#   B   : u4 offset-binary (+8), tiled [K/32][N][4 words] — word order along K,
#         nibble = k%8 low-first (the gptq pack order, no shuffle needed)
#   Ws  : f16 [K/128][N] per-(group, column) scales
#   Rsg : int32 [M][K/128] per-group activation rowsums (w4a8_perm_rowsum)
#   AQp : int8 activations in PERM32 order

import ctypes
import os

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .MPLinearKernel import MPLinearKernel

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx906
else:

    def on_gfx906() -> bool:
        return False

SERVE_LIB = os.getenv("VLLM_W4A8_LIB", "/usr/local/lib/w4a8_lanecol.so")
ACTQUANT_LIB = os.getenv("VLLM_GFX906_DOT4_LIB", "/usr/local/lib/dot4_serve.so")
W4A8_GEMV_MAX_M = 8

_w4a8_lib = None
_actq_lib = None


def _load_libs():
    global _w4a8_lib, _actq_lib
    if _w4a8_lib is None:
        lib = ctypes.CDLL(SERVE_LIB)
        for mm in (1, 2, 4, 8):
            f = getattr(lib, f"w4a8_gemv_{mm}")
            f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [
                ctypes.c_void_p
            ]
        f = getattr(lib, "w4a8_perm_rowsum")
        f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        _w4a8_lib = lib
    if _actq_lib is None:
        lib = ctypes.CDLL(ACTQUANT_LIB)
        lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [
            ctypes.c_void_p
        ]
        _actq_lib = lib
    return _w4a8_lib, _actq_lib


def _act_quant(x: torch.Tensor):
    """x [M,K] f16 -> (aq [M,K] i8, asc [M] f16) — the proven prod kernel."""
    _, actq = _load_libs()
    m, k = x.shape
    aq = torch.empty(m, k, dtype=torch.int8, device=x.device)
    asc = torch.empty(m, dtype=torch.float16, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    actq.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), m, k, stream)
    return aq, asc


def _apply_body(
    x: torch.Tensor,
    b: torch.Tensor,
    asc_unused: torch.Tensor,
    ws: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
    bits: int,
    out: torch.Tensor,
) -> None:
    if x.device.type != "cuda":
        raise RuntimeError("vllm_w4a8::apply requires CUDA/HIP tensors")
    lib, actq = _load_libs()
    m, k = x.shape
    ng = k >> 7
    aq, asc = _act_quant(x)
    aqp = torch.empty_like(aq)
    rsg = torch.empty(m, ng, dtype=torch.int32, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.w4a8_perm_rowsum(aq.data_ptr(), aqp.data_ptr(), rsg.data_ptr(), m, k, stream)
    n = out.shape[-1]
    fn = getattr(lib, f"w4a8_gemv_{min(m, W4A8_GEMV_MAX_M)}")
    fn(
        aqp.data_ptr(),
        b.data_ptr(),
        asc.data_ptr(),
        asc_unused.data_ptr(),  # per-column Bs (unity for gs128 checkpoints)
        ws.data_ptr(),
        rsg.data_ptr(),
        out.data_ptr(),
        n,
        k,
        stream,
    )
    _ = actq, w_q, w_zp, w_s, bits  # resident for the traced fallback path only
    if bias is not None:
        out.add_(bias.to(torch.float16))


_w4a8_apply_op = torch.library.custom_op(
    "vllm_w4a8::apply", _apply_body, mutates_args=("out",)
)


@_w4a8_apply_op.register_fake
def _w4a8_apply_fake(x, b, asc_unused, ws, w_q, w_zp, w_s, bias, bits, out):
    return None


class W4A8LanecolKernel(MPLinearKernel):
    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @classmethod
    def can_implement(cls, c) -> tuple[bool, str | None]:
        if not on_gfx906():
            return False, "W4A8 lanecol is only enabled on gfx906"
        if c.weight_type != scalar_types.uint4b8:
            return False, "W4A8 lanecol requires uint4b8 (GPTQ offset-binary) weights"
        if c.zero_points:
            return False, "W4A8 lanecol requires symmetric quant (no zero points)"
        if c.group_size != 128:
            return False, "W4A8 lanecol requires group_size 128"
        if c.act_type != torch.float16:
            return False, "W4A8 lanecol requires float16 activations"
        k_in = c.partition_weight_shape[0]
        if k_in % 256 != 0:
            return False, "K must be a multiple of 256 for the W4A8 GEMV"
        if c.partition_weight_shape[1] % 64 != 0:
            return False, "N must be a multiple of 64 for the W4A8 GEMV"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        c = self.config
        device = getattr(layer, self.w_q_name).device

        w_q = getattr(layer, self.w_q_name).data
        w_s = getattr(layer, self.w_s_name).data

        # orientations: qweight [K/32, N] int32 packed along K (gptq pack order);
        # scales [NG, N] (transpose if the loader produced [N, NG])
        if w_s.dim() == 2 and w_s.shape[0] != c.full_weight_shape[0] // c.group_size \
                and w_s.shape[1] == c.full_weight_shape[0] // c.group_size:
            w_s = w_s.t()
        w_s = w_s.contiguous()

        # tiled u4 B: the packed words per column ARE the stream order the
        # kernel wants (byte = word, nibble = k%8) — a pure view per column.
        tiled = w_q.contiguous().to(torch.uint8).reshape(
            w_q.shape[0], w_q.shape[1], 4
        )  # [K/32][N][4] u8 = 16 B per (chunk, column)

        ng = c.full_weight_shape[0] // c.group_size
        ws = w_s.reshape(ng, -1).to(torch.float16).contiguous()

        # zero-point for the M>8 gptq_gemm fallback (sym, bias 8 on gfx906).
        # Expose it under the standard name the base class looks up too.
        if not getattr(self, "w_zp_name", None):
            self.w_zp_name = "qzeros"
        out_features = c.partition_weight_shape[1]
        zeros = torch.full((ng, out_features), 8, dtype=torch.int32, device=device)
        zeros = pack_quantized_values_into_int32(zeros, c.weight_type, packed_dim=1)

        ones = torch.ones(out_features, dtype=torch.float16, device=device)

        replace_parameter(
            layer,
            "_w4a8_b",
            replace_param(tiled, device),
        )
        replace_parameter(layer, "_w4a8_ws", replace_param(ws, device))
        replace_parameter(layer, "_w4a8_bs1", replace_param(ones, device))
        # packed zeros param for the fallback (exllama v2 zero-point format)
        replace_parameter(
            layer,
            "_w4a8_qzeros",
            replace_param(zeros, device),
        )
        setattr(layer, self.w_zp_name, replace_param(zeros, device))
        _ = c

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (cfg.partition_weight_shape[1],)

        w_q, w_s, _ = self._get_weight_params(layer)
        b = getattr(layer, "_w4a8_b", None)
        ws = getattr(layer, "_w4a8_ws", None)
        bs1 = getattr(layer, "_w4a8_bs1", None)
        zq = getattr(layer, "_w4a8_qzeros", None)

        if x_2d.shape[0] <= W4A8_GEMV_MAX_M and b is not None:
            output = torch.empty(
                x_2d.shape[0],
                cfg.partition_weight_shape[1],
                device=x.device,
                dtype=torch.float16,
            )
            _w4a8_apply_op(
                x_2d,
                b,
                bs1,
                ws,
                w_q,
                zq,
                w_s,
                bias,
                cfg.weight_type.size_bits,
                output,
            )
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            return output.reshape(out_shape)

        # M > 8: the proven stock path (PP 1904->545 tok/s on the 4B W4A8)
        x16 = x_2d.to(torch.float16) if x_2d.dtype != torch.float16 else x_2d
        output = ops.gptq_gemm(
            x16, w_q, zq, w_s, True, on_gfx906(), cfg.weight_type.size_bits
        )
        if output.dtype != x.dtype:
            output = output.to(x.dtype)
        if bias is not None:
            output.add_(bias)
        return output.reshape(out_shape)


def replace_param(t: torch.Tensor, device) -> torch.nn.Parameter:
    return torch.nn.Parameter(t.to(device=device), requires_grad=False)
