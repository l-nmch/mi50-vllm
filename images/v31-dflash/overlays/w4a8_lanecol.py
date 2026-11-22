# SPDX-License-Identifier: Apache-2.0
# W4A8 gs128 lane-per-column GEMV kernel (gfx906 dot4 family).
#
# ADDITIVE kernel: selected only for uint4b8 (GPTQ offset-binary) + symmetric +
# group_size 128 checkpoints on gfx906. Inherits ExllamaLinearKernel so the
# M > 8 fallback uses exllama's proven weight prep + traced gptq_gemm path
# BYTE-IDENTICAL to stock. The W8A8 path (uint8b128) never reaches this class
# (can_implement rejects it) and exllama.py itself is unmodified.
#
#   M <= 8  : w4a8_gemv_{1,2,4,8} from w4a8_lanecol.so (gs128 kernel,
#             bit-exact vs int64 CPU ref; 1.56x/1.70x/1.41x/1.01x vs the
#             W8A8 i8 kernel at M=1/2/4/8, measured 2026-10-23)
#   M > 8   : ExllamaLinearKernel.apply_weights (stock path; PP 1904->545
#             tok/s measured on the 4B W4A8)
#
# Tile contract (built here from the RAW qweight before exllama mutates it):
#   B   : u4 offset-binary (+8) byte-view of qweight [K/32][N][4 words]
#   Ws  : f16 [K/128][N] per-(group, column) scales

import ctypes
import os

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .exllama import ExllamaLinearKernel

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx906
else:

    def on_gfx906() -> bool:
        return False

SERVE_LIB = os.getenv("VLLM_W4A8_LIB", "/usr/local/lib/w4a8_lanecol.so")
ACTQUANT_LIB = os.getenv("VLLM_GFX906_DOT4_LIB", "/usr/local/lib/dot4_serve.so")
# 2026-10-25: gemv_8/gemv_16 GPU-coredump under speculation (M = k+1 rows) on this
# checkpoint's N shapes (observed: coredump mid gemv_8 N=4096/3584/2560/320 K=2560/1536).
# Cap the fast path at the M=4 template; anything larger takes the exllama gptq_gemm
# fallback, which is correct (slower). Restore to 16 once the M>4 template is fixed.
W4A8_GEMV_MAX_M = 4
# smallest instantiated template >= m (1,2,4,8,16)
_GEMV_TPL = (1, 2, 4, 8, 16)


def _gemv_tpl(m: int) -> int:
    for t in _GEMV_TPL:
        if m <= t:
            return t
    return 0

_w4a8_lib = None
_actq_lib = None


def _load_libs():
    global _w4a8_lib, _actq_lib
    if _w4a8_lib is None:
        lib = ctypes.CDLL(SERVE_LIB)
        for mm in (1, 2, 4, 8, 16):
            f = getattr(lib, f"w4a8_gemv_{mm}")
            f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [
                ctypes.c_void_p
            ]
        f = getattr(lib, "w4a8_perm_rowsum")
        f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        f = getattr(lib, "w4a8_act_quant_rsg")
        f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        f = getattr(lib, "w4a8_gemv_1_fq")
        f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        _w4a8_lib = lib
    if _actq_lib is None:
        lib = ctypes.CDLL(ACTQUANT_LIB)
        lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [
            ctypes.c_void_p
        ]
        _actq_lib = lib
    return _w4a8_lib, _actq_lib


_skip_rsg = {}


def _skip_prep_zeros(device, m, ng):
    key = (str(device), m, ng)
    t = _skip_rsg.get(key)
    if t is None:
        t = torch.zeros(m, ng, dtype=torch.int32, device=device)
        _skip_rsg[key] = t
    return t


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
    bs1: torch.Tensor,
    ws: torch.Tensor,
    gq: torch.Tensor,
    gzp: torch.Tensor,
    gs: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    if x.device.type != "cuda":
        raise RuntimeError("vllm_w4a8::apply requires CUDA/HIP tensors")
    m, k = x.shape
    if os.getenv("VLLM_W4A8_STUB") == "1":
        # ABLATION ONLY: removes the entire quant-linear (act_quant+prep+gemv)
        # to measure its share of the token. Output is garbage.
        out.zero_()
        if bias is not None:
            out.add_(bias.to(torch.float16))
        return
    # The M>8 fallback runs INSIDE this opaque op. A Python `if` on x.shape in
    # apply_weights is evaluated ONCE at trace time (the first trace sees the
    # 1632 prefill shape) and specialises EVERY cudagraph to the fallback --
    # the decode GEMV then never runs in production (proven by the tracer:
    # 0 gemv calls in cudagraph mode, 4000 in eager). Keep all branching here,
    # where m is a concrete int at capture and replay time.
    if b is None or m > W4A8_GEMV_MAX_M or os.getenv("VLLM_W4A8_FORCE_FALLBACK") == "1":
        y = ops.gptq_gemm(
            x.to(torch.float16) if x.dtype == torch.float32 else x,
            gq, gzp, gs, True, True, 4,
        )
        out.copy_(y.to(out.dtype))
        if bias is not None:
            out.add_(bias.to(out.dtype))
        return
    lib, actq = _load_libs()
    ng = k >> 7
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rows = _gemv_tpl(m)   # padded template rows: kernel touches up to `rows`
    if rows == 1 and os.getenv("VLLM_W4A8_FUSED1", "1") != "0":
        # ONE launch: quantize the activation into LDS inside the GEMV (M=1).
        # Removes the per-linear quant kernel and the AQ round-trip (~1.0 ms/token at C1).
        lib.w4a8_gemv_1_fq(x.data_ptr(), b.data_ptr(), bs1.data_ptr(), ws.data_ptr(),
                           out.data_ptr(), out.shape[-1], k, stream)
        if bias is not None:
            out.add_(bias.to(torch.float16))
        return
    if os.getenv("VLLM_W4A8_SINGLE_LAYOUT", "1") != "0":
        # ONE launch on the per-token path: quantize + per-128-group rowsums.
        # The weight tile is pre-baked in kernel order, so there is no perm and
        # no separate rowsum kernel (measured -6.6% C1 before this change).
        aqp = torch.empty(rows, k, dtype=torch.int8, device=x.device)
        asc = torch.empty(rows, dtype=torch.float16, device=x.device)
        rsg = torch.zeros(rows, ng, dtype=torch.int32, device=x.device)
        lib.w4a8_act_quant_rsg(x.data_ptr(), aqp.data_ptr(), asc.data_ptr(),
                               rsg.data_ptr(), m, k, stream)
    else:
        aq, asc = _act_quant(x)
        aqp = torch.empty_like(aq)
        rsg = torch.empty(m, ng, dtype=torch.int32, device=x.device)
        lib.w4a8_perm_rowsum(aq.data_ptr(), aqp.data_ptr(), rsg.data_ptr(), m, k, stream)
    n = out.shape[-1]
    fn = getattr(lib, f"w4a8_gemv_{rows}")
    fn(
        aqp.data_ptr(),
        b.data_ptr(),
        asc.data_ptr(),
        bs1.data_ptr(),
        ws.data_ptr(),
        rsg.data_ptr(),
        out.data_ptr(),
        n,
        k,
        stream,
    )
    _ = actq
    if bias is not None:
        out.add_(bias.to(torch.float16))


_w4a8_apply_op = torch.library.custom_op(
    "vllm_w4a8::apply", _apply_body, mutates_args=("out",)
)


@_w4a8_apply_op.register_fake
def _w4a8_apply_fake(x, b, bs1, ws, gq, gzp, gs, bias, out):
    return None


class W4A8LanecolKernel(ExllamaLinearKernel):
    """Claims uint4b8 + sym + gs128 on gfx906. M<=8 -> w4a8 gs128 GEMV lib;
    M>8 -> the inherited exllama traced path (unchanged stock behaviour)."""

    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8]

    @classmethod
    def can_implement(cls, c) -> tuple[bool, str | None]:
        if not on_gfx906():
            return False, "W4A8 lanecol is only enabled on gfx906"
        if c.weight_type != scalar_types.uint4b8:
            return (
                False,
                "W4A8 lanecol requires uint4b8 (GPTQ offset-binary) weights",
            )
        if c.zero_points:
            return False, "W4A8 lanecol requires symmetric quant (no zero points)"
        if c.group_size != 128:
            return False, "W4A8 lanecol requires group_size 128"
        k_in = c.partition_weight_shape[0]
        if k_in % 512 != 0:
            # K % 512 is the real constraint: each wave must own whole 128-element
            # groups, so nchunk = K/128 must be divisible by 4. K % 256 alone can
            # leave no legal wave count and silently mis-compute.
            return False, "K must be a multiple of 512 for the W4A8 GEMV"
        if c.partition_weight_shape[1] % 64 != 0:
            return False, "N must be a multiple of 64 for the W4A8 GEMV"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        cfg = self.config
        device = getattr(layer, self.w_q_name).device

        # ---- 1. build OUR tile + scales from the RAW (pre-exllama-transform)
        #         params. Must happen BEFORE super(): its transforms mutate
        #         w_q in place (gptq_shuffle) for the exllama fallback layout.
        w_q = getattr(layer, self.w_q_name).data
        w_s = getattr(layer, self.w_s_name).data
        ng = cfg.full_weight_shape[0] // cfg.group_size
        if w_s.dim() == 2 and w_s.shape[0] != ng and w_s.shape[1] == ng:
            w_s = w_s.t()
        ws = w_s.reshape(ng, -1).to(torch.float16).contiguous()
        # int4 packs 8 nibbles per int32 -> K/8 words per row. The kernel wants
        # [K/32 chunks][N][16 B] (4 words per column contiguous): regroup the
        # word-major bytes into chunk-major before use.
        # SINGLE-LAYOUT: relabel nibbles so the kernel can consume a NATURAL
        # activation (no perm kernel per token). The kernel pairs A byte p with
        # nibble q(p) = [0,2,4,6,1,3,5,7]; storing element [0,4,1,5,2,6,3,7][p]
        # at position p makes that pairing exact (verified vs the fp16 weights
        # and vs the proven permuted path). Zero-point stays a rowsum
        # correction: sdot4 reads the expanded nibbles as UNSIGNED 0..15, so
        # the signed-nibble bake (xor 0x88) is invalid and was rejected.
        # view(uint8) flattens the last dim: reshape back to [K/8][N][4B]
        w8 = w_q.contiguous().view(torch.uint8).reshape(
            w_q.shape[0], w_q.shape[1], 4)
        if os.getenv("VLLM_W4A8_SINGLE_LAYOUT", "1") != "0":
            t16 = w8.to(torch.int16)
            b0, b1, b2, b3 = (t16[..., j] & 0xFF for j in range(4))
            n0 = (b0 & 0x0F) | ((b2 & 0x0F) << 4)
            n1 = ((b0 >> 4) & 0x0F) | (b2 & 0xF0)
            n2 = (b1 & 0x0F) | ((b3 & 0x0F) << 4)
            n3 = ((b1 >> 4) & 0x0F) | (b3 & 0xF0)
            w8 = torch.stack(
                [(n0 & 0xFF).to(torch.uint8), (n1 & 0xFF).to(torch.uint8),
                 (n2 & 0xFF).to(torch.uint8), (n3 & 0xFF).to(torch.uint8)], dim=-1
            ).contiguous()
        tile = (
            w8.reshape(w_q.shape[0] // 4, 4, w_q.shape[1], 4)
            .permute(0, 2, 1, 3)
            .contiguous()
        )                                             # [K/32][N][4][4B]

        # ---- 2. exllama prep for the inherited M>8 fallback (its own layout)
        super().process_weights_after_loading(layer)

        # ---- 3. our params (first boot: plain setattr)
        setattr(
            layer, "_w4a8_b", torch.nn.Parameter(
                tile.to(device=device), requires_grad=False
            )
        )
        setattr(
            layer, "_w4a8_ws", torch.nn.Parameter(
                ws.to(device=device), requires_grad=False
            )
        )
        setattr(
            layer, "_w4a8_bs1", torch.nn.Parameter(
                torch.ones(cfg.partition_weight_shape[1], dtype=torch.float16,
                           device=device), requires_grad=False
            )
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (cfg.partition_weight_shape[1],)
        b = getattr(layer, "_w4a8_b", None)
        ws = getattr(layer, "_w4a8_ws", None)
        bs1 = getattr(layer, "_w4a8_bs1", None)
        gq, gs_, gzp = self._get_weight_params(layer)   # exllama layouts (M>8)

        output = torch.empty(
            x_2d.shape[0],
            cfg.partition_weight_shape[1],
            device=x.device,
            dtype=torch.float16,
        )
        _w4a8_apply_op(x_2d, b, bs1, ws, gq, gzp, gs_, bias, output)
        if output.dtype != x.dtype:
            output = output.to(x.dtype)
        return output.reshape(out_shape)
