# SPDX-License-Identifier: Apache-2.0
# W4A8 gs128 lane-per-column GEMV kernel (gfx906 dot4 family).
#
# ADDITIVE kernel: selected only for uint4b8 (GPTQ offset-binary) + symmetric +
# group_size 128 checkpoints on gfx906. Inherits ExllamaLinearKernel so the
# M > 8 fallback uses exllama's proven weight prep + traced gptq_gemm path
# BYTE-IDENTICAL to stock. The W8A8 path (uint8b128) never reaches this class
# (can_implement rejects it) and exllama.py itself is unmodified.
#
#   M <= 16 : w4a8_gemv_{1,2,4,8,16} from w4a8_lanecol.so (gs128 kernel,
#             bit-exact vs int64 CPU ref; 1.56x/1.70x/1.41x/1.01x vs the
#             W8A8 i8 kernel at M=1/2/4/8, measured 2026-10-23)
#   M > 16  : dot4_w4a8_pg from w4a8_pg.so -- the per-group staging-unpack GEMM
#             that consumes THE SAME TILE (gated 2026-11-20: integer dot exact,
#             1 ULP vs both the fp64 reference and the shipped GEMV)
#
# SINGLE LAYOUT: the tile IS qweight and there is NO exllama prep. Previously
# super().process_weights_after_loading() ran gptq_shuffle in place and kept a
# SECOND 4-bit layout resident for the M>8 fallback, so a 4-bit checkpoint used
# int8-sized VRAM (14.91 GiB/rank vs the W8A8 parent's 14.82). Both consumers
# now read this one tile: ~8.7 GiB/rank expected.
#
# Tile contract (built here from the RAW qweight):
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
PG_LIB = os.getenv("VLLM_W4A8_PG_LIB", "/usr/local/lib/w4a8_pg.so")
# M > W4A8_GEMV_MAX_M routes to the pg GEMM; 44 = <4,4> (M<=64), 88 = <8,8>
PG_TILE_MAX_M = 64
# GEMV up to 8 rows only. The shipped GEMV's M=16 instantiation selects W=10 waves,
# and 10 does not divide K/128 for K=6144 (the GDN layers, 48 groups) -> the tile read
# runs off the end: "Memory access fault ... kernel: dot4_gemv_lc_w4a8f_gs_k<16, 10>".
# can_implement() only checks K % 512 == 0, so the guard never caught it. Unreachable
# without speculative decoding (M=16 first appears under spec). M=9..16 now route to
# dot4_w4a8_pg, which is gated on all 7 real shapes (incl. K=6144) at M=17..128.
W4A8_GEMV_MAX_M = int(os.getenv("VLLM_W4A8_GEMV_MAX_M", "8"))
# M <= this runs ceil(M/8) passes of gemv<8> instead of pg_44 (measured 3.1-3.4x at
# M=16, 1.6-1.8x at M=32). Beyond it, pg_44 is the right tool.
W4A8_GEMV_MULTIPASS_MAX = int(os.getenv("VLLM_W4A8_MULTIPASS_MAX_M", "32"))
# smallest instantiated template >= m (1,2,4,8,16)
_GEMV_TPL = (1, 2, 4, 8, 16)


def _gemv_tpl(m: int) -> int:
    for t in _GEMV_TPL:
        if m <= t:
            return t
    return 0

_w4a8_lib = None
_actq_lib = None
_pg_lib = None


def _load_libs():
    global _w4a8_lib, _actq_lib, _pg_lib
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
    if _pg_lib is None:
        lib = ctypes.CDLL(PG_LIB)
        for suf in ("44", "84", "48", "88"):
            f = getattr(lib, f"w4a8_gemm_pg_{suf}")
            f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.w4a8_pg_template_id.argtypes = [ctypes.c_int]
        lib.w4a8_pg_template_id.restype = ctypes.c_int
        _pg_lib = lib
    return _w4a8_lib, _actq_lib, _pg_lib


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
    _, actq, _ = _load_libs()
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
    if b is None:
        raise RuntimeError("vllm_w4a8::apply: no tile — weights not processed")
    lib, actq, pgl = _load_libs()
    ng = k >> 7
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if os.getenv("VLLM_W4A8_TRACE_SHAPES") == "1":
        _seen = globals().setdefault("_w4a8_shapes", set())
        _key = (m, out.shape[-1], k)
        if _key not in _seen:
            _seen.add(_key)
            print(f"[w4a8shape] m={m} n={out.shape[-1]} k={k} "
                  f"path={'gemv' if m <= W4A8_GEMV_MAX_M else 'pg'}", flush=True)
    # ---- DECODE BAND (M <= W4A8_GEMV_MULTIPASS_MAX): multi-pass lane-col.
    # pg_44 runs a full BM=64 tile regardless of M, so at M=9..32 it wastes most of its
    # work. Running ceil(m/8) passes of the EXISTING gemv<8> with row offsets keeps the
    # SGPR/LDS footprint identical to the proven M=8 path — no new kernel, no rebuild.
    # MEASURED 2026-11-22 (idle box, anchors 11.06 TFLOPS / 773 GB/s, six production shapes):
    #   M=16: 3.07-3.44x faster than pg_44   (gate_up 700us -> 200us, 2.1 -> 7.1 TMAC/s)
    #   M=32: 1.59-1.84x faster
    # Set VLLM_W4A8_MULTIPASS=0 to fall back to the old pg_44 routing.
    if m <= W4A8_GEMV_MULTIPASS_MAX and os.getenv("VLLM_W4A8_MULTIPASS", "1") != "0":
        npass = (m + 7) // 8
        pad = npass * 8                      # gemv<8> always writes 8 rows
        n = out.shape[-1]
        # Buffers must cover the padded row count: the last pass reads/writes up to `pad`
        # rows. act_quant writes exactly m; the tail is stale but in-bounds and discarded.
        aqp = torch.empty(pad, k, dtype=torch.int8, device=x.device)
        asc = torch.empty(pad, dtype=torch.float16, device=x.device)
        rsg = torch.zeros(pad, ng, dtype=torch.int32, device=x.device)
        lib.w4a8_act_quant_rsg(x.data_ptr(), aqp.data_ptr(), asc.data_ptr(),
                               rsg.data_ptr(), m, k, stream)
        if pad > m:
            asc[m:].zero_()                  # keep the discarded rows numerically inert
        tgt = out if pad == m else torch.empty(pad, n, dtype=torch.float16, device=x.device)
        g8 = lib.w4a8_gemv_8
        for p in range(npass):
            g8(aqp.data_ptr() + p * 8 * k,
               b.data_ptr(),
               asc.data_ptr() + p * 8 * 2,
               bs1.data_ptr(),
               ws.data_ptr(),
               rsg.data_ptr() + p * 8 * ng * 4,
               tgt.data_ptr() + p * 8 * n * 2,
               n, k, stream)
        if tgt is not out:
            out.copy_(tgt[:m])
        if bias is not None:
            out.add_(bias.to(torch.float16))
        return
    if m > W4A8_GEMV_MAX_M or os.getenv("VLLM_W4A8_FORCE_FALLBACK") == "1":
        # ---- M > 16: the per-group staging-unpack GEMM on the SAME tile.
        # There is no exllama fallback any more (single layout), so this path is
        # the only consumer above 16 rows. Exact m, no template padding:
        # act_quant writes exactly m rows and the GEMM masks the edges.
        aqp = torch.empty(m, k, dtype=torch.int8, device=x.device)
        asc = torch.empty(m, dtype=torch.float16, device=x.device)
        rsg = torch.zeros(m, ng, dtype=torch.int32, device=x.device)
        lib.w4a8_act_quant_rsg(x.data_ptr(), aqp.data_ptr(), asc.data_ptr(),
                               rsg.data_ptr(), m, k, stream)
        n = out.shape[-1]
        # <8,8> spills in the hot loop: measured 139 ms vs 19 ms for <4,4> at
        # M=2048 K=5120 N=8704 (7.3x). The 64 int + 64 float accumulators plus the
        # staging temporaries overflow VGPRs, and the spill lands INSIDE the kk loop.
        # <4,4> (16 accumulators) is the fastest of the four instantiations measured.
        suf = "44"
        _tr = os.getenv("VLLM_W4A8_TRACE_SHAPES") == "1"
        if _tr:
            print(f"[w4a8pg] -> launch {suf} m={m} n={n} k={k}", flush=True)
        getattr(pgl, f"w4a8_gemm_pg_{suf}")(
            aqp.data_ptr(), b.data_ptr(), asc.data_ptr(), bs1.data_ptr(),
            ws.data_ptr(), rsg.data_ptr(), out.data_ptr(), m, n, k, stream)
        if _tr:
            print(f"[w4a8pg] <- done {suf} m={m} n={n}", flush=True)
        if bias is not None:
            out.add_(bias.to(torch.float16))
        return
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
        _dbg = os.getenv("VLLM_W4A8_DEBUG_MEM") == "1"
        _n = globals().setdefault("_w4a8_dbg_n", [0])
        if _dbg and _n[0] < 6:
            _free, _tot = torch.cuda.mem_get_info()
            print(f"[w4a8mem] layer={cfg.full_weight_shape} n={_n[0]} "
                  f"before raw={w_q.numel() * w_q.element_size() / 2**20:.0f}MiB "
                  f"free={_free / 2**30:.2f}/{_tot / 2**30:.2f}GiB "
                  f"alloc={torch.cuda.memory_allocated() / 2**30:.2f} "
                  f"reserved={torch.cuda.memory_reserved() / 2**30:.2f}", flush=True)
            _n[0] += 1
        # ---- chunked transform: the naive form allocates ~6 full-size fp16
        # temporaries per layer (t16, b0..b3, n0..n3, stack). On a 32 GB card that
        # is ~2 GB of peak and it OOM'd inside process_weights_after_loading even
        # with the card otherwise empty (2026-11-20). Doing it in column blocks
        # keeps the peak ~50 MB and costs only a few seconds of load time.
        Kq = w_q.shape[0]
        Nn = w_q.shape[1]
        tile = torch.empty((Kq // 4, Nn, 4, 4), dtype=torch.uint8, device=device)
        CH = 4096
        for c0 in range(0, Nn, CH):
            c1 = min(c0 + CH, Nn)
            w8b = w_q[:, c0:c1].contiguous().view(torch.uint8).reshape(Kq, c1 - c0, 4)
            if os.getenv("VLLM_W4A8_SINGLE_LAYOUT", "1") != "0":
                t16 = w8b.to(torch.int16)
                b0, b1, b2, b3 = (t16[..., j] & 0xFF for j in range(4))
                m0 = (b0 & 0x0F) | ((b2 & 0x0F) << 4)
                m1 = ((b0 >> 4) & 0x0F) | (b2 & 0xF0)
                m2 = (b1 & 0x0F) | ((b3 & 0x0F) << 4)
                m3 = ((b1 >> 4) & 0x0F) | (b3 & 0xF0)
                w8b = torch.stack(
                    [(m0 & 0xFF).to(torch.uint8), (m1 & 0xFF).to(torch.uint8),
                     (m2 & 0xFF).to(torch.uint8), (m3 & 0xFF).to(torch.uint8)], dim=-1
                ).contiguous()
                del t16, b0, b1, b2, b3, m0, m1, m2, m3
            tile[:, c0:c1] = w8b.reshape(Kq // 4, 4, c1 - c0, 4).permute(0, 2, 1, 3)
            del w8b
        del w_q, w_s

        # ---- 2. SINGLE LAYOUT: the tile IS qweight. No super().
        # exllama's prep would (a) gptq_shuffle w_q in place, invalidating the
        # tile we just built, and (b) keep a SECOND full 4-bit layout resident
        # for a fallback that no longer exists (M>16 runs the pg GEMM on THIS
        # tile). That second copy is the entire ~6 GiB/rank we are reclaiming,
        # so the raw qweight storage must be REPLACED, not just bypassed --
        # deleting super() alone frees nothing (verified reasoning, 2026-11-20).
        tile_param = torch.nn.Parameter(
            tile.to(device=device), requires_grad=False
        )
        setattr(layer, self.w_q_name, tile_param)   # qweight storage == tile
        setattr(layer, "_w4a8_b", tile_param)       # alias: ONE storage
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
        # zero points are symmetric-constant (can_implement rejects non-sym) and
        # g_idx is only read by exllama's desc_act path, which is gone. Drop them
        # so nothing keeps the raw packed nibbles alive next to the tile.
        for _name in ("qzeros", "g_idx"):
            if hasattr(layer, _name):
                delattr(layer, _name)
        if dev_has_cuda := (device.type == "cuda"):
            torch.cuda.empty_cache()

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
        # no exllama layouts any more (single layout): the op only needs the tile
        gq = gs_ = gzp = None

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
