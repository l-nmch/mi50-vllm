"""Torch-side driver for the megakernel MLP decode op — rail stage 2, alignment v2.

v2 changes (acceptance-alignment pass):
  - activations: PER-TOKEN dynamic quant (amax/127, fork _dot4_act_quant parity)
    for both x and the silu intermediate; row-scale folds live in the kernel.
  - weights: consumed DIRECTLY from the fork's own layer._dot4_b / layer._dot4_bs
    (the exact tensors the stock dot4 path serves with; per-column requant form).
    The kernel's group layout is fed a tiled view: sc = bs broadcast per 128-group,
    z = zeros. Built at op-construction (post-load: base_loader warmup guarantees
    _dot4_b exists; see model_loader/base_loader.py).

Dispatch: registered custom op gfx906_mgk::mlp_forward (opaque to the compiler;
branch evaluated at execution/capture time). Gate: VLLM_GFX906_MGK_MLP=1.
"""
import itertools
import logging
import os

import torch

from vllm.gfx906_mgk import mgk

logger = logging.getLogger(__name__)

TB = 8
HID = 5120
MG = 4352
MGU = 8704
GRAN = 128
NGU = HID // GRAN      # 40 groups (gate/up K=5120)
NGD = MG // GRAN       # 34 groups (down K=4352)


class _Prof:
    """Ring of event pairs; flush (= sync + report) every `cap` calls."""

    def __init__(self, cap: int = 512):
        self.cap = cap
        self.e0 = [torch.cuda.Event(enable_timing=True) for _ in range(cap)]
        self.e1 = [torch.cuda.Event(enable_timing=True) for _ in range(cap)]
        self.i = 0
        import time as _t
        self._t = _t
        self.wall0 = _t.perf_counter()

    def tick(self, stream_obj):
        if torch.cuda.is_current_stream_capturing():
            return None  # never touch events during capture
        self.e0[self.i].record(stream_obj)
        return self.i

    def tock(self, i, stream_obj):
        import logging as _lg
        if i is None or torch.cuda.is_current_stream_capturing():
            return
        self.e1[i].record(stream_obj)
        self.i += 1
        if self.i >= self.cap:
            torch.cuda.synchronize()
            kern = sum(self.e0[j].elapsed_time(self.e1[j]) for j in range(self.cap))
            wall = (self._t.perf_counter() - self.wall0) * 1000.0
            _lg.getLogger("mgk").info(
                "MGK PROFILE: kern=%.3fms/call bodywall=%.3fms/call over %d",
                kern / self.cap, wall / self.cap, self.cap,
            )
            self.i = 0
            self.wall0 = self._t.perf_counter()


class MGKMlpOp:
    def __init__(self, mlp_module):
        from_v = mgk.mgk_lib()
        if from_v is None:
            raise RuntimeError("mgk rail not loadable")
        self.lib = from_v

        gu = getattr(mlp_module.gate_up_proj, "_dot4_b", None)
        gu_bs = getattr(mlp_module.gate_up_proj, "_dot4_bs", None)
        dn = getattr(mlp_module.down_proj, "_dot4_b", None)
        dn_bs = getattr(mlp_module.down_proj, "_dot4_bs", None)
        if gu is None or dn is None or gu_bs is None or dn_bs is None:
            raise RuntimeError("_dot4_b/_dot4_bs not present (dot4 mode off?)")

        dev = torch.device("cuda", torch.cuda.current_device())

        def _to_tiled(t, N, K):
            # The stock dot4 kernels read B TILED [K/16][N][16]; the fork's live _dot4_b is
            # already in that form after the exllama-v2 repack. Convert only if linear.
            if tuple(t.shape) == (K // 16, N, 16):
                return t.detach().to(dev, non_blocking=False).contiguous()
            if tuple(t.shape) == (N, K):
                return t.detach().reshape(N, K // 16, 16).permute(1, 0, 2).contiguous()
            raise RuntimeError(f"dot4 layout {tuple(t.shape)} unsupported for {N}x{K}")

        self.wgu = _to_tiled(gu, MGU, HID)          # [HID/16, 8704, 16]
        self.wdn = _to_tiled(dn, HID, MG)           # [MG/16, 5120, 16]
        self.wgu_s = gu_bs.detach().to(dev, dtype=torch.float16).contiguous()   # [8704]
        self.wdn_s = dn_bs.detach().to(dev, dtype=torch.float16).contiguous()   # [5120]

        f16, i8 = torch.float16, torch.int8
        self.aq = torch.empty(TB, HID, dtype=i8, device=dev)
        self.asc = torch.empty(TB, dtype=f16, device=dev)
        self.gu16 = torch.empty(TB, MGU, dtype=f16, device=dev)
        self.pq = torch.empty(TB, MG, dtype=i8, device=dev)
        self.psc = torch.empty(TB, dtype=f16, device=dev)
        self.y16 = torch.empty(TB, HID, dtype=f16, device=dev)
        import ctypes as _ct
        if not hasattr(self.lib, "mgk_mlp_launch_glue"):
            raise RuntimeError("libmgk_serve.so lacks mgk_mlp_launch_glue (rebuild needed)")
        self.lib.mgk_mlp_launch_glue.restype = _ct.c_int
        self.lib.mgk_mlp_launch_glue.argtypes = [_ct.c_void_p] * 12
        logger.info("MGK MLP op glue ready (stock dot4 GEMVs + fused silu/quant glue)")

    def enabled(self, x: torch.Tensor) -> bool:
        return (
            mgk.mgk_enabled()
            and x.dtype == torch.float16
            and x.dim() == 2
            and x.shape[0] == TB
            and x.shape[1] == HID
        )

    def run(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_first_run_logged", False):
            logger.info("MGK MLP op v2 FIRST RUN")
            self._first_run_logged = True
            if os.environ.get("VLLM_GFX906_MGK_PROFILE", "0") == "1":
                self._prof = _Prof()
        _cs = torch.cuda.current_stream()
        stream = _cs.cuda_stream
        _pi = self._prof.tick(_cs) if getattr(self, "_prof", None) else None
        e = self.lib.mgk_mlp_launch_glue(
            x.data_ptr(),
            self.wgu.data_ptr(), self.wgu_s.data_ptr(),
            self.wdn.data_ptr(), self.wdn_s.data_ptr(),
            self.aq.data_ptr(), self.asc.data_ptr(), self.gu16.data_ptr(),
            self.pq.data_ptr(), self.psc.data_ptr(), self.y16.data_ptr(),
            stream,
        )
        if e != 0:
            raise RuntimeError(f"mgk_mlp_launch_glue failed: {e}")
        if _pi is not None:
            self._prof.tock(_pi, _cs)
        return self.y16


_REG: dict = {}
_IDS = itertools.count(1)


def get_id(mlp_module) -> int:
    """Register (module, op-or-None) -> id (baked into graphs as a constant)."""
    for oid, (m, _op) in _REG.items():
        if m is mlp_module:
            return oid
    oid = next(_IDS)
    op = None
    if mgk.mgk_enabled():
        try:
            op = MGKMlpOp(mlp_module)
        except Exception as e:
            logger.warning("MGK MLP op init failed: %s", e)
    _REG[oid] = (mlp_module, op)
    return oid


def _mlp_forward_impl(x: torch.Tensor, op_id: int) -> torch.Tensor:
    mod, op = _REG[op_id]
    if op is not None and op.enabled(x):
        out = op.run(x)
        import vllm.distributed.parallel_state as _ps
        out = _ps.get_tp_group().all_reduce(out)
        return out.to(x.dtype)
    # stock fallback (eager); mirrors Qwen2MoeMLP.forward exactly
    gate_up, _ = mod.gate_up_proj(x)
    y = mod.act_fn(gate_up)
    y, _ = mod.down_proj(y)
    if mod.expert_gate is not None:
        import torch.nn.functional as _F
        y = _F.sigmoid(mod.expert_gate(x)[0]) * y
    return y


def _mlp_forward_fake(x: torch.Tensor, op_id: int) -> torch.Tensor:
    return torch.empty_like(x)


# Light registration: torch.library.custom_op carries heavyweight dispatch
# overhead (the vLLM docstring for direct_register_custom_op calls it
# "significant"). Register into the vLLM library with the CUDA dispatch key so
# calls ride the native path (and the captured graph) instead of the
# python-funclet machinery.
from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402

direct_register_custom_op(
    "mgk_mlp_forward", _mlp_forward_impl,
    mutates_args=[], fake_impl=_mlp_forward_fake,
)
