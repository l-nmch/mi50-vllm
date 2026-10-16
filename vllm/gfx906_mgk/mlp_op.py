"""Torch-side driver for the megakernel MLP decode op (rail stage 2b).

Consumes the post_attention_layernorm'd hidden states (fp16, [8, HID]) and runs
mlp_layer3 via libmgk_serve.so (raw pointers, current stream). All buffers are
pre-allocated per MLP instance (cudagraph-safe: no allocs, no syncs in run()).

Returned tensor = the per-rank DOWN PARTIAL [8, HID] fp32; the caller (the fork's
MLP patch) applies the TP all-reduce (same math the stock RowParallelLinear does).

Gating (v1): VLLM_GFX906_MGK_MLP=1 AND x.shape[0] == 8 (the spec-verify pass width
the kernel was built for). Anything else -> None -> stock path.
"""
import logging
import os

import torch

from vllm.gfx906_mgk import mgk

logger = logging.getLogger(__name__)

TB = 8
HID = 5120
MG = 4352
MGU = 8704

_OPS = {}


def _model_dir() -> str:
    return os.environ.get(
        "VLLM_GFX906_MGK_MODEL",
        "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR",
    )


class MGKMlpOp:
    """One per MLP layer instance (built lazily, only when the gate is on)."""

    def __init__(self, layer_idx: int):
        from vllm.gfx906_mgk.weights import build_mlp_shards

        self.layer_idx = layer_idx
        self.lib = mgk.mgk_lib()
        if self.lib is None:
            raise RuntimeError("mgk rail not loadable")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        dev = torch.device("cuda", torch.cuda.current_device())

        import numpy as np

        cache = os.path.join(_model_dir(), ".mgk_cache", f"rank{rank}", f"L{layer_idx}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            sh = {k: z[k] for k in z.files}
        else:
            sh = build_mlp_shards(_model_dir(), layer_idx, rank)

        def t8(a):
            return torch.from_numpy(a).to(dev).contiguous()

        self.wgu = t8(sh["gu"])       # int8 [8704, 5120]
        self.wgu_z = t8(sh["gu_z"])   # int8 [40, 8704]
        self.wgu_s = t8(sh["gu_sc"])  # f32  [40, 8704]
        self.wdn = t8(sh["dn"])       # int8 [5120, 4352]
        self.wdn_z = t8(sh["dn_z"])
        self.wdn_s = t8(sh["dn_sc"])

        f32 = torch.float32
        i8 = torch.int8
        i32 = torch.int32
        self.tmp8 = torch.empty(TB, HID, dtype=f32, device=dev)
        self.xq = torch.empty(TB, HID, dtype=i8, device=dev)
        self.gu8 = torch.empty(TB, MGU, dtype=f32, device=dev)
        self.y8 = torch.empty(TB, HID, dtype=f32, device=dev)
        self.pq8 = torch.empty(TB, MG, dtype=i8, device=dev)
        self.xs16 = torch.empty(TB * (HID // 16), dtype=i32, device=dev)
        self.xsp16 = torch.empty(TB * ((MG + 15) // 16), dtype=i32, device=dev)
        logger.info("MGK MLP op ready for layer %d (rank %d)", layer_idx, rank)

    def enabled(self, x: torch.Tensor) -> bool:
        return (
            mgk.mgk_enabled()
            and x.dtype == torch.float16
            and x.dim() == 2
            and x.shape[0] == TB
            and x.shape[1] == HID
        )

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """x: normed hidden states fp16 [8, HID] -> down partial fp32 [8, HID]."""
        if not getattr(self, "_first_run_logged", False):
            logger.info("MGK MLP op FIRST RUN layer %d", self.layer_idx)
            self._first_run_logged = True
        stream = torch.cuda.current_stream().cuda_stream
        self.tmp8.copy_(x, non_blocking=True)  # fp16 -> fp32 cast into tmp8
        e = self.lib.mgk_mlp_launch(
            self.tmp8.data_ptr(), None, self.tmp8.data_ptr(),
            self.xq.data_ptr(),
            self.wgu.data_ptr(), self.wgu_z.data_ptr(), self.wgu_s.data_ptr(),
            self.wdn.data_ptr(), self.wdn_z.data_ptr(), self.wdn_s.data_ptr(),
            self.gu8.data_ptr(), self.y8.data_ptr(), self.pq8.data_ptr(),
            self.xs16.data_ptr(), self.xsp16.data_ptr(),
            stream,
        )
        if e != 0:
            raise RuntimeError(f"mgk_mlp_launch failed: {e}")
        return self.y8


def get_op(mlp_module) -> "MGKMlpOp | None":
    """Per-instance op cache; returns None when the gate is off (stock path)."""
    if not mgk.mgk_enabled():
        return None
    key = id(mlp_module)
    op = _OPS.get(key)
    if op is None:
        prefix = getattr(mlp_module.gate_up_proj, "prefix", "")
        try:
            layer_idx = int(prefix.split("layers.")[1].split(".")[0])
        except (IndexError, ValueError):
            logger.warning("MGK gate on but no layer index in prefix %r; stock path", prefix)
            return None
        op = MGKMlpOp(layer_idx)
        _OPS[key] = op
    return op

# ---------------------------------------------------------------------------
# Registered custom op (the fork's dispatch law: never a python-if inside a
# compiled region — it constant-folds at trace time; dot4's comment, banked).
# The op is opaque to inductor; its BODY runs at execution/capture time with
# the true shapes, so the (8, HID) branch is evaluated per capture/step.
# ---------------------------------------------------------------------------
import itertools  # noqa: E402

from torch.library import custom_op  # noqa: E402

_REG: dict = {}
_IDS = itertools.count(1)


def get_id(mlp_module) -> int:
    """Register (module, op-or-None) and return the op_id baked into graphs."""
    key = id(mlp_module)
    for oid, (m, _op) in _REG.items():
        if m is mlp_module:
            return oid
    oid = next(_IDS)
    op = None
    if mgk.mgk_enabled():
        prefix = getattr(mlp_module.gate_up_proj, "prefix", "")
        try:
            layer_idx = int(prefix.split("layers.")[1].split(".")[0])
            op = MGKMlpOp(layer_idx)
        except (IndexError, ValueError):
            logger.warning("MGK: no layer index in prefix %r; stock path", prefix)
        except Exception as e:  # never let init break serving
            logger.warning("MGK MLP op init failed for %s: %s", prefix, e)
    _REG[oid] = (mlp_module, op)
    return oid


@custom_op("gfx906_mgk::mlp_forward", mutates_args=())
def mlp_forward(x: torch.Tensor, op_id: int) -> torch.Tensor:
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


@mlp_forward.register_fake
def _(x: torch.Tensor, op_id: int) -> torch.Tensor:
    return torch.empty_like(x)

