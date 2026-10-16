"""pretime — env-gated per-module GPU timers for prefill decomposition.

Activated only when VLLM_GFX906_PRETIME=1: patches the GDN attention module,
the vision-free attention module, and the MLP module forwards with cuda-event
pairs; flushes + logs aggregated ms/call every 64 calls (prefill is eager, so
synchronize at flush is safe). Zero overhead when the env is off.
"""
import logging

import torch

logger = logging.getLogger(__name__)

_CAP = 64
_SLOTS = {}  # name -> dict(n=0, t=0.0, pending=[(e0,e1)...])


def _wrap_cls(name, mod, attr="forward"):
    orig = getattr(mod, attr)

    def wrapped(self, *a, **kw):
        if torch.cuda.is_current_stream_capturing():
            return orig(self, *a, **kw)  # never touch events during capture
        s = _SLOTS.setdefault(name, {"n": 0, "t": 0.0, "pend": []})
        stream = torch.cuda.current_stream()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        out = orig(self, *a, **kw)
        e1.record(stream)
        s["pend"].append((e0, e1))
        if len(s["pend"]) >= _CAP:
            torch.cuda.synchronize()
            ms = sum(x.elapsed_time(y) for x, y in s["pend"])
            s["n"] += len(s["pend"])
            s["t"] += ms
            logger.info("PRETIME %-24s avg=%.3f ms/call over %d calls (cum %.1f ms)",
                        name, ms / len(s["pend"]), s["n"], s["t"])
            s["pend"] = []
        return out

    setattr(mod, attr, wrapped)


def activate():
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        _wrap_cls("gdn_layer", QwenGatedDeltaNetAttention)
    except Exception as e:
        logger.warning("pretime: gdn wrap failed: %s", e)
    try:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
        _wrap_cls("mlp", Qwen2MoeMLP)
    except Exception as e:
        logger.warning("pretime: mlp wrap failed: %s", e)
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer
        _wrap_cls("layer_total", Qwen3_5DecoderLayer)
    except Exception as e:
        logger.warning("pretime: layer wrap failed: %s", e)
    logger.info("PRETIME activated")
