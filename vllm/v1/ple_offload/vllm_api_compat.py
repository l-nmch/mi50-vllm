"""vllm_api_compat.py — the ONE API difference between leapdragon's fork and our vLLM 0.31.

Audit result (2026-10-30, `ar-oneshot/audit_ple_api.py` against the reference at
`/srv/repos/vllm-rdna2-qwen`): of 24 (module, symbol) pairs used by their five PLE-offload files,
16 resolve in our image, 7 are their own modules that become available once ported, and **exactly one is a
real mismatch**:

    vllm.model_executor.model_loader.weight_utils.initialize_dummy_weights(layer, model_config)
        -> removed; our vLLM has initialize_single_dummy_weight(tensor)

Their call site (worker.py:1100) exists because the model is built under `torch.device("meta")` and dummy
weights must be materialised before the offload worker's first forward. Their comment:

    "initialize_dummy_weights fills existing storage -- it cannot materialize meta tensors. ... the dummy
     path has to ask for it, or the layer's parameters and its persistent buffers stay on meta and the first
     forward dies with 'Tensor on device meta is not on the expected device cpu'."

So the shim must (a) materialise meta storage first via `to_empty`, which their code already does at the call
site, and (b) then fill each parameter/buffer using our per-tensor function.

Nothing here is guesswork: the semantics come from their docstring plus our function's signature.
"""
from __future__ import annotations

from typing import Any

try:
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight as _init_one,
    )

    HAVE_NATIVE = True
except ImportError:  # pragma: no cover - only if the name changes again upstream
    _init_one = None
    HAVE_NATIVE = False


def initialize_dummy_weights(layer: Any, model_config: Any = None) -> None:
    """Compatibility wrapper matching the fork's per-LAYER call with our per-TENSOR function.

    Iterates the layer's parameters and buffers (including non-persistent ones, which is what the fork's
    comment warns about: `layer_multipliers`, `ngram_heads_*`) and fills each in place.

    Meta tensors must already have been materialised by the caller (`layer.to_empty(device=...)`), because
    `initialize_single_dummy_weight` fills existing storage rather than allocating it.
    """
    if not HAVE_NATIVE:
        raise RuntimeError(
            "initialize_single_dummy_weight is missing from this vLLM build; re-run "
            "ar-oneshot/audit_ple_api.py and update this shim"
        )

    seen = set()
    for tensor in list(layer.parameters(recurse=True)) + list(layer.buffers(recurse=True)):
        if tensor is None or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        if tensor.device.type == "meta":
            raise RuntimeError(
                "refusing to fill a meta tensor: call layer.to_empty(device=...) first "
                "(this is the failure mode described in the fork's worker.py:1092)"
            )
        _init_one(tensor)
