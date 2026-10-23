"""gfx906 fork policy: auto-select the quant path, residency and cudagraph setup.

This fork serves W8A8 GPTQ GS128 checkpoints on MI50 (gfx906) only. The policy
module turns the historical pile of VLLM_GFX906_* env vars into one resolved
decision made once per process, plus the boot banners that explain it.

Resolution order (highest wins):
  1. explicit env override   VLLM_GFX906_QUANT_PATH / _WEIGHT_RESIDENCY
  2. checkpoint inspection   method/bits/group_size from the quantization config
  3. conservative default    stock GEMM (always correct, just slower)

Legacy switches VLLM_GFX906_DOT4 and VLLM_GFX906_SINGLE_LAYOUT are honoured and
written back, so the module-level constants in
vllm/model_executor/kernels/linear/mixed_precision/exllama.py see the same
decision without an import-order dependency on this module.
"""

import os
import sys
from dataclasses import dataclass

W8A8_METHODS = ("gptq", "auto_gptq")
BOX_W = 76
INNER = BOX_W - 2

ART_WARNING = (
    "██╗    ██╗ █████╗ ██████╗ ███╗   ██╗██╗ ███╗   ██╗ ██████╗ ",
    "██║    ██║██╔══██╗██╔══██╗████╗  ██║██║ ████╗  ██║██╔════╝ ",
    "██║ █╗ ██║███████║██████╔╝██╔██╗ ██║██║ ██╔██╗ ██║██║  ███╗",
    "██║███╗██║██╔══██║██╔══██╗██║╚██╗██║██║ ██║╚██╗██║██║   ██║",
    "╚███╔███╔╝██║  ██║██║  ██║██║ ╚████║██║ ██║ ╚████║╚██████╔╝",
    " ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝ ╚═╝  ╚═══╝ ╚═════╝ ",
)

ART_DOT4 = (
    "██████╗  ██████╗ ████████╗██╗  ██╗    ██████╗ ███╗   ██╗",
    "██╔══██╗██╔═══██╗╚══██╔══╝██║  ██║   ██╔═══██╗████╗  ██║",
    "██║  ██║██║   ██║   ██║   ███████║   ██║   ██║██╔██╗ ██║",
    "██║  ██║██║   ██║   ██║   ╚════██║   ██║   ██║██║╚██╗██║",
    "██████╔╝╚██████╔╝   ██║        ██║   ╚██████╔╝██║ ╚████║",
    "╚═════╝  ╚═════╝    ╚═╝        ╚═╝    ╚═════╝ ╚═╝  ╚═══╝",
)


@dataclass(frozen=True)
class Gfx906Policy:
    quant_path: str = "stock"      # w8a8_col | w8a8_pg | stock
    residency: str = "single"      # single | dual
    cudagraph: bool = True
    capture_sizes: tuple = ()
    optimal: bool = False
    reason: str = "unresolved"
    tp: int = 1
    seqs: int = 16
    nspec: int = 0


POLICY = None


def _rank0() -> bool:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    return os.environ.get("RANK", "0") in ("0", "")


def _box(lines, stream=None):
    stream = stream or sys.stderr
    out = ["╔" + "═" * INNER + "╗", "║" + " " * INNER + "║"]
    for ln in lines:
        if ln == "":
            out.append("║" + " " * INNER + "║")
        else:
            out.append("║" + ln[:INNER].ljust(INNER) + "║")
    out.append("║" + " " * INNER + "║")
    out.append("╚" + "═" * INNER + "╝")
    print("\n".join(out), file=stream, flush=True)


def _center(text):
    return text.center(INNER)


def capture_ladder(top):
    """Dense 8-step ladder up to ``top`` — matches vLLM's own derivation."""
    top = max(1, int(top))
    sizes = {1, 2, 4}
    n = 8
    while n <= top:
        sizes.add(n)
        n += 8
    sizes.add(top)
    return tuple(sorted(s for s in sizes if s <= top))


def _quant_facts(quant_config):
    """Accept a resolved QuantConfig, an HF quantization_config dict, or a name."""
    if quant_config is None:
        return "none", None, None
    if isinstance(quant_config, dict):
        method = quant_config.get("quant_method") or quant_config.get("quantization_method") or "none"
        return method, quant_config.get("bits"), quant_config.get("group_size")
    if isinstance(quant_config, str):
        return quant_config, None, None
    try:
        method = quant_config.get_name()
    except Exception:
        method = type(quant_config).__name__.lower()
    return method, getattr(quant_config, "bits", None), getattr(quant_config, "group_size", None)


def resolve(vllm_config=None, quant_config=None):
    """Resolve the policy once; returns the Gfx906Policy and stores it globally."""
    global POLICY
    method, bits, group = _quant_facts(quant_config)

    env_path = os.environ.get("VLLM_GFX906_QUANT_PATH", "auto").strip().lower()
    if env_path not in ("", "auto"):
        path = env_path
        optimal = path.startswith("w8a8")
        reason = f"explicit VLLM_GFX906_QUANT_PATH={path}"
    elif method in W8A8_METHODS and bits == 4 and group == 128:
        path, optimal = "w4a8_col", True
        reason = f"{method} b{bits} g{group} (w4a8 lanecol)"
    elif method in W8A8_METHODS and bits == 8 and group == 128:
        path, optimal = "w8a8_col", True
        reason = f"{method} b{bits} g{group}"
    else:
        path, optimal = "stock", False
        reason = f"{method} b{bits} g{group}"

    residency = os.environ.get("VLLM_GFX906_WEIGHT_RESIDENCY", "single").strip().lower()
    if residency not in ("single", "dual"):
        residency = "single"
    if not (path.startswith("w8a8") or path.startswith("w4a8")):
        residency = "single"

    # legacy switch compatibility: an explicit =0 must still be able to disable
    if path.startswith("w8a8") and os.environ.get("VLLM_GFX906_DOT4", "").strip().lower() == "0":
        path, optimal, reason = "stock", False, "VLLM_GFX906_DOT4=0"
    if os.environ.get("VLLM_GFX906_SINGLE_LAYOUT", "").strip() == "0":
        residency = "dual"

    tp = int(getattr(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1) or 1)
    _sched = getattr(vllm_config, "scheduler_config", None)
    seqs = int(
        getattr(_sched, "max_num_seqs", 0)
        or getattr(vllm_config, "max_num_seqs", 0)
        or 16
    )
    spec = getattr(vllm_config, "speculative_config", None)
    nspec = int(getattr(spec, "num_speculative_tokens", 0) or 0)

    cg_env = os.environ.get("VLLM_GFX906_CUDAGRAPH", "1").strip() == "1"
    # No torch.cuda here: this runs in the API-server process before the
    # worker fork. Initialising the CUDA context in the parent poisons the
    # children (they stall right after torch.compile). This fork is gfx906
    # only, so the arch gate is the fork itself.
    cg = bool(cg_env and tp in (1, 2, 4))
    sizes = capture_ladder(seqs * (1 + nspec)) if cg else ()

    # No env rewriting here. vllm/envs.py sets the fork defaults at import time,
    # which is the only point early enough for exllama.py's module constants and
    # the model loader to agree. Rewriting here caused kernel/loader divergence.
    if not (path.startswith("w8a8") or path.startswith("w4a8")) and \
            os.environ.get("VLLM_GFX906_QUANT_PATH", "").strip().lower() != "stock":
        raise RuntimeError(
            "gfx906 fork serves W8A8 GPTQ GS128 only; refusing to run dot4 on "
            f"{reason}. Set VLLM_GFX906_QUANT_PATH=stock to force the stock GEMM path."
        )

    POLICY = Gfx906Policy(
        quant_path=path,
        residency=residency,
        cudagraph=cg,
        capture_sizes=sizes,
        optimal=optimal,
        reason=reason,
        tp=tp,
        seqs=seqs,
        nspec=nspec,
    )
    return POLICY


def emit_boot_banner(policy=None, kv_block=None, kv_tokens=None):
    """Print the WARNING / DOT4 ON banner plus the mooncake alignment check."""
    policy = policy or POLICY
    if policy is None or not _rank0():
        return

    if not policy.optimal:
        _box(
            [""]
            + [_center(a) for a in ART_WARNING]
            + [
                "",
                _center("THIS FORK IS TUNED FOR W8A8/W4A8 GPTQ GS128 ONLY"),
                "",
                f"   target : {policy.reason}",
                "   required : quant=GPTQ   bits=4|8   group=128   sym",
                "",
                "   Continuing on stock GEMM — expect reduced performance.",
            ]
        )
        return

    if policy.quant_path == "w4a8_col":
        _box(
            [""]
            + [_center(a) for a in ART_DOT4]
            + [
                "",
                "   W4A8 GPTQ GS128 TARGET (LANECOL GEMV)",
                f"   spec NS{policy.nspec} - residency {policy.residency} - cudagraph "
                + ("FULL+PIECEWISE" if policy.cudagraph else "off"),
                "",
                f"   tp={policy.tp} - seqs={policy.seqs} - batch={_batch()} - "
                f"kv_block={kv_block if kv_block else chr(39)+chr(39)} - "
                f"kv={kv_tokens if kv_tokens else chr(39)+chr(39)}",
            ]
        )
        _mooncake_check(policy, kv_block)
        return

    _box(
        [""]
        + [_center(a) for a in ART_DOT4]
        + [
            "",
            "   W8A8 GPTQ GS128 TARGET",
            f"   spec NS{policy.nspec} · residency {policy.residency} · cudagraph "
            + ("FULL+PIECEWISE" if policy.cudagraph else "off"),
            "",
            f"   tp={policy.tp} · seqs={policy.seqs} · batch={_batch()} · "
            f"kv_block={kv_block if kv_block else 'derived'} · "
            f"kv={kv_tokens if kv_tokens else 'derived'}",
        ]
    )
    _mooncake_check(policy, kv_block)


def _batch():
    return os.environ.get("VLLM_GFX906_BATCH_FOR_BANNER", "?")


def _mooncake_check(policy, kv_block):
    """Only fires when a KV transfer connector is configured."""
    if not os.environ.get("VLLM_GFX906_MOONCAKE_ALIGNMENT", "1") == "1":
        return
    if not kv_block:
        return
    batch = int(os.environ.get("VLLM_GFX906_BATCH_FOR_BANNER", "0") or 0)
    if batch <= 0:
        return
    floor = policy.seqs * (1 + policy.nspec)
    rem = batch % kv_block
    if rem == 0:
        print(
            f"[gfx906] mooncake batch aligned · batch={batch} · kv_block={kv_block} "
            f"· {batch / kv_block:.2f} blocks/step",
            flush=True,
        )
        return
    down = batch - rem
    up = batch + (kv_block - rem)
    _box(
        [""]
        + [_center(a) for a in ART_WARNING]
        + [
            "",
            _center("MOONCAKE BATCH MISALIGNED"),
            "",
            f"   batch_tokens {batch} · kv_block {kv_block} · {batch / kv_block:.2f} blocks/step",
            "   each prefill step straddles a block boundary",
            "",
            f"   nearest aligned: {down} ({down // kv_block} block) · {up} ({up // kv_block} blocks)",
            f"   decode floor {floor} — {'satisfied' if batch >= floor else 'NOT satisfied'} at {batch}",
        ]
    )
