"""vllm_mtp_top_tokens.py — add `get_top_tokens` to the Qwen4Exp MTP head so that
`--speculative-config '{"use_local_argmax_reduction": true}'` becomes usable on this fork.

WHY
---
vLLM 0.31 has a local-argmax path for draft sampling:
    v1/spec_decode/llm_base_proposer.py::_greedy_sample
        if self.use_local_argmax_reduction:
            return self.model.get_top_tokens(hidden_states)      # <- needs this method
        ...
        return self.model.compute_logits(hidden_states).argmax(dim=-1)   # <- what we do today

With it off, each draft step materialises the FULL vocabulary logits and all-gathers them across
TP4 (O(batch * vocab)). With it on, `LogitsProcessor.get_top_tokens` computes a *shard-local* argmax
and all-gathers only (value, index) pairs — O(batch * 2 * tp_size). With MTP k=3 that saving is paid
three times per decode step.

The proposer refuses to start if the option is set and the draft model lacks the method:

    ValueError("use_local_argmax_reduction is enabled but draft model ... does not implement
                get_top_tokens()")

`get_top_tokens` exists on `qwen3_5_mtp` and `gemma4_mtp` and on `LogitsProcessor`, but not anywhere
in `models/qwen4_exp/`. Our MTP head's `compute_logits` is already the trivial
`self.logits_processor(self.lm_head, hidden_states)`, so the method is a one-line delegation.

APPLY
-----
    python3 vllm_mtp_top_tokens.py --vllm-root /usr/local/lib/python3.12/dist-packages/vllm
    python3 vllm_mtp_top_tokens.py --vllm-root /usr/local/lib/python3.12/dist-packages/vllm --write

Idempotent; writes a `.bak-topk` backup; py_compile-checks after writing and restores on failure;
refuses to patch if the anchor is not found exactly once (so an upstream drift fails loudly).
"""
from __future__ import annotations

import argparse
import pathlib
import py_compile
import sys

MARKER = "# --- MI50: local-argmax draft sampling (vllm_mtp_top_tokens.py) ---"

ANCHOR = """    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)"""

PATCH = ANCHOR + """

    {MARKER}
    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        \"\"\"Greedy draft tokens without all-gathering full vocab logits.

        Required by `use_local_argmax_reduction`. Each TP rank takes a shard-local argmax and only
        (value, index) pairs cross the fabric, so communication is O(batch * 2 * tp_size) instead of
        O(batch * vocab_size). Returns GLOBAL vocab indices, which is what the proposer expects.
        \"\"\"
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-root", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    target = pathlib.Path(a.vllm_root) / "models/qwen4_exp/amd/mtp.py"
    if not target.exists():
        print(f"not found: {target}")
        return 2
    src = target.read_text()

    if MARKER in src:
        print("already patched (marker present) — nothing to do")
        return 0
    if src.count(ANCHOR) != 1:
        print(f"anchor not found exactly once (found {src.count(ANCHOR)}) — inspect before patching")
        return 3
    if not a.write:
        print(f"DRY RUN — would add get_top_tokens to {target.name} "
              f"({len(ANCHOR)} -> +{len(PATCH) - len(ANCHOR)} chars)")
        return 0

    target.with_suffix(target.suffix + ".bak-topk").write_text(src)
    target.write_text(src.replace(ANCHOR, PATCH.replace("{MARKER}", MARKER), 1))
    try:
        py_compile.compile(str(target), doraise=True)
        print(f"patched {target}  (syntax OK)")
        return 0
    except Exception as e:
        print(f"syntax check FAILED: {e} — restoring")
        target.write_text(src)
        return 4


if __name__ == "__main__":
    sys.exit(main())
