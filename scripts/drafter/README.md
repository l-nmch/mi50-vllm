# Drafter tooling (DFlash2 spec drafter, 4-bit experiments)

Gotcha context: `gptqmodel` maps a drafter onto a plain causal LM, so it emits `model.`-prefixed
names, invents `lm_head`/`embed_tokens`, and **never sees** the drafter modules
(`candidate_selector.*`, `fc.*`, `layers.N.attention_conv.*`, `layers.N.mlp_conv.*`). Always run
`assemble_drafter.py` afterwards: it takes the dense set from the source checkpoint, drops the 35
modules that got quantized, and grafts the GPTQ tensors with `model.` stripped -> 186 tensors
(140 quant + 46 dense), matching the reference build.

| script | purpose |
|---|---|
| `make_drafter_gptq.py` | GPTQ build (calibrated). Pass `--base <src>-clean` (the copy without the stale `quantize_config.json`). |
| `assemble_drafter.py` | graft a gptqmodel output onto the drafter module tree |
| `strip_invented.py` | drop invented `lm_head`/`embed_tokens` (assemble already does this) |
| `verify_drafter_weights.py` | RTN vs GPTQ weight reconstruction error vs the dense source. NOTE: favours RTN by construction (GPTQ minimises *output* error) -- do not rank recipes with it. |
| `test_dynamic_bits.py` | proves per-module bits: `-:` prefix = EXCLUDE, positive pattern = real override |
| `test_drafter_shapes.py` | gate the W4A8 kernels on the drafter shapes (unsharded) |
| `test_drafter_sharded.py` | same, TP2-sharded shapes (what the kernel actually sees) |

Measured 2026-11-20 (W4A8 target, spec NS7): RTN-4 accepted 0/1792, GPTQ-4 0/4179, 8-bit PTQR
362/1743 (68 %). Uniform 4-bit does not draft; the reference drafter is PTQR-*retrained*, not
quantized (`int8-vllm/scripts/ptqr_draft_export.py`).
