# gfx906 megakernel — serving port rail

**Goal:** the megakernel pieces (verified in `patch-stage/megakernel-proto/`) executing
inside a serving vLLM, env-gated, A/B-able, reversible.

## Precedents in-tree (copy the pattern, don't invent)
- `vllm/model_executor/kernels/linear/mixed_precision/exllama.py` — dot4 via
  `ctypes.CDLL($VLLM_GFX906_DOT4_LIB | /usr/local/lib/dot4_serve.so)`.
- `vllm/gfx906_fa/` — package + `vllm._gfx906_fa_C` pyext + backend registration
  + `VLLM_GFX906_FA_STRICT` fail-loud knob (registered from `platforms/rocm.py`).

## Insertion points found (2026-10-16)
- GDN decode: `qwen_gdn_linear_attn.py` — `torch.ops.vllm.qwen_gdn_attention_core`
  (the conv+recurrent+gate core; decode path conditions at `_GDN_EMPTY_CORE_OUT`).
- MLP decode: the MLP layer's forward (int8 via dot4 GEMV knobs today).
- lm_head: note the vnext "greedy_top1_mintokens" attempt was REJECTED by them —
  deprioritize.

## Stage plan
1. **This rail** — `libmgk_serve.so` CDLL + health probe + env gate (`VLLM_GFX906_MGK_*`, default OFF).
2. **MLP decode op** — `mlp_layer3` (b8-batched gu/dn, bit-exact vs standalone vehicle
   verified) replaces the fork MLP decode path for gate-on; weight bridge = sibling of
   `_build_dot4_layout` (GPTQ quad unpack already exists there for the same tensors).
   Numeric gate: output vs the fork's path on identical inputs (poisoned checker).
3. **GDN core phases** — conv/gnorm/recurrent into the GDN decode call site.
4. **A/B per the handoff dossier gates** (>=255/>=225 code, >=1.5x prose; never averaged).

## Constraints (from the machine's history — do not relearn)
- Any data-dependent branch/`torch.compiler.disable` inside a traced apply aborts
  boot → dispatch must be a registered custom op with an in-place `out` (dot4 comment).
- One process per rank; never multiplex devices in one process (law #60).
- Numeric gates + poisoned checkers travel WITH the kernels (port doctrine).
