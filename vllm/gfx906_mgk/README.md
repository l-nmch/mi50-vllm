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

## Stage plan (status 2026-10-16)
1. **Rail** — DONE (8e4be96dda): `libmgk_serve.so` CDLL + health probe + env gate.
2. **MLP decode op** — SERVES + ALIGNMENT v2 LANDED. History: v1 kernel in rail (161850e376);
   custom-op dispatch fix (7e02089b3a) after the python-if folded at trace (FIRST RUN=0);
   SERVED live (256 FIRST RUN) but spec acceptance 0% = fixed-scale-7 activation convention
   vs the fork per-token dynamic. ALIGNMENT v2 (12c37fefbc + 830f82471c): per-token amax/127
   quant for x and pq with row-scale folds in-kernel; weights from the fork own _dot4_b/_dot4_bs
   (tiled col scales, z=0); warmup relocated to base_loader post process_weights_after_loading;
   offline f64 golden PASS (rel 2.6e-4). WIN6 = acceptance retest in flight.
   ORIGINAL v1 TODO LIST (kept for reference):
   a. **Weight bridge** — python fn building `wgu/wgu_z/wgu_s/wdn/wdn_z/wdn_s` layouts from the
      checkpoint tensors at load time; REUSE the megakernel-proto extractor repack logic (the
      one that produced real_mlp/rank*/gu_i8.bin byte-exact). Verify bit-exact vs those bins.
   b. **Call-site wiring** — MLP layer forward in the fork: when `VLLM_GFX906_MGK_MLP=1` AND
      packed decode conditions (mirror `_GDN_EMPTY_CORE_OUT` guards), call the op with torch
      buffers via ctypes (data_ptr); ELSE the stock path unchanged. MUST be a registered
      custom op with in-place out (cudagraph fullgraph constraint) or graph-break-free; check
      whether decode runs eager vs cudagraph in this fork first.
   c. **NUMERIC GATE (mandatory before any perf claim)** — same inputs through stock vs mkp
      path; poisoned checker; expect bit-close (the standalone gates were bit-exact; serving
      numerics via dot4-era quant chains = verify not assume).
   d. **Image build** — copy libmgk_serve.so to /usr/local/lib + package into the image
      (Dockerfile COPY), keep gate default OFF.
   e. **Serve boot + A/B** — dossier gates: >=255/>=225 code, >=1.5x prose; never averaged.
3. **GDN core phases** — conv/gnorm/recurrent into the GDN decode call site.
4. **A/B per the handoff dossier gates.**

## Constraints (from the machine's history — do not relearn)
- Any data-dependent branch/`torch.compiler.disable` inside a traced apply aborts
  boot → dispatch must be a registered custom op with an in-place `out` (dot4 comment).
- One process per rank; never multiplex devices in one process (law #60).
- Numeric gates + poisoned checkers travel WITH the kernels (port doctrine).
