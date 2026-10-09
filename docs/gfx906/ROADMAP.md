# gfx906 roadmap — open work, priority-ordered

**Open work is tracked as GitHub issues** on
[`KIntegrated/vllm-gfx906-mobydick`](../../issues). This file is the ordered
index: one entry per open item, with the issue link, the deliverable and the
gate. Item IDs (C*, G*, L*, N*, U*, HK*, QSA-FN-*, MTP-*, …) are stable across
reorganizations — cite them, not filenames.

- **Closed work → [`CHANGELOG.md`](CHANGELOG.md)** (positive/negative verdicts,
  rejected and superseded items). Closed items must not appear here.
- **Parked work → [`REFRIGERATOR.md`](REFRIGERATOR.md)** (parked with a reopen
  gate; no issues are opened for these).
- **Closed negatives → [`DEAD-ENDS.md`](DEAD-ENDS.md)**.

**Workflow contract:** create an issue for new work; close it only together
with a `CHANGELOG.md` entry and the removal of its line here. Measurements
follow `AGENTS.md` (identical prompts, `prompt_sha1` asserted, interleaved
arms, mclk logged).

Reference workload: Qwen3.5-35B-A3B-AWQ on one MI50 — 40 MoE layers,
E=256, topk=8, hidden=2048, W4A16 group-128 experts; B=1 decode step
≈ 15 ms at 66.5 t/s. Priority = expected gain × confidence ÷ effort+risk.

## Now — user-requested / high priority


### QSA-FN-15 — PLE offload comparison (bespoke mmap vs upstream pinned/UVA) · [#9](../../issues/9)

Decides whether the tester's `MmapShardedNGramEmbedding` survives QSA-FN-11.

**Arm A is closed as a dead-end** (2026-10-05, `DEAD-ENDS.md`): the generic UVA path cannot express
this table. With `--cpu-offload-gb 24 --cpu-offload-params ngram_embedding` the flags are accepted
(`'cpu_offload_params': ['ngram_embedding']`) and the path engages (`Offloader set to UVAOffloader`
per worker) — yet the KV cache (**72,089 tokens**) and the VRAM footprint (**27,956/27,996 MiB**)
are byte-for-byte the no-flag arm's, and decode is inside the 2.4 % interleave drift. The table is
CPU-resident by design: `MmapShardedNGramEmbedding` maps the shard files directly, every rank shares
one page-cache copy, and `set_shard()` refuses anything but CPU tensors — the shards "are not
parameters", so a per-parameter offloader has nothing to move. The mmap *is* the offload.

**Arm B remains open, and it is why this item stays**: the deciding datum is pinned host RAM
(26 GiB now) vs page cache, on the tester's 128 GB box. This host has 46 GB, so no honest
eviction-pressure experiment exists here — the only local contribution is the served host-memory
profile. Ref: `DEVLOG-qwen38-flash-qsa.md` (2026-10-05).

### UP-2 — upstream fp16 QSA for Qwen3.8-Flash-Next · [#11](../../issues/11)

Feature, not bugfix; on gfx906 also a 4.4× kernel win. Shared
`common/qsa_cache.py` edits must stay dtype-general (no CUDA path change); the
upstream copy has moved (103/25). Needs a model eval arm we cannot run here.

## Next — 0.30-post and 0.31

### QSA-FN-10 — next tester measurement list · [#5](../../issues/5)

Prefill breakdown, MTP depth k=2/3/4, long-context quality, drafter graphs,
prefix caching at 147k — one ~30 min session on the tester's box.

### QSA-FN-11 — adopt upstream's official PLE CPU offload · [#6](../../issues/6)

Blocked on a 0.30.1-based line (`vllm-project/vllm#57497`). Verify
`VLLM_PLE_CPU_OFFLOAD=1` engages with the tiny rig, port #57497's AMD half,
validate on the real checkpoint, then delete the bespoke mmap path.




### MBT-1r — residual own-context per-token KV streaming · [#17](../../issues/17)

FIX-H2 cut the B=4/120k wall 75.3 → 44.8 min; the residual ~1.2 ks slope is the
own-context per-token streaming. Also re-anchor the published B=1 prefill sweep
(one point, 64k). Ref: `ttft-prefill-stall.md` §13.14/§13.16.1.

### MTP-1b — remaining Qwen3.8 MTP optimization opportunities · [#18](../../issues/18)

Candidate list cross-checked against `DEAD-ENDS.md` and the spec-decode / FA
dev logs (2026-09-27; full table in the issue). **Covered, do not re-open:**
SYV-2 (our n-gram/prompt-lookup drafter probe is a 0.68× dead-end; the
block-extension form is SYV-12, parked) and SYV-9 (the FA already runs int8 Q8
K at full rate; the Q-side is C6, rejected; the format upside is M6 Part C,
refrigerated). **Partial:** CAT-2 (GQA head packing already shipped; only
head-dim Split-D remains) and J2G-5 (a tuned AMD_GFX906 MoE config already
ships in-tree). **Not applicable:** CAT-4 (the source XQA change has no
counterpart; wide aligned loads are already our latency-hiding rule). **Open:**
SYV-7b, CAT-5, CAT-6 (profile first), J2G-2/3/4/6/7, and SYV-11 + CAT-3 — the
last two blocked by the custom FA's fp16-only `supported_kv_cache_dtypes`.
`MTP-1a`/`MTP-1b-0` are closed (k=2 wins at long context once the `kv_split`
clamp is fixed).

### MTP-1c — dynamic MTP depth / per-request policy · [#19](../../issues/19)

Design work only until MTP-1b shows a real remaining static win; the fork's
dynamic-SD keys on batch tokens, not context length. **Gate:** beat the best
static config on a mixed-context workload.

### C5 — fuse the shared-expert chain · [#21](../../issues/21)

One chain kernel removes two launches per layer (~150–250 µs after the
critical-path discount). Bit-correctness + serving A/B. Ref:
`DEVLOG-moe-m1-sprint.md`.

### N2 — B>1 FA direct store · [#22](../../issues/22)

Store directly into `[B,Hq,D]` for batched single-token decode; B=1 is already
copy-free. Ref: `DEVLOG-fa-attention.md`.

### INT8-PACKED-1 — finish pack-quantized int8/W8A16 support · [#23](../../issues/23)

**Progress 2026-10-09:** (_1_) `qwen3_5_mtp.py` wiring gap fixed (quant_config +
prefix; latent for this checkpoint); (_2_) **numerics gate PASS** — templated
first-token top-5 vs the fp16 reference: identical token sets, logprobs within
~0.1-0.3 nats, one near-tie top-1 flip (760/1421, both ~-0.9) noted; (_3_)
**serving/perf measured**: target-alone @ TP2/8k = C1 **31.5/31.6** tok/s, C8
144.7 agg, KV 197,089. (_4_) **DFlash2 INT8 pairing WORKS (2026-10-09)** — the
W8 int8 draft now serves with DFlash2 spec decode on the MI50s: **mean
acceptance length 4.32-5.86, per-position 0.863/0.784/0.745/0.667/0.667/0.588/
0.549, avg draft acceptance up to 69.5%**. Required an 8-fix hardening chain
(unpopulated dummy-profile buffers + quant-draft weight assumptions) and ONE
recipe divergence: **`expandable_segments` must be OFF for this pairing**
(allocator map failures corrupt late kernels — boot only closes without it).
Full chain + fixes: wiki `concepts/dflash2-spec-decode.md` §INT8 PAIRING +
log 2026-10-09. **Remaining: W8-vs-bf16 draft perf A/B + DEV-marker strip for
the record image.** Ref: `DEVLOG-int8-packed.md`.

### MUSE-2 — Muse-Glimmer + official DFlash assistant · [#25](../../issues/25)

Now working with graphs on (≥ +29 % decode, acceptance 2.82–3.18). ~~B=4~~ —
**B=4 gated + shipped 2026-08-27** (devlog: "VERDICT: SHIPPED · GATE: same A/B at
B=4"; 1.23× at B=4 vs 1.59× at B=1, hybrid Triton −4.5 % noted); the roadmap
line was stale. **Remaining:** ~~the RBLOCK workaround drop~~ — **DONE 2026-10-09: obsolete on
the 0.31 line** (identical Muse boots pass without the env on BOTH the current and
the unfixed image; no repro on torch 2.13.0+gfx906 / triton 3.8.0; guard staged at
`patch-stage/it-rblock-fix/` as optional hardening); and the TP=1 path (boot-OOM
investigation; OOM snapshot + history-armed repro documented, stack capture broken
on this stack — note the spec recipe is TP=2 by design, TP=1 OOMs on the weights
alone). Refs: `DEVLOG-muse-glimmer.md`, `DEVLOG-fa-noncausal.md`.

### FA-STRUCT — remaining FA decode headroom (structural) · [#28](../../issues/28)

KV re-read elimination across q-tiles (~6–9 %), online-softmax rescale batching
(~2.5–4 %), and the PPL-gated M6 Q4-KV bet, plus four housekeeping items.
Ref: `DEVLOG-fa-verify-sq8.md`, `DEVLOG-fa-kernel-batches.md`.

### C7 — persistent/cooperative MoE block · [#29](../../issues/29)

Verify HIP cooperative-launch support and resident-grid capacity on Vega 20
first; follows C1–C3.

## Later / backlog

### LING-1 — Ling-3.0-tiny onboarding (L1–L5) · [#30](../../issues/30)

`BailingMoeV3ForCausalLM`, ~7.5 B BF16: load, profile, then decide on a W16A16
expert kernel, routing specialization and the KDA/MLA workstreams. Stop rule: a
hard MLA/KDA blocker parks Ling.

### NH-LEFT — Nemotron-3.5-Lightning leftovers · [#31](../../issues/31)

NH-4 default flip (after a non-GEMV-bound config), NH-2′ M≤6 revival, NH-6,
TP=2 validation, and the batched fp32 GEMV. (The 6 GQA layers on ROCM_ATTN
were resolved 2026-10-09: the zoo re-scan shows them on CUSTOM FA; see
`DEVLOG-fa-coverage.md`.) Ref: `DEVLOG-nemotron-h.md`.

### HK-1 — drop the legacy env sourcing from `/local/git/AGENTS.md` · [#27](../../issues/27)

In-repo recipes are done; the remaining edit is the protected file plus the
session `canary.sh` line.


### UPR-1 — upstream queue (vLLM): U1–U5 · [#32](../../issues/32)

fastsafetensors GDS fallback, hipify in-source guard, GemmaRMSNorm fused
dispatch, asymmetric W4A16 qzeros repack, review hardening. Human owner + §1
duplicate checks per item.

### UPR-2 — upstream queue (ROCR/TheRock): ROCR-1, ROCR-2 · [#33](../../issues/33)

`IPCRecvHandle` EOF spin and the EventPool permanent allocation latch. Ref:
`cpu-stuck-threads.md`.


## Standing requirements (not issues)

- **QSA-FN-7 — non-regression gate** runs with every QSA item: FA suite,
  in-process PPL on Qwen3.8-27B-AWQ-INT4 (recorded **10.5472**, 0 top-20
  misses; do not use Qwen3.5-27B, which reads 14.3750), Nemotron band
  26.96–27.02, MoE 35B `_bench_gfx906.py` pp2048/tg256. Any QSA change to a
  shared file also needs a bf16 arm.
- **Measurement hygiene** — `docs/gfx906/AGENTS.md` (identical prompts,
  `prompt_sha1`, interleaved arms, mclk, fresh-boot canary). The 2026-09-13/15
  lessons are the reason this is a standing rule, not a per-item note.

## Open questions

- Why does the Q8 side-buffer KV read path win big with MTP k=3
  (−15.5 %/−19.1 % ms/step at 64k/120k) but lose ~6 % at B=1 greedy decode?
  Both same-boot, acceptance unchanged; the sector-waste theory does not
  predict the spec-decode win. (Matters only for a non-spec-decode default;
  `DEVLOG-fa-legacy0-b1-decode.md`.)
- What exact call site accounts for the remaining roughly 158 µs/step of
  MoE-adjacent `[1,2048]` copies?
- What is llama.cpp's component-level kernel budget on the same MI50?
- Does `topkGating`'s cost come from structure or a hidden memory round trip?
  (feeds C1)
