# Changes from stock vLLM (v0.31.0)

Fork of upstream vLLM, base tag `v0.31.0`, default branch `gfx906/v0.31.0-dot4`.
Delta vs stock: 152 files modified, 81 added, 8 removed (2026-11-13).
One line per change: **what it is — status — env var.** Details and
measurements: `docs/gfx906/CHANGELOG.md`; image chain: `BUILD-DOCKER.md`.

## The changes

- **GFX906 FA (custom flash-attention)** — our own Q8 FA kernel for gfx906;
  every serve runs on it. SHIPPED. `GFX906_FA_KV_SLOT` (packed KV),
  `GFX906_FA_PAD=0`, `GFX906_FA_LEGACY=1`, `GFX906_FA_NO_NONCAUSAL=1` are
  rollbacks.
- **W8A8 dot4 (dense TP4/TP2 27B int8 GEMM)** — port of the int8-vllm "dot4"
  W8A8 GEMM/GEMV engine for the GPTQ-INT8 27B dense model (served TP4 on
  4× MI50, now the TP2+TP2 split prod). SHIPPED, default on for the w8a8 path.
  `VLLM_GFX906_DOT4=0|col|pg`, `VLLM_GFX906_SINGLE_LAYOUT=0`,
  `VLLM_GFX906_DOT4_MIN_M`, `VLLM_GFX906_WEIGHT_RESIDENCY`,
  `VLLM_GFX906_QUANT_PATH`.
- **int8 KV cache — packed KV slots (q8K/q8V, q8K/q4V)** — K is always
  q8_0; V selectable as fp16/int8/q4 via slots `k16v16` / `k8v16` / `k8v8` /
  `k8v4` (416–1024 B per head/token). SHIPPED — prod runs `k8v4`, which is
  what lets 262k ctx fit (2.42x vs fp16). `GFX906_FA_KV_SLOT` (unset =
  k16v16; legacy aliases off/fp16/int8/q4). Pending: `k8v8` (q8V) measured
  NO-GO (slower at 8k–28k ctx); V-side int8 work parked (lane A1);
  per-layer KV precision (P-KVQ) not built.
- **CAR (custom all-reduce)** — rework of vLLM's built-in all-reduce path;
  our own all-reduce lib for TP over PCIe. WORK IN PROGRESS, incomplete.
  Opt-in `VLLM_MI50_CAR=1` (currently aborts on this host — prod runs RCCL).
- **MoE W4A16/WNA16 kernels** — gfx906 MoE expert GEMMs + M=1 decode path +
  load-time int4 of the first MoE layer. SHIPPED, default on.
  `VLLM_GFX906_QUANT_LAYER0_MOE=0` kills layer-0 quant.
- **W4A8 Flash-Next lane** — W4A8 lane-col GEMM for the Flash-Next model.
  DORMANT — do not switch prod to it without an explicit instruction.
- **Scheduler/worker prealloc** — long-context FA gather reserve + persisted
  cudagraph-reserve estimator so big-context boots stop OOMing mid-capture.
  SHIPPED (running code). `GFX906_FA_PREALLOC_GATHER`.
- **Mooncake disagg (split P/D)** — prefill/decode split over Mooncake
  (KV handoff + L1/L2 store), incl. the multi_connector prom-metrics patch.
  SHIPPED (prod).
- **QSA/PLE + model onboarding** — qwen4_exp (PLE n-gram host table),
  minimax m3, kimi k3, gemma, qwen3.5/dflash speculators, mamba/GDN fixes.
  SHIPPED. `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1` is the escape hatch.
- **Spec decode + sampling** — MTP k=3 spec decode, sort-free small-k sampler.
  SHIPPED. `VLLM_GFX906_SORT_FREE_SMALL_K=0` opts out of the sampler path.
- **Build** — gfx906 extension build (hipcc), ROCm 7.14 pins, image chain
  (`Dockerfile.kv` → `kv2` → `multikv` → `Dockerfile.mc0314`).
- **Tests + bench + docs** — the regression gates, bench harness, and the
  devlog record (`docs/gfx906/`). Not part of the installed package.

## Pending issues

- **CAR** — first collective returns wrong data with rc=0; world-size refactor
  stalls; not enabled in prod. See the `collectives` wiki lane.
- **W8A8** — `DOT4=col` crashes the 27B at first forward on the CAR config
  (open A1/A2); end-to-end gain is ~0 %; the MoE dot4 port (w13 kernel) is
  still to be built.
- **Visibility** — Gitea web is private but anonymous git fetch succeeds;
  decide whether to close it.
- **README stale** — says "0.30.0 line"; base is v0.31.0.
- **PII/infra names** — `nick413@gmail.com` in `csrc/gfx906_fa/*` headers,
  infra hostnames/IPs/paths in ~116 bench/docs files. No secrets (checked
  all branches + history, 2026-11-13).
- **Leftovers** — 4 committed `.bak*` files in `vllm/gfx906_fa/`;
  `patch-stage/ship/` is one feature ahead of prod
  (`GFX906_FA_SKIP_GATHER_ON_DIRECT` not in the image); image tags `1.40`/
  `1.41` of the mc0314 family not separately documented (1.42 is canonical).
