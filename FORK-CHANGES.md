# Changes from stock vLLM (v0.31.0)

This repository is a fork of upstream [vLLM](https://github.com/vllm-project/vllm).
Base: upstream tag `v0.31.0` (in our history), default branch `gfx906/v0.31.0-dot4`.

This file lists everything the fork adds or changes versus stock, and why.
File-level delta as of 2026-11-13: **152 files modified, 81 added, 8 removed**
(`diff -rq` against the v0.31.0 tag). For the measurement record behind each
change, see `docs/gfx906/CHANGELOG.md`; for the image chain, `BUILD-DOCKER.md`.

## 1. Custom FlashAttention backend ("GFX906 FA", `CUSTOM`)

- **New:** `csrc/gfx906_fa/` (HIP kernels), `vllm/gfx906_fa/` (backend, paged path,
  `kv_pack.py`, mm-encoder adapter), prebuilt `artifacts/_gfx906_fa_C*.so` (22.6 MB,
  sha256 in `BUILD-DOCKER.md`), plus changes in `vllm/v1/attention/backends/*`,
  `vllm/model_executor/layers/attention/*`, `vllm/config/attention.py`.
- **Purpose:** gfx906 (MI50/MI60, wave64, no MFMA) has no vendor-supported
  flash-attention path; this is a custom Q8 FA with int8 K, packed KV slots
  (fp16/int8/q4, opt-in `GFX906_FA_KV_SLOT`), head-dim padding (96/128/256),
  non-causal batches, ViT attention, and long-context gather preallocation.
  Rollback switches: `GFX906_FA_PAD=0`, `GFX906_FA_LEGACY=1`,
  `GFX906_FA_NO_NONCAUSAL=1`, `GFX906_FA_KV_SLOT=off`.
- **Pending:** four committed `.bak*` files inside `vllm/gfx906_fa/` are leftover
  development snapshots — cleanup, not load-bearing.

## 2. MoE + GEMM kernels (gfx906)

- **New:** `csrc/rocm/moe_align_m1_gfx906.cu`, `moe_q_gemm_gfx906.cu`,
  `dense_gemv_gfx906.cu`; `csrc/libtorch_stable/moe/*` + `quantization/gptq/
  q_gemm_m1_maxilp.cu`; `vllm/model_executor/layers/fused_moe/`
  (`experts/gfx906_w4a16_moe.py`, six `AMD_GFX906` tuned-config JSONs, oracle
  paths), `w4a8_lanecol.py`, `c4_layer0_moe.py`.
- **Purpose:** W4A16/WNA16 MoE expert GEMMs and fp16 skinny GEMV tuned for the
  32 GB MI50 (M=1 decode path, fused M=1 align, load-time int4 quant of the
  first MoE layer `VLLM_GFX906_QUANT_LAYER0_MOE`). All measured wins, all
  default-on with kill switches; every path has a test in `tests/kernels/moe/`.

## 3. CAR — custom all-reduce

- **New:** `workbench/car/` (`libcar3.c` + built `libcar3.so`),
  `vllm/distributed/device_communicators/gfx906_host_ar.py`,
  `gfx906_persistent_ar.py`; changes in `parallel_state.py`,
  `communication_op.py`, `quick_all_reduce.py`, `cuda_communicator.py`.
- **Purpose:** beat RCCL for TP all-reduce over PCIe (measured ~1.7x at the
  5 KB decode shape).
- **Pending (do not enable in prod):** first collective returns wrong data with
  `rc=0` (flag/epoch mismatch; structural fix designed, not landed); the
  world-size refactor builds but stalls; the earlier re-test of vLLM's own
  custom-AR under live P2P was NO-GO (upstream's is MI300-gated). It ships
  baked in the image at `/opt/car`, opt-in via `VLLM_MI50_CAR`, and on this
  host the seam aborts at startup (amdsmi returns 0 handles). Both prod
  engines currently run RCCL.

## 4. Scheduler / worker memory management

- **Changed:** `vllm/v1/worker/gpu_worker.py` (prealloc-gather one-generation
  reserve + persisted cudagraph-reserve estimator),
  `vllm/v1/core/sched/scheduler.py` (gather slot reservation),
  `vllm/platforms/rocm.py` (`is_fully_connected` no longer IndexErrors when
  amdsmi sees fewer GPUs than requested).
- **Purpose:** make the long-context FA gather reserve fit a deterministic VRAM
  budget instead of failing mid-capture. This is the currently running code
  (committed 2026-11-13 from the running image — see `BUILD-DOCKER.md` §5).

## 5. Model onboarding (AMD/gfx906 paths)

- **New/changed:** `vllm/models/qwen4_exp/` (PLE n-gram mmap shards,
  family-match guards, cudagraph PIECEWISE downgrade, 4 GiB index-buffer
  clamp), `minimax_m3/` amd ops, `kimi_k3/amd/kda.py`, `gemma3.py`/`gemma4*`,
  `qwen3_5*.py` + dflash/dflash2 speculators, mamba/GDN fixes (V2 mamba `align`
  seed fix, spec-decode bounds), `flash_linear_attention` ports,
  `deepseek_mtp.py`/`deepseek_v2.py`.
- **Purpose:** make these specific checkpoints load and serve correctly on
  gfx906 where stock vLLM faults, hangs, or mis-sizes memory. Each fix is
  gated by a test or devlog in `docs/gfx906/DEVLOG-*.md`.

## 6. Quantization glue

- **New/changed:** `compressed_tensors_w8a16_channel_dequant.py`,
  `inc/schemes/inc_wna16_linear.py`, `auto_awq.py`/`auto_gptq.py` gfx906
  fallbacks, `exllama.py` w4a8 lane, GPTQ M=1 max-ILP dispatch.
- **Purpose:** support W4A16/W8A16/AWQ/GPTQ checkpoints on gfx906, including
  the intentional fallback to the custom WNA16 path (logged once, not
  per-layer).

## 7. Disaggregation / Mooncake

- **New/changed:** `mooncake_connector.py` (HF transfer),
  `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py`,
  `docker/multikv/` (multi_connector prom-metrics patch), `docker/mc0314/` +
  `Dockerfile.mc0314` (the running image's overlay), `docker/kvsizing/`.
- **Purpose:** split prefill/decode topology (TP2 prefill + TP2 decode) with
  Mooncake as KV handoff and L1/L2 cache. The `1.42-mc0314` overlay is
  reproducible from this repo (see `BUILD-DOCKER.md` §5).

## 8. Spec decode / sampling

- **Changed:** `vllm/v1/sample/ops/topk_topp_sampler.py` (sort-free small-k,
  default ON), `vllm/v1/spec_decode/llm_base_proposer.py`, MTP/dflash2
  speculators, `vllm/v1/core/kv_cache_utils.py`.
- **Purpose:** MTP k=3 speculative decode and cheaper sampling on the gfx906
  path.

## 9. Build system

- **Changed:** `setup.py`, `CMakeLists.txt`, `cmake/hipify.py`, `pyproject.toml`,
  `requirements/build/rocm.txt`, `docker/Dockerfile`, vendored
  `transformers/configuration_utils.py`.
- **Purpose:** build the in-tree extensions for gfx906 (hipcc, gfx906
  offload arch) and pin the ROCm 7.14 stack.

## 10. Tests

- **New:** ~30 files under `tests/` (FA coverage, MoE WNA16, mamba/GDN bounds,
  PLE shards, quantization fallbacks, gfx906 fallback guard, worker GC freeze).
- **Purpose:** regression gates for every item above. Run record:
  `docs/gfx906/CHANGELOG.md`.

## 11. Bench, tools, workbench, docs

- **New:** `bench/` (dot4 serve harness), `workbench/` (CAR + bench harness),
  `tools/` (draft-vocab builder, FA coverage census, `pi-extensions`),
  `docs/gfx906/` (~2.2 MB of devlogs, runbooks, dead-end register),
  `.agents/skills/` (four gfx906 agent skills).
- **Purpose:** measurement, diagnostics, and the knowledge base behind the
  changes. Not part of the installed `vllm` package.

## 12. Issue templates

- **Removed:** 8 upstream `.github/ISSUE_TEMPLATE/*` files.
- **Added:** 4 fork templates (`bug-report`, `experiment`, `gfx906-task`,
  `upstream-contribution`) + updated `config.yml`.
- **Purpose:** match this repo's workflow (it is a project repo, not the
  upstream project).

## 13. Image build files

- **New:** `Dockerfile.kv`, `Dockerfile.kv2`, `Dockerfile.mc0314` (chain in
  `BUILD-DOCKER.md`), `Dockerfile.12`/`Dockerfile.13`/`Dockerfile.autopilot`
  (historical earlier-image overlays), `build_and_push_docker.sh`,
  `BUILD-DOCKER.md`.
- **Purpose:** make every serving image reproducible from a fresh clone.

## Pending issues

- **CAR** — first-collective wrong-data bug + world-size stall; not enabled in
  prod, opt-in only. See §3 and the `collectives` lane in the wiki.
- **W4A8 Flash-Next lane is dormant** — do not switch prod back to it without
  an explicit instruction (see `BUILD-DOCKER.md` project-focus note).
- **Repo visibility** — Gitea web UI is private, but anonymous git fetch
  currently succeeds; decide whether to close that.
- **README is stale** — header still says "0.30.0 line"; the base is v0.31.0.
- **PII/infra names** — third-party `nick413@gmail.com` in `csrc/gfx906_fa/*`
  copyright headers, plus infra hostnames/IPs/`/home/*` paths in ~116
  bench/docs files and `docs/prod-safety-prep/config.yaml.live`. No secrets
  (verified 2026-11-13, all branches, incl. history pickaxe).
- **Staging ahead of prod** — `patch-stage/ship/` holds a newer
  `gfx906_fa_backend.py` (`GFX906_FA_SKIP_GATHER_ON_DIRECT`) that is not in
  the running image; git matches the image by design.
- **Leftovers** — four `.bak*` files in `vllm/gfx906_fa/`; intermediate image
  tags `1.40`/`1.41` of the same mc0314 overlay family are not separately
  documented (1.42 is the canonical overlay).
