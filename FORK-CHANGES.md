# Changes from stock vLLM (v0.31.0)

Fork of upstream vLLM, base tag `v0.31.0`. Delta vs stock (2026-11-13): 152 files modified, 84 paths
added, 8 removed. Details: `docs/gfx906/CHANGELOG.md`. Image chain: `BUILD-DOCKER.md`.

Values below are what our profiles set. Where the code default differs, it is stated.

## Shipped

**GFX906 FA** — FlashAttention backend vendored from [cassettesgoboom/gfx906-fa-vllm](https://github.com/cassettesgoboom/gfx906-fa-vllm) (Q8 kernel ported there from llama.cpp-gfx906), integrated as the `CUSTOM` backend and extended here with packed KV slots and q8/q4 V gather. Packed KV is read inside this backend, not beside it.
- `GFX906_FA_KV_SLOT` — `k8v4` 416 B per head per token (int8 K, q4_0 V) · `k8v16` 784 B · `k8v8` 544 B · `k16v16` 1024 B (unset). Layout in `vllm/gfx906_fa/kv_pack.py`
- `GFX906_FA_INT8_KV_V` — V-side int8 build switch (off)
- `GFX906_FA_PAD`, `GFX906_FA_LEGACY`, `GFX906_FA_NO_NONCAUSAL` — rollbacks

**W8A8 dot4** — int8 GEMM / GEMV for GPTQ-INT8 dense models.
- `VLLM_GFX906_DOT4` — `col` (default), `pg`, `0` = stock
- `VLLM_GFX906_DOT4_MIN_M` — mid-M cutoff between GEMV and GEMM
- `VLLM_GFX906_SINGLE_LAYOUT`, `VLLM_GFX906_WEIGHT_RESIDENCY` — layout and weight residency
- `VLLM_GFX906_QUANT_PATH` — `auto`, `w4a8_col`, `w8a8_col`, `stock`

**MoE W4A16 / WNA16** — expert GEMMs, M=1 decode path, load-time int4 of the first MoE layer.
- `VLLM_GFX906_QUANT_LAYER0_MOE` — `0` disables layer-0 quant

**W4A8** (`w4a8_lanecol`) — int4 weights x int8 activations, column GEMV, M <= 4.
- `VLLM_W4A8_GEMV_MAX_M` — GEMV cutoff (default 8); `0` disables the GEMV and rows paths

**KV auto-sizer and prealloc** — derives each KV term from measurement, gather pad and reuse, persisted cudagraph reserve.
- `GFX906_FA_PREALLOC_GATHER`
- `GFX906_FA_RETIRED_STRICT` — developer/diagnostic only

**Disaggregated prefill/decode (Mooncake)** — split ranks with KV handoff, L1 DRAM / L2 SSD store, multi-connector metrics patch.
- no env — `compose.yml` and `disagg/env/*.env`

**PLE CPU offload** — vendored from [leapdragon/vllm-rdna2-qwen](https://github.com/leapdragon/vllm-rdna2-qwen) at `160184aa` (branch `rdna2/qwen38-flash-next`, 2026-11-05, Apache-2.0). Checked against that revision: `protocol.py`, `hip_driver.py` and `ple_offload_layer.py` are **byte-identical**; `worker.py` carries +26/−3 (the `initialize_dummy_weights` compat shim in `vllm_api_compat.py`, and an int8 sidecar layout of ours that widens the accepted layouts); `connector.py` carries −19 (their `PLE_OFFLOAD_STEP_TIMING` profiling hook, dropped because it imports their `vllm.utils.rdna_op_timing`, which does not exist here). Their repo has no NOTICE file; the Apache-2.0 LICENSE is retained. Keeps quantised PLE tables in host RAM instead of VRAM. The table is a separate artefact: the Flash-Next W4A8 int4 checkpoint carries no table of its own (~32 GiB RSS, ~0.2 GiB on the card, measured).
- **`amd/ple_layer.py` in this repo is not the file that ships.** The image inherits a 1,288-line copy from the base whose `Qwen4ExpNGramEmbedding` subclasses `PleOffloadLayer`; this tree carries a 1,614-line half-port (`nn.Module`, plus the `MmapShardedNGramEmbedding` / madvise work) that the recipe does not install. Mounting or copying the tree's version drops PLE registration to 0/4 and the engine refuses to start (`no PleOffloadLayer was found`). The recipe asserts the inherited copy's line count and base class for exactly that reason.
- `VLLM_PLE_CPU_OFFLOAD` — enables the offload path (off)
- `VLLM_PLE_QUANT_DIR` — quantised-table directory; required for checkpoints that ship no table (unset)
- `VLLM_PLE_DISK_OFFLOAD_DIR` — disk-resident table variant (unset)
- `PLE_OFFLOAD_ANON` — `0` file-backed, evictable page cache · `1` anonymous host memory, unreclaimable and unshareable (0)
- `PLE_OFFLOAD_PREFAULT` — pre-warm every shard resident at start · `0` demand-fault (1)
- `VLLM_PLE_OFFLOAD_READY_TIMEOUT` — sidecar readiness wait, seconds (600)
- `VLLM_PLE_IPC_PATH` — override the IPC path; the reference sets this via `ParallelConfig`, we honour the env var instead (auto: `ipc:///tmp/vllm-ple-offload-<tag>.sock`)
- internal gates, not user-facing — `PLE_OFFLOAD_DOORBELL`, `PLE_OFFLOAD_FUSED_CHECK`, `PLE_OFFLOAD_REQUEST_DECODER`, `PLE_OFFLOAD_GPU_FLAG`, `PLE_OFFLOAD_DRIVER_AVAILABLE`, `PLE_OFFLOAD_DEBUG_TRACE` / `_HOPS` / `_DELAY_MS`
- mounting any `ple_layer.py` over the image replaces the `PleOffloadLayer` subclass with the tree's plain `nn.Module` and registration drops to 0/4 — mount no python files

**QSA / PLE and model onboarding** — qwen4_exp, minimax m3, kimi k3, gemma, qwen3.5/dflash speculators, mamba/GDN fixes.
- `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH` — escape hatch

**Spec decode and sampling** — MTP k=3, DFlash2 drafter, lookup-assisted drafting (port of curvedinf/int8-vllm DFlash2 GOALOPT iter 10, greedy-only), sort-free small-k sampler.
- `VLLM_MTP_DENSE` — `1` builds the MTP draft layer dense instead of inheriting the target's GPTQ config; needed when the MTP layer is stored bf16 in a W4A8 export
- `VLLM_DF2_LOOKUP` — `1` enables lookup-assisted drafting · `VLLM_DF2_LOOKUP_MIN_N` (12) · `VLLM_DF2_LOOKUP_MAX_N` (32)
- `VLLM_DFLASH_DRAFT_DTYPE` — drafter dtype (fp32 in our profiles)
- `VLLM_GFX906_SORT_FREE_SMALL_K` — `0` opts out of the sampler path
- diagnostic only: `VLLM_DF2_DEBUG_IDX`, `VLLM_DF2_CAND_DUMP`

**Loader** — passes the live row count (`Mact`) so kernels never write past `out[]`. No env.

**Build** — hipcc, ROCm 7.14. All three kernels compile from source.

```bash
docker build -f images/v31-dflash/Dockerfile.kernels -t mi50-vllm:2.0.0 .
```

## Work in progress

- **CAR** — opt-in (`VLLM_MI50_CAR=1`); the shipped lib is round-21, measured 2026-11-07 to return
  wrong data on the first collective at world=4 (later collectives ok). The seam in
  `cuda_communicator.py` degrades to the default custom all-reduce instead of aborting — CAR never
  takes a boot down
- **W8A8 with CAR** — `DOT4=col` + CAR on the 27B W8A8 path crashes at first forward
- **`turboquant_k8v4` preset** — fails at init
- **`k8v8`** — measured slower at 8k–28k context, no-go
- **P-KVQ** — per-layer KV precision, not built
- **TP2 split kernels** — GEMV shipped (`b34800f2bd`); PP GEMM not built
- **W2A8 Flash-Next** — blocked on loader and BF16/FP8 source
- **W4A8-27B SmoothQuant** — model pipeline only
- **PFlash** — design only
- **W4A4 dense** — not started; rate probe open in `docs/gfx906/DEAD-ENDS.md`
- **Split ops layer** — `p2p-tools` / `car-tools`, not this repo
- **Host stack** — VBIOS, clocks, PCIe P2P; no repo code

## Notes

- `nick413@gmail.com` in `csrc/gfx906_fa/*` and `vllm/gfx906_fa/*` is an upstream copyright line from the vendored FlashAttention backend, kept deliberately (Apache-2.0 attribution).
- The FA kernel itself is not written here: it comes from cassettesgoboom/gfx906-fa-vllm (Nick, Kevin Read), itself a port of the llama.cpp-gfx906 Q8 kernel. Local work is the vLLM integration, the packed KV-slot format, and the q8/q4 V gather.
