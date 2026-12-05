# Changes from stock vLLM (v0.31.0)

Fork of upstream vLLM at tag `v0.31.0`, targeting gfx906 (MI50 / Vega 20). Delta against that tag,
measured 2026-12-03: **285 paths added, 156 modified, 22 removed**: detail in
`the wiki, mi50-vllm/raw/repo-docs-2026-12-03/gfx906/CHANGELOG.md`.
Image chain: see `images/v31-dflash/README.md`; the retired `v31-dflash` lineage is in the wiki
(`disagg-release/BUILD-HISTORY`).

**Reading this:** every entry marked *(on)* is active with no environment set. The line states the
value that turns it off. Nothing here requires a flag to work; the flags exist to go back.

## FlashAttention (gfx906)

Vendored from [cassettesgoboom/gfx906-fa-vllm](https://github.com/cassettesgoboom/gfx906-fa-vllm)
(Q8 kernel ported there from llama.cpp-gfx906), wired in as the `CUSTOM` backend. Packed KV slots are
read inside this backend, not beside it. Selected automatically on gfx906.

- `--attention-backend TRITON_ATTN`: turns the fork's FA off and uses stock Triton paged attention.
- `GFX906_FA_KV_SLOT=k8v4|k8v8|k8v16|k16v16`: packed KV cell, 416 / 544 / 784 / 1024 B per head per token (unset = `k16v16`).
- `GFX906_FA_INT8_KV_V=1`: int8 on the V side; build-time switch (off).
- `GFX906_FA_PREALLOC_GATHER=1`: preallocates the gather buffer instead of growing it.
- `GFX906_FA_PAD`, `GFX906_FA_LEGACY`, `GFX906_FA_NO_NONCAUSAL`, `GFX906_FA_NO_WINDOW`: per-feature rollbacks.
- `GFX906_FA_RETIRED_STRICT=1`: developer/diagnostic only; no user-facing effect.

## W8A8 dot4

int8 GEMM/GEMV for GPTQ-INT8 dense models, with the canonical `[N,K]` layout built at load. The policy
picks it automatically for `b8 g128`.

- `VLLM_GFX906_DOT4=col|pg|0`: dispatch mode; `0` is the stock GEMM path (off).
- `VLLM_GFX906_DOT4_MIN_M=256`: the M at which dispatch moves from dot4 GEMV to the GEMM.
- `VLLM_GFX906_DOT4_GEMV_MAX_M=8`: GEMV template ceiling; above it, `ceil(M/8)` passes of `gemv<8>`.
- `VLLM_GFX906_SINGLE_LAYOUT=1` *(on)*: one resident weight copy; `0` restores the dual layout.
- `VLLM_GFX906_WEIGHT_RESIDENCY=single|dual`: weight residency, `single` unless told otherwise.
- `VLLM_GFX906_QUANT_PATH=auto|w4a8_col|w8a8_col|stock`: force the path; `stock` is the master off switch.

## W4A8 lanecol

int4 weights × int8 activations: column GEMV at M ≤ 4 and a per-group staging GEMM above it. Chosen
automatically when the checkpoint is `b4 g128`.

- `VLLM_GFX906_DOT4=0`: falls back to the stock path (off).
- `VLLM_W4A8_GEMV_MAX_M=8`: GEMV cutoff; `0` disables both the GEMV and rows paths.
- `VLLM_GFX906_DOT4_TILE=44`: GEMM tile height.

## Kernel fast paths, on by default

Each of these replaces a generic kernel with a gfx906-specific one. `=0` reverts that one to stock and
changes nothing else, which is useful for bisecting a numerical complaint.

- `VLLM_GFX906_DENSE_GEMV=1` *(on)*: fused dense GEMV; `0` off.
- `VLLM_GFX906_DOWN_GEMV=1` *(on)*: down-projection GEMV; `0` off.
- `VLLM_GFX906_ALIGN_M1=1` *(on)*: M=1 alignment in the expert GEMM; `0` off.
- `VLLM_GFX906_SKINNY_M16=1` *(on)*: skinny M=16 template; `0` off.
- `VLLM_GFX906_SPEC_GEMM=1` *(on)*: spec-decode GEMM path; `0` off.
- `VLLM_GFX906_SPEC_CG_SMALL=1` *(on)*: small-shape cudagraph path for spec decode; `0` off.
- `VLLM_GFX906_TOPK_SINGLE_GROUP=1` *(on)*: single-group top-k for small k; `0` off.
- `VLLM_GFX906_SORT_FREE_SMALL_K=1` *(on)*: sort-free small-k sampler; `0` opts out.
- `VLLM_GFX906_QUANT_LAYER0_MOE=1` *(on)*: load-time int4 of the first MoE layer; `0` disables it.
- `VLLM_CPU_INT4_W4A8=1` *(on)*: the DA8W4 CPU int4 path; `0` disables it.

## MoE W4A16 / WNA16

Expert GEMMs with a dedicated M=1 decode path and a chunked per-expert repack that keeps the load inside
the memory envelope. Tuning overrides: `VLLM_GFX906_MOE_BM`, `VLLM_GFX906_MOE_NPT`, `VLLM_GFX906_MOE_M1`.

- `VLLM_GFX906_GPTQ_MOE=1` (**off**, an exception to the rule above): lets the gfx906 W4A16 kernel take a
  symmetric GPTQ checkpoint instead of falling back to stock Triton WNA16. On
  `palmfuture/Qwen4-35B-A3B-GPTQ-Int4` and one MI50, decode went from about 3.9 to 24 tok/s.
- Dequantisation fix, no switch: the kernel folded `scale * (1024 + zero)` into one fp16 constant, whose
  rounding shifted half the weights by up to half a quantisation step. Every W4A16 checkpoint on this
  kernel was affected. Relative L2 error against an fp32 reference went from 2-3.5 % to 0.07 %
  (symmetric and asymmetric, groups of 32 and 128), the level of the Triton path. The expert block costs
  the same at decode (M ≤ 4) and 3 to 10 % more from M = 8 up. A prebuilt base image gets the kernel
  through `/usr/local/lib/gfx906_moe_override.so` (`csrc/rocm/moe_q_gemm_gfx906_override.cpp`).

## CUDA graphs, KV sizing, policy

The graph ladder, the KV decomposition print and the profile-time graph estimate are all on unless
switched off. The sizing print (`gpu_worker.py:921`) is unconditional: it is the instrument, not a knob.

- `VLLM_GFX906_CUDAGRAPH=1` *(on)*: gfx906 capture ladder for TP 1/2/4; `0` disables graphs entirely.
- `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1` *(on)*: estimate graph memory at profile time; `0` returns to upstream's non-estimated profiling.
- `VLLM_GFX906_MOONCAKE_ALIGNMENT=1` *(on)*: aligns the KV block count to the Mooncake page; `0` off.
- `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1`: opt-in escape hatch for qwen4_exp.
- `VLLM_GFX906_BATCH_FOR_BANNER`: feeds the boot banner only; no behaviour change.

## Collectives

This fork **takes over vLLM's built-in custom all-reduce pathway**. The call sites and the seam are
stock; the implementation behind them is ours. CAR (Custom All-Reduce) is the PCIe-P2P
collective that runs there instead of the stock kernel, and if it cannot start the seam hands the
work back to stock rather than aborting the boot. All paths here are opt-in.

- `VLLM_GFX906_HOST_AR=1`: host-side all-reduce (off); `_MAXELEM` (16384), `_LIB`, `_SHM`, `_WORKER`, `_ALLOW_CAPTURE`.
- `VLLM_GFX906_PERSISTENT_AR=1`: persistent-kernel all-reduce (off); `_LIB`, `_CAPTURE_ONLY`, `_IN_GRAPH_CAPTURE`.

CAR is in its own section below, because it now has a proof.

## Experimental: runs, not default

Work that has been proven on hardware and is still opt-in. Not finished, not abandoned: enabled by a
flag, safe to try, and it will not surprise you by being on.

**CAR (Custom All-Reduce), TP4 over PCIe P2P.** The replacement implementation inside the custom
all-reduce pathway described above. Measured 5.18x RCCL at 1 token and ~8.5 % of a decode step.
Enabled on all four ranks in the Flash-Next release boot of 2026-12-03 and served clean; still opt-in
because it has not been exercised on the W8A8 27B path, where it crashes (below).

- `VLLM_MI50_CAR=1`: turns CAR on (off by default).
- `VLLM_MI50_CAR_LIB=/opt/car/libcar3.so`: the collective library.
- `VLLM_MI50_CAR_SHM=/vllm_mi50_carflags<ts>`: the flag file; one per boot, never reused.
- `CAR_CAP_MODE=7`, `CAR_EAGER=0`: capture mode and eager fallback.
- Boot log prints one line per rank: `MI50 CAR enabled (purpose-built PCIe-P2P all-reduce)`. If it says
  `disabled itself` or `init failed`, CAR is not in use; silence means the seam never loaded.
- **Known crash:** `DOT4=col` + CAR on the 27B W8A8 path fails at first forward. Use one or the other.
- Correctness: the round-21 library was measured 2026-11-07 returning wrong data on the first collective
  at world=4 (later ones correct). That measurement predates the Flash-Next boot above and is why CAR is
  not on by default.

## PLE n-gram table in host memory

The quantised PLE table lives in system RAM instead of VRAM, so the cards hold only the model.
Vendored from [leapdragon/vllm-rdna2-qwen](https://github.com/leapdragon/vllm-rdna2-qwen) at `160184aa`
(branch `rdna2/qwen38-flash-next`, 2026-11-05, Apache-2.0, no NOTICE file upstream).

- `VLLM_PLE_CPU_OFFLOAD=1`: turns the offload path on (off by default).
- `VLLM_PLE_QUANT_DIR=/ple/ples_int4`: quantised-table directory; required when the checkpoint ships no table.
- `VLLM_PLE_DISK_OFFLOAD_DIR`: disk-resident table variant instead of RAM (unset).
- `PLE_OFFLOAD_ANON=1`: anonymous host memory; `0` (default) is file-backed and evictable.
- `PLE_OFFLOAD_PREFAULT=1` *(on)*: every shard resident at start; `0` demand-faults instead.
- `PLE_OFFLOAD_DOORBELL=1` *(on)*: doorbell notification; `0` disables it.
- `VLLM_PLE_OFFLOAD_READY_TIMEOUT=600`: sidecar readiness wait, seconds.
- `VLLM_PLE_IPC_PATH`: override the socket; default `ipc:///tmp/vllm-ple-offload-<tag>.sock`.
- Diagnostic only: `PLE_OFFLOAD_FUSED_CHECK`, `PLE_OFFLOAD_GPU_FLAG`, `PLE_OFFLOAD_DEBUG_TRACE` / `_HOPS` / `_DELAY_MS`.
- `amd/ple_layer.py` here is **not** the file that ships: the image inherits a 1,288-line copy whose
  `Qwen4ExpNGramEmbedding` subclasses `PleOffloadLayer`, while this tree carries a 1,614-line half-port
  (`nn.Module` + the mmap/madvise work) that the recipe does not install. Mount or copy the tree's copy
  and registration drops to 0/4. The recipe asserts the inherited one for that reason.

## Speculative decode and sampling

MTP k=3, the DFlash2 drafter and lookup-assisted drafting (port of curvedinf/int8-vllm DFlash2 GOALOPT
iter 10, greedy-only).

- `VLLM_MTP_DENSE=1`: builds the MTP draft layer dense instead of inheriting the target's GPTQ config; needed when the MTP layer is bf16 inside a W4A8 export.
- `VLLM_DF2_LOOKUP=1`: lookup-assisted drafting; `_MIN_N` (12), `_MAX_N` (32).
- `VLLM_DFLASH_DRAFT_DTYPE`: drafter dtype (fp32 in our profiles).
- `VLLM_GFX906_FUSED_DRAFT=1`: fused draft path (off).
- Diagnostic only: `VLLM_DF2_DEBUG_IDX`, `VLLM_DF2_CAND_DUMP`, `VLLM_GFX906_FA_STRICT=1` (make a silent non-CUSTOM attention fallback fatal).

## Qwen4 / QSA

qwen4_exp onboarding, the sparse-attention top-k guard, and PLE-aware layer classes. The guard needs no
env: above its verified kernel ceiling the selection falls back to the reference path and warns once,
a 262144 budget triggers it, the official 2048 never does. Also here: minimax m3, kimi k3, gemma,
qwen3.5/dflash speculators, mamba/GDN fixes.

- `qwen4` tool-call and reasoning parsers, copied unchanged from upstream vLLM `281bfa5e3`
  (`--tool-call-parser qwen4 --reasoning-parser qwen4`). The upstream `qwen4` renderer is not ported.
- `--kv-cache-dtype fp8` for the main K/V cache of the sparse-attention layers, e4m3 with a scale of
  1.0, decoded in the Triton kernel with integer ops. On a MI50 the kernel output equals the FP16 kernel
  on the dequantised cache; against an exact FP16 cache it differs by about 3 % (relative L2, random
  data). The linear-attention state and the indexer caches are not affected.

## Disaggregated prefill/decode (Mooncake)

Split ranks with KV handoff, L1 DRAM / L2 SSD store and multi-connector metrics. Configured by
`compose.yml` and `disagg/env/*.env`: no environment variables of its own.

## Loader

Passes the live row count (`Mact`) so kernels never write past `out[]`. No env.

## Build

hipcc, ROCm 7.14; all three kernels compile from source.

```bash
docker build -f images/v31-dflash/Dockerfile.kernels -t mi50-vllm:2.1.0 .
```

## Work in progress

- **`turboquant_k8v4`**: fails at init.
- **`k8v8`**: slower at 8k–28k context, no-go.
- **P-KVQ**: per-layer KV precision, not built.
- **TP2 split kernels**: GEMV shipped (`b34800f2bd`); PP GEMM not built.
- **W2A8 Flash-Next**: blocked on loader and BF16/FP8 source.
- **W4A8-27B SmoothQuant**: model pipeline only.
- **PFlash**: design only.
- **W4A4 dense**: not started; rate probe open in `the wiki, mi50-vllm/raw/repo-docs-2026-12-03/gfx906/DEAD-ENDS.md`.
- **Split ops layer**: `p2p-tools` / `car-tools`, not this repo.
- **Host stack**: VBIOS, clocks, PCIe P2P; no repo code.

## Notes

- `nick413@gmail.com` in `csrc/gfx906_fa/*` and `vllm/gfx906_fa/*` is an upstream copyright line from the vendored FlashAttention backend, kept deliberately (Apache-2.0 attribution).
- The FA kernel is not written here: it comes from cassettesgoboom/gfx906-fa-vllm (Nick, Kevin Read), itself a port of the llama.cpp-gfx906 Q8 kernel. Local work is the vLLM integration, the packed KV-slot format and the q8/q4 V gather.
- PLE provenance against `160184aa`: `protocol.py`, `hip_driver.py`, `ple_offload_layer.py` byte-identical; `worker.py` +26/−3 (the `initialize_dummy_weights` compat shim and an int8 sidecar layout); `connector.py` −19 (their `PLE_OFFLOAD_STEP_TIMING` hook, dropped because it imports `vllm.utils.rdna_op_timing`, absent here).
