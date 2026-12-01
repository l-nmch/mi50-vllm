# Changes from stock vLLM (v0.31.0)

Fork of upstream vLLM, base tag `v0.31.0`.
Delta vs stock (recounted 2026-11-13 against a fresh upstream clone): 152 files modified,
84 paths added, 8 removed (upstream issue templates).
Details and measurements: `docs/gfx906/CHANGELOG.md`. Image chain: `BUILD-DOCKER.md`.

Each feature lists its knobs on one line directly beneath it. Defaults are the deployed values.

---

## Shipped

### GFX906 FA
Custom Q8 flash-attention kernel for gfx906. Every serve runs on it.
`GFX906_FA_KV_SLOT=k8v4` · rollbacks: `GFX906_FA_PAD=0` `GFX906_FA_LEGACY=1` `GFX906_FA_NO_NONCAUSAL=1`

### W8A8 dot4 (dense int8 GEMM)
Port of the int8-vllm "dot4" W8A8 GEMM/GEMV engine for the GPTQ-INT8 27B. Default on for the w8a8 path.
`VLLM_GFX906_DOT4=col` (`=0` falls back to stock) · `VLLM_GFX906_DOT4_MIN_M` · `VLLM_GFX906_SINGLE_LAYOUT=1` · `VLLM_GFX906_WEIGHT_RESIDENCY=single` · `VLLM_GFX906_QUANT_PATH=auto|w4a8_col|w8a8_col|stock`

### Packed KV slots (int8 K / int8 or 4-bit V)
K is always q8_0; V is fp16/int8/q4 per slot. `k8v4` packs the cell from 1024 B to 416 B (2.46x), which is what lets 262k context fit. Code default is off; our profiles set it.
`GFX906_FA_KV_SLOT=k8v4` (compose default) · unset = `k16v16`, no packing · also `k8v16`, `k8v8` · `GFX906_FA_INT8_KV_V=1` (V-side int8 build switch, off)

### TurboQuant KV quant, ported to int8
gfx906 has no FP8, so K stays q8_0 without rotation and the compression moves to V. The in-tree `turboquant_*` backend and presets are that port; its output is the packed slots above.
`turboquant_k8v4` preset · (preset currently fails at init — see WIP)

### MoE W4A16 / WNA16 kernels
gfx906 MoE expert GEMMs, M=1 decode path, and load-time int4 of the first MoE layer. Default on.
`VLLM_GFX906_QUANT_LAYER0_MOE=0` disables layer-0 quant

### W4A8 (w4a8_lanecol)
Int4 weights x int8 activations, col-mode GEMV, bit-exact. 1.56–1.70x vs the W8A8 kernel at M=1/2/4. Decode-only, capped at M<=4; the GEMM does not exist. Dormant: the W4A8 product is parked (2026-11-03), the W2A8 consumer is backlogged.
`VLLM_W4A8_GEMV_MAX_M=8` (GEMV cutoff; `=0` disables the GEMV and rows paths)

### Scheduler / worker prealloc, KV auto-sizer
Derives every KV term (non-KV, cudagraph capture, FA workspace, store staging) and gives the remainder to KV — roughly 30% more than the old fixed 4 GiB floor on the same hardware. Also: gather-pad (stops retired generations holding ~2.3 GiB), gather reuse (no 220–266 MiB alloc per call, fixes `free:0` OOM on concurrent long prefills) and a persisted cudagraph-reserve estimator. Released 2026-11-24.
`GFX906_FA_PREALLOC_GATHER` · `GFX906_FA_RETIRED_STRICT=1` (second retired generation becomes fatal — developer only, leave unset) · read `KV tokens:` at boot for the real figure, the floor applies only on the first boot of a new config

### Disaggregated prefill/decode (Mooncake)
Prefill and decode on separate ranks, KV handed off over Mooncake with an L1 DRAM / L2 SSD store, including the multi-connector Prometheus patch. This is the shipped production topology.
No env — topology lives in `compose.yml` + `disagg/env/*.env`

### QSA / PLE and model onboarding
qwen4_exp (PLE n-gram host table), minimax m3, kimi k3, gemma, qwen3.5/dflash speculators, mamba/GDN fixes.
`VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1` (escape hatch)

### Spec decode and sampling
MTP k=3 speculative decode, sort-free small-k sampler.
`VLLM_GFX906_SORT_FREE_SMALL_K=0` opts out of the sampler path

### Loader
Passes the real live row count (`Mact`) so kernels never write past `out[]`. Automatic, no env.

### Build
gfx906 extension build via hipcc, ROCm 7.14 pins. All three kernels (w4a8_lanecol, dot4_serve, w4a8_pg) compile from the fork's own sources — no prebuilt binaries.
`docker build -f images/v31-dflash/Dockerfile.kernels --build-arg BASE=v31-dflash:1.44-w4a8pg-mactfix -t <tag> .`

### Tests, bench, docs
Regression gates, bench harness, and the devlog record under `docs/gfx906/`. Not part of the installed package.

---

## Work in progress

Nothing in this section is in the released image unless stated.

- **CAR (custom all-reduce)** — rework of the all-reduce path over PCIe; first collective returns wrong data with rc=0, world-size refactor stalls. `VLLM_MI50_CAR=1` aborts on this host; production runs RCCL.
- **W8A8 on the CAR config** — `DOT4=col` crashes the 27B at first forward (open A1/A2); end-to-end gain measured ~0%; the MoE dot4 port (w13 kernel) is not built.
- **`turboquant_k8v4` preset** — the fork's own preset still fails at init (lanes R1–R3). The packed slots it would produce are shipped through `GFX906_FA_KV_SLOT=k8v4` instead.
- **`k8v8` (q8 V)** — measured NO-GO, slower at 8k–28k context.
- **Per-layer KV precision (P-KVQ)** — not built.
- **W8A8 TP2 split kernels** — greenfield lane for a faster PP GEMM and TG GEMV. The GEMV half landed (`b34800f2bd`, present in `dot4_serve.so` as `dot4_gemv_template_id`); the PP GEMM does not exist yet.
- **W2A8 Flash-Next (sub-4bit)** — no code. Blocked on the loader (this image accepts GPTQ 4/8-bit symmetric only) and on a BF16/FP8 source.
- **W4A8-27B SmoothQuant** — model-build pipeline only (llm-compressor SmoothQuant -> GPTQModel GPTQ gs128); no repo code.
- **PFlash (speculative prefill)** — design complete, prototype not started.
- **W4A4 dense** — not started. The rate probe (P3a/P3b) is still open in `docs/gfx906/DEAD-ENDS.md`; nothing may be built before it.
- **Split ops layer** — `split_supervisor.sh`, the boot gate and rollback `deploy.sh`, proxy health endpoints. Lives in `p2p-tools` / `car-tools` under `patch-stage`, not in this repo.
- **Host stack / GPU tuning** — VBIOS, clocks, PCIe P2P, kernel rebuilds. Host-side; no repo code.
- **Image tags 1.40 / 1.41** — mc0314-family tags that were never separately documented; 1.42 is canonical.

## Notes

- **PII** — `nick413@gmail.com` in `csrc/gfx906_fa/*` is an upstream copyright line, kept deliberately. All other home paths and hostnames are scrubbed.
