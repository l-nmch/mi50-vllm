# Changes from stock vLLM (v0.31.0)

Fork of upstream vLLM, base tag `v0.31.0`, default branch `gfx906/v0.31.0-dot4`.
Delta vs stock (2026-11-13, re-counted against a fresh upstream clone):
152 files modified, 84 paths added (~440 files, incl. the `workbench/`,
`docs/gfx906/`, `bench/` trees), 8 removed (upstream issue templates).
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
  k16v16; legacy aliases off/fp16/int8/q4); V-side int8 build switch
  `GFX906_FA_INT8_KV_V=1` (OFF by default). Pending: `k8v8` (q8V) measured
  NO-GO (slower at 8k–28k ctx); V-side int8 work parked (lane A1);
  per-layer KV precision (P-KVQ) not built.
- **TurboQuant KV quant (ported to int8)** — we essentially ported
  TurboQuant to this card: gfx906 has no FP8, so K stays q8_0 (no K
  rotation — upstream rotates K only because FP8 E4M3 forced it) and the
  rotation/compression moves to V (int8 / q4). The in-tree `turboquant_*`
  attention backend + presets are that port; its output is the packed KV
  slots above (prod runs `k8v4`, 2.46x). SHIPPED. Pending: the fork's own
  `turboquant_k8v4` preset still fails at init (lane R1–R3).
- **CAR (custom all-reduce)** — rework of vLLM's built-in all-reduce path;
  our own all-reduce lib for TP over PCIe. WORK IN PROGRESS, incomplete.
  Opt-in `VLLM_MI50_CAR=1` (currently aborts on this host — prod runs RCCL).
- **MoE W4A16/WNA16 kernels** — gfx906 MoE expert GEMMs + M=1 decode path +
  load-time int4 of the first MoE layer. SHIPPED, default on.
  `VLLM_GFX906_QUANT_LAYER0_MOE=0` kills layer-0 quant.
- **W4A8 (w4a8_lanecol)** — W4A8 col-mode GEMV (int4 weights × int8
  activations), bit-exact, 1.56–1.70x vs the W8A8 kernel at M=1/2/4;
  decode-only, capped at M≤4 (MTP gemv_8/16 coredump); the GEMM does not
  exist. DORMANT — the Flash-Next W4A8 product is parked (2026-11-03) and
  its W2A8 consumer backlogged. `Dockerfile.13` copies `w4a8_lanecol.so`
  into the image.
- **MGK megakernel (0.8B → 27B)** — persistent decode-cycle megakernel
  (fused GDN conv+recurrent core, MLP int8 ops), env-gated and reversible.
  PARKED — no measured gain on the 27B rail (the apparent win was older
  model files, not the rail). `VLLM_GFX906_MGK_GDN` / `_MLP` / `_MODEL` /
  `_LIB` / `_PROFILE`.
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

## In the wiki, not on this branch (no code in this tree)

- **`bench/dot4_serve/dot4_gemv.cu` — TP-independent GEMV improvement (2026-11-18).** Two dispatch changes,
  both bit-exact (int32 accumulation is order-independent) and both measured on silicon (3 cards × 3 legs ×
  5 reps, prod held, rotated first-measured order):
  1. **M-specialised templates**: the old dispatch sent M=2 and M=4 into the `<8,W>` template, executing 6 / 4
     dead rows of dot4 work. `<2,W>` and `<4,W>` are now instantiated and selected by the smallest power of two.
     Measured 1.02–1.24× per op at M=2/3/4; **0.94–1.48 ms/step** (1.8–2.9 % of a 52 ms decode step).
  2. **Interleaved K at M in (2,4] and N >= 4096**: wave w walks chunks w, w+W, w+2W, … instead of a contiguous
     slab. Measured 6–12 % on gdn_out/o_proj/down at M=4 (TP2) and 3–24 % at TP4. **Guarded at N >= 4096**: TP4's
     qkv is N=2048 (32 blocks) where the interleaved order measured **0.83× — 17 % slower** — and the guard is
     inert for TP1/TP2 (smallest N = 4096).
  Correctness: **48/48 cells bit-exact** (6 shapes × M=1..8, covering the `Mact` clamp paths) on three cards;
  `dot4_gemv_template_id(M,N)` is exported so CI/boot can assert the dispatch table (a mis-routed M=8 would be a
  silent ~30 % regression that a numerical test cannot see). Source sha256 `eeb63842…`.
  NOT yet deployed: prod still runs the 2026-10-21 `.so`.
- **W8A8 TP2 split kernels (new lane `w8a8-tp2-split`, spun out 2026-11-15)** —
  greenfield: fastest-possible PP GEMM (prefill role, mid-M band) + TG GEMV
  (decode role, M≤8) for the `q27split` 27B; will replace the in-situ dot4
  col pair. Round-0 expert handoff filed; no kernels built yet.
- **Split ops layer (rock-plan T0/T1)** — `split_supervisor.sh`, the boot
  gate + rollback `deploy.sh`, proxy health/`/health/deep`/status fixes:
  live in `p2p-tools`/`car-tools` under `patch-stage`, not in this repo.
- **W2A8 Flash-Next (sub-4bit)** — no code yet; blocked on the loader (this
  image accepts GPTQ 4/8-bit sym only) and on the BF16/FP8 source.
- **W4A8-27B SmoothQuant goal** — the model-build pipeline (llm-compressor
  SmoothQuant → GPTQModel GPTQ gs128); no repo code.
- **PFlash (speculative prefill)** — design complete; prototype not started.
- **W4A4 dense** — no work done; the rate probe (P3a/P3b) is still OPEN in
  `docs/gfx906/DEAD-ENDS.md` — nothing may be built before it.
- **gpu-tuning / host-stack** — host-side (VBIOS/clocks, PCIe P2P, kernel
  rebuilds); no repo code.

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

## 2026-11-24 — disagg release train

Both quant paths work on load. No flag is needed to use either. To turn a path OFF, see the
flags under each change.

**KV auto-sizer** — derives every term (non-KV, cudagraph capture, FA workspace, store staging) and gives the rest to KV.
Roughly 30% more KV than the old fixed 4 GiB floor on the same hardware. The absolute count depends on your model and util settings -- read it from the `KV tokens:` line at boot rather than comparing to a number in this file.
_No env. The floor only applies on the first boot of a new config._

**FA gather-pad** — pads the gather K/V length to 32 + spec tokens; stops retired generations holding ~2.3 GiB.
_Env: `GFX906_FA_RETIRED_STRICT=1` makes a second retired generation fatal instead of a warning. Developer/diagnostic only — leave it unset in normal deployments._

**FA gather reuse** — reuses the preallocated gather buffer instead of allocating 220-266 MiB per call; fixes `free:0` OOM on concurrent long prefills.
_No env._

**W4A8 kernels** (GPTQ 4-bit g128, automatic on load) — `w4a8_col`: lane-col GEMV for m<=8, rows kernel 9..64, per-group GEMM above.
_`VLLM_W4A8_GEMV_MAX_M` (default 8) — the GEMV cutoff. `=0` disables the GEMV and rows paths._

**W8A8 kernels** (GPTQ INT8 g128, automatic on load) — `w8a8_col`: dot4 GEMM.
_`VLLM_GFX906_DOT4` (default `col`) — `=0` falls back to stock. W8A8 only._

**Both paths: column layout, single-copy weights.** Same default for W4A8 and W8A8.
_`VLLM_GFX906_WEIGHT_RESIDENCY` (default `single`) — `dual` splits weights across ranks._
_`VLLM_GFX906_SINGLE_LAYOUT` (default `1`) — `=0` is the same as `residency=dual`; applies to both paths._
_`VLLM_GFX906_QUANT_PATH` (default `auto`) — force `w4a8_col`, `w8a8_col` or `stock`._

**KV encoding (int8 keys / 4-bit values — `k8v4`)** — packs the KV cell to 784 B and is what makes the large pools possible (1.14M tokens on the W4A8 split). Our profiles set it; the code default is off.
_`GFX906_FA_KV_SLOT` — `k8v4` is the compose default (`compose.yml` line 138: `${GFX906_FA_KV_SLOT:-k8v4}`). **Unset = `k16v16`, no packing** (`kv_pack.py:74-84`)._
_Other values: `k8v16` (int8 K, fp16 V), `k8v8` (int8 K/V). Legacy words `off`, `fp16`, `int8`, `q4` are accepted as aliases._
_Invalid values raise `ValueError` at load, naming the valid set._

**Loader fix** — the loader passes the real live row count (`Mact`), so the kernel never writes past `out[]`. Automatic.
_No env._

**Kernels built from source** — `images/v31-dflash/Dockerfile.kernels` compiles all three from `bench/`.
_Build-time only._

**Hygiene** — 6 committed backup files removed.

### Release blockers this train does not fix

- **PII / infra names** — `nick413@gmail.com` in `csrc/gfx906_fa/*` is an upstream Copyright
  line (kept deliberately). All other home paths and hostnames are scrubbed.
- **`README.md`** still describes the 0.30.0 line; the base is v0.31.0.
