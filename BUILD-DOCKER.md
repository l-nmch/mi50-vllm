# PROJECT FOCUS (2026-11-03) — HISTORICAL, see the banner

> **This page is the build lineage, not the build.** It records how the `v31-dflash:*` chain was
> assembled in Oct–Nov 2026. The shipped recipe is now **`images/v31-dflash/Dockerfile.kernels`** —
> one stage on the published base, buildable from a clean clone with no `--build-arg` (see README
> → Getting started). Where this page says "currently running", read "running in November": prod is
> now `mi50-vllm:rc2`, and the Flash-Next W4A8 lane it calls dormant boots and serves.
> Kept because the layering and the kernel-provenance notes below are still how the tree got here.

**Production is the 27B on a split PP/TG topology with Mooncake** - TP2 prefill + TP2 decode, Mooncake as
both the KV handoff (HIP IPC, ~3.8 GB/s) and the L1/L2 cache (32 GB DRAM + 2 TB SATA). The Flash-Next W4A8
lane is dormant; do not switch prod back to it without an explicit instruction from Brad.
Gitea is the project source of truth (the Obsidian wiki excepted).

# Building the gfx906 serving images from this repo

Every image we run is a **thin overlay on one base image**. The base is published; everything above it is
built from files in this repo. Clone → build → push should reproduce prod without hunting for loose files.

```
hermesbradgharrison/vllm-gfx906:1.37        (published base — vLLM 0.31 fork, gfx906 kernels, CAR lib)
        │
        ├── Dockerfile.kv      → v31-dflash:1.38-kv        packed KV slot, PYTHON ONLY
        │
        └── Dockerfile.kv2     → v31-dflash:1.39-kv        packed KV + q8/q4 V gather (KERNEL)
                 │
                 └── docker/multikv/Dockerfile → v31-dflash:1.39-kv-multikv
                        relaxes vLLM MultiConnector's prom-metrics assert so
                        [MooncakeConnector (HIP transfer) + MooncakeStoreConnector (L1/L2)] can chain
                         │
                         └── Dockerfile.mc0314 → v31-dflash:1.42-mc0314   (currently running)
                                prealloc-gather gpu_worker + gfx906_fa_backend, mooncake 0.3.14,
                                numactl, vendored p2p proxy files (docker/mc0314/)
```

## 1. Base (published, not built here)

```
docker pull hermesbradgharrison/vllm-gfx906:1.37
docker tag  hermesbradgharrison/vllm-gfx906:1.37 v31-dflash:1.37
```
Local id used for this lineage: `ce346cda6931`.

## 2. `v31-dflash:1.38-kv` — packed KV slot (Python only)

```
docker build -f Dockerfile.kv -t v31-dflash:1.38-kv .
```
Copies `vllm/gfx906_fa/kv_pack.py` + `gfx906_fa_backend.py`; `py_compile` gates the build.
Slot is opt-in at launch and OFF by default: `GFX906_FA_KV_SLOT=k16v16|k8v16|k8v8|k8v4` (legacy words `off|fp16|int8|q4` still accepted). Unset means `k16v16`, no packing.

## 3. `v31-dflash:1.39-kv` — adds the q8/q4 V gather kernel

```
docker build -f Dockerfile.kv2 -t v31-dflash:1.39-kv .
```
Adds `gfx906_fa_paged.py` **and** the prebuilt extension
`artifacts/_gfx906_fa_C.cpython-312-x86_64-linux-gnu.so` (22,623,512 B,
sha256 `56e53f291b2ebce08ef53ee0d36bfa78cbb8f837966323f181bbadb5d1f81b24`).

That `.so` is the only binary in the chain. It is committed deliberately (the root `.gitignore` has `*.so`,
so it is force-added) because a fresh clone must be able to build the image without a toolchain round-trip.
It is built from `csrc/gfx906_fa/` by the repo's own CMake target:

```
# setup.py defines   name="vllm._gfx906_fa_C"   (only when gfx906 is among the targets)
# In a BUILD image (not the runtime image): cmake + ninja + hipcc must exist.
python3 setup.py build_ext --cmake-target _gfx906_fa_C
# output: build/lib.linux-x86_64-cpython-312/vllm/_gfx906_fa_C*.so
```
In practice it was produced by replaying `ninja -t commands` inside a build container (hipify → 4 × clang++
→ link, ~2 min), because `cmake` is absent from the runtime image. If you rebuild it, refresh the sha256 in
this file and re-run the verification below.

## 4. `v31-dflash:1.39-kv-multikv` — the multi-connector patch

```
cd docker/multikv && ./build.sh
# equivalent, from the repo root (note the build CONTEXT is the subdirectory):
docker build -f docker/multikv/Dockerfile docker/multikv -t v31-dflash:1.39-kv-multikv
```
The context matters: the Dockerfile's `COPY multi_connector.patched.py` resolves relative to
`docker/multikv/`, not the repo root.
`docker/multikv/` contains:
- `Dockerfile` — `FROM v31-dflash:1.39-kv`, one file replaced
- `multi_connector.patched.py` — the replacement (`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`)
- `multi_connector.patch` — the same change as a readable diff
- `build.sh` — build + verify (`PATCH_PRESENT`, `py_compile`)

Why: upstream `MultiConnectorPromMetrics.observe()` asserts that **every** child connector exports
Prometheus metrics. `MooncakeConnector` does not (only `MooncakeStoreConnector` does), so a chained
deployment kills the engine core on its first request. The patch skips children without metrics.

## 5. `v31-dflash:1.42-mc0314` — the running image (2026-11-13)

```
docker build -f Dockerfile.mc0314 -t v31-dflash:1.42-mc0314 .
```

On top of `1.39-kv-multikv`: refreshes the six vllm files from the repo tree
(`gpu_worker.py` + `gfx906_fa_backend.py` carry the prealloc-gather work that was
previously image-only — git blobs `e5745223…` / `713bbec3…`),
`mooncake-transfer-engine-rocm==0.3.14` + `numactl`, and the two p2p-tools files
vendored in `docker/mc0314/` (`mooncake.json` → `/mc/mooncake.json`, `proxy.py` →
`/proxy.py`). A 31k-file manifest diff of the deployed image against 1.39-kv-multikv
shows this is the complete delta, so a fresh clone rebuilds the running image.

## 6. Verification (do this after any rebuild)

```bash
# boots and reports the right image
docker run --rm --entrypoint python3 v31-dflash:1.39-kv-multikv -c \
  "import vllm; print(vllm.__version__)"

# packed-slot codecs present
docker run --rm --entrypoint python3 v31-dflash:1.39-kv-multikv -c \
  "import vllm.gfx906_fa.kv_pack as k; print('kv_pack ok')"

# runtime: launch with GFX906_FA_KV_SLOT=k8v4 and confirm the engine reports ~800k KV tokens at TP2,
# then a cold + repeat request through the proxy (cold ~16 s, repeat ~2 s) — see the wiki page
# projects/mi50-turboquant for the exact numbers and the launcher flags.
```

## 7. What is NOT in this repo

| item | where it lives |
|---|---|
| model weights (W8A8 27B, 70 GiB) | `<MODELS_DIR>/…` on the box |
| PLE int4 table (30 GiB) | `<MODELS_DIR>/ple-quant-ours/ples_int4` |
| launchers + proxy (`llama_swap_split_multikv.sh`, `disagg_proxy_health.py`, `split.env`) | `nvme2/src/p2p-tools` (separate repo, Gitea `bradgharrison/p2p-tools`) — the two image-side p2p files are now vendored in `docker/mc0314/` |
| llama-swap config | `nvme2/repos/llama-swap` → Gitea `bradgharrison/llama-swap` |

## v1.45 — mi50-vllm:1.45 (2026-11-24, feat/disagg-release)

The first image whose gfx906 kernels are all built from this repo rather than copied in,
and the first under a repo-matching tag (`mi50-vllm:1.45`) instead of the `v31-dflash` chain.

```
docker build -f images/v31-dflash/Dockerfile.kernels \
  --build-arg BASE=v31-dflash:1.44-w4a8pg-mactfix \
  -t mi50-vllm:1.45 .
```

Builds from `bench/` with `hipcc -O3 --offload-arch=gfx906 --shared -fPIC`:
`w4a8_lanecol.so`, `dot4_serve.so`, `w4a8_pg.so`. Replaces a recipe that COPYed a
prebuilt `w4a8_pg.so` with no source of record.

The W4A8 loader is installed once and copied to both site-packages and
`/opt/gfx906-overlays` with a `cmp` + `Mact` assertion, so the two can never diverge.
Verified: 11.6 GB, all three kernels present, both loader copies identical with Mact,
both mooncake binaries in the image (so the store tier needs no second tag), and
`disagg/setup.sh --check` returns READY with 0 FAIL.
