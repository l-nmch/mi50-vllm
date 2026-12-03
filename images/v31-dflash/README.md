# Building the image

One recipe: `Dockerfile.kernels`. Single stage on the published base, builds from a clean clone, no
`--build-arg`:

```bash
docker build -f images/v31-dflash/Dockerfile.kernels -t mi50-vllm:2.1.0 .
```

## What it does

`FROM hermesbradgharrison/mi50-vllm:2.0.0`, `COPY . /src`, then one `RUN` that:

- compiles the three kernels with `hipcc -O3 --offload-arch=gfx906` and installs them to
  `/usr/local/lib`: `w4a8_lanecol.so`, `dot4_serve.so`, `w4a8_pg.so`
- installs the fork's Python sources over the package — `gfx906_fa_backend.py`, `gfx906_fa_paged.py`,
  `gpu_worker.py`, `arg_utils.py`, `envs.py`, the three `qwen4_exp/amd` QSA files, `int_wna16.py`,
  `cuda_communicator.py` + `vllm_car_seam.py`, and `w4a8_lanecol.py`
- refreshes `/opt/gfx906-overlays/w4a8_lanecol.py` from the installed copy and `cmp`s the two. The
  overlay wins at runtime, so a stale overlay is the bug this step exists to prevent — it cost the
  2026-11-20 "14.91 GiB / no-telemetry" boots
- asserts line counts and marker strings on every file it installs, so a base carrying an older copy
  fails the **build** rather than the boot. That failure is not hypothetical: it shipped once and died
  with `torch.OutOfMemoryError` inside the FA gather on a 159k-token prompt

## Why one stage

The overlay2 mount chain caps near 128 layers and the published base already carries 121. A staging
stage inherits that count and dies at its 9th `COPY` (`failed to prepare … max depth exceeded`,
measured 2026-12-02). One stage, one `COPY`, one `RUN` costs 2 layers — 123 total — and builds
straight from the published base.

## Lineage

The retired `v31-dflash` chain (1.31 → 1.38-kv → 1.39-kv → 1.39-kv-multikv → 1.42-mc0314), the nine
overlay files it COPYed, and their SHA-256s are documented in the wiki under
`projects/ai-dev/mi50-vllm/disagg-release/BUILD-HISTORY`. The files themselves remain in git history;
this directory keeps only what builds today.
