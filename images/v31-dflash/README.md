# Building the image

```bash
docker build -f images/v31-dflash/Dockerfile.kernels -t mi50-vllm:2.1.0 .
```

Package the tree on top of the published base image. Two layers, no `--build-arg`, a couple of minutes.

## What it does

Compiles the three gfx906 kernels with `hipcc --offload-arch=gfx906` (`w4a8_lanecol`, `dot4_serve`,
`w4a8_pg`), then installs the fork's Python sources over the package: the FlashAttention backend, the
worker and argument handling, the three `qwen4_exp` QSA files, the WNA16 MoE oracle, the
communicator with its CAR seam, and the W4A8 loader.

`/opt/gfx906-overlays/w4a8_lanecol.py` is refreshed from the installed copy and compared to it, because
the runtime reads the overlay and the two must not drift.

## How to rebuild the kernels only

```bash
hipcc -O3 --offload-arch=gfx906 --shared -fPIC bench/w4a8_lanecol/w4a8_lanecol_lib.cu -o w4a8_lanecol.so
```

## Lineage

The retired `v31-dflash` chain (1.31 → 1.38-kv → 1.39-kv → 1.39-kv-multikv → 1.42-mc0314), the overlay
files it used and their hashes are documented in the wiki under
`projects/ai-dev/mi50-vllm/disagg-release/BUILD-HISTORY`.
