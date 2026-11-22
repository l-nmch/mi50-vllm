# v31-dflash image lineage — build recipes and the overlay sources

The serving images carry hand-patched vLLM files. Until 2026-11-22 **none of this was in version
control**: the recipes and all nine overlay files lived only in `/srv/patch-stage/` on
`localhost`, a directory that is not a git repo. They are committed here because a rebuilt image was
otherwise unreproducible.

## Lineage

```
v31-dflash:1.31            Dockerfile.base-1.31        nine patched vLLM files + /opt/gfx906-overlays copy
        │
        ▼
v31-dflash:1.43-dot4v12    (built in the p2p-tools / benchmark flow; dot4 W8A8 kernels)
        │
        ▼
v31-dflash:1.44-w4a8pg     Dockerfile.w4a8pg           + w4a8_pg.so and the W4A8 GEMV loader
        │                                              = the image prod runs today
        ▼
v31-dflash:1.44-testkit    (same + py-spy/perfetto/gdb/strace in /opt/testkit)
```

## ⚠ The dual-path rule that has cost several boots

The fork keeps **two copies** of several patched modules — the live one under
`dist-packages/`, and a provenance copy under `/opt/gfx906-overlays/`. **The runtime prefers the
overlay.** Patch both or the overlay silently wins:

- `w4a8_lanecol.py` → `.../kernels/linear/mixed_precision/` **and** `/opt/gfx906-overlays/`
- `transformers_configuration_utils.py` → `.../transformers/configuration_utils.py` **and** the overlay
- `ple_layer.py`, `int_wna16.py`, `mtp.py`, `indexer_qsa.py`, `qsa.py`, `ops_qsa.py` — same pattern

This is the root cause of the 2026-11-20 "14.91 GiB / no-telemetry" boots: the patch was verified
inside the image, the overlay had not been updated, and the overlay won.

`overlays/MANIFEST.txt` is the md5 manifest of those eight files as baked at 1.31 — keep it in step.

## What is baked and where each source lives

| baked artefact | size | source of record |
|---|---|---|
| `/usr/local/lib/w4a8_lanecol.so` | 280 472 B | `bench/w4a8_lanecol/w4a8_lanecol_lib.cu` |
| `/usr/local/lib/w4a8_pg.so` | 75 552 B | `bench/w4a8_pg/dot4_w4a8_pg.cu` |
| `/usr/local/lib/dot4_serve.so` | 240 344 B | `bench/dot4_serve/dot4_serve.cu` |
| `/usr/local/lib/libmgk_serve.so` | 118 480 B | `rail/gfx906_mgk` in the build context (see `Dockerfile.…gptq`) |
| `/usr/local/lib/libasio.so` | 1 814 752 B | vendored ASIO — third party, no local source |
| `.../w4a8_lanecol.py` | 20 119 B | `vllm/model_executor/kernels/linear/mixed_precision/w4a8_lanecol.py` |
| `overlays/*.py` (8) | — | `images/v31-dflash/overlays/` (this directory) |

The kernel `.so`s are **built, not committed** — the build image is
`0.31-mi50-int8-ship2:latest` (the runtime images carry no hipcc):

```bash
hipcc -O3 --offload-arch=gfx906 -shared -fPIC -o w4a8_lanecol.so w4a8_lanecol_lib.cu
```

## Runtime mounts shadow the image

`prod.compose.yml` bind-mounts several patch files over their in-image copies, so the **running**
code can differ from the image:

- `patches/gfx906_fa_backend.py`, `patches/gfx906_fa_paged.py`
- `patches/qwen3_dflash.py`
- `patches/gpu_worker.py`

Those are tracked in `bradgharrison/p2p-tools` (`patches/`), not here. When debugging which code
actually ran, check the mount list before the image contents.

## Note on `overlays/w4a8_lanecol.py`

That copy is the **1.31-era** loader (12 706 B). The W4A8 image layer replaces it with the current
20 KB version. Both are committed here so the lineage is readable; neither is my patched
multi-pass variant (that lives at `bench/w4a8_lanecol/w4a8_lanecol_multipass.py`).
