# mi50-workbench — CAR library + benchmark harness

The pieces of the MI50 project that are neither the vLLM fork nor the launchers. **Gitea is the source of
truth for this project** (the Obsidian wiki excepted — it is backed up separately by design).

## What owns what

| repo | owns | must never contain |
|---|---|---|
| `bradgharrison/mi50-vllm` | the vLLM fork sources, `Dockerfile.kv` / `Dockerfile.kv2`, `docker/multikv/`, the prebuilt kernel `.so`, `BUILD-DOCKER.md` | model weights |
| `bradgharrison/p2p-tools` | launchers (`llama_swap_split*.sh`), the P/D proxy, `split.env`, the Mooncake stack commands, runbook | image sources |
| `bradgharrison/llama-swap` | prod model map (`config.yaml`) | code |
| `bradgharrison/mi50-vllm` → `workbench/` (this dir) | **CAR** library + sources, **car-tools**, **bench** harness | benchmark *results* (see below) |
| Obsidian `llm-wiki` | knowledge, decisions, measurements | — (separate backup) |

## `car/` — custom all-reduce (CAR)

| file | what |
|---|---|
| `libcar3.c` | source of the CAR all-reduce library that ships in the images at `/opt/car/libcar3.so` |
| `libcar3.so` | the built library (47,536 B) — committed because the images reference it by path |
| `car_allreduce.py`, `car_decode_bench.py` | python bindings + decode benchmark |
| `uva_probe.c`, `p1b_pinned_capture.py` | probes for the unified/pinned-memory path |
| `vllm_car_seam.py`, `patch_env_allow.py`, `patch_policy_push.py` | integration/patch helpers |
| `Dockerfile.caps`, `Dockerfile.envallow` | capability/env variants used while proving CAR |
| `car_flashnext.sh`, `ple_swap_all.txt`, `amd_ple_layer.py.orig` | reference copies used during the CAR work |

**Status of CAR on this box:** implemented and shipped, but **not enabled in prod** — `VLLM_MI50_CAR=1`
aborts inside the container because `amdsmi` returns 0 handles and `is_fully_connected()` indexes an empty
list. Both engines currently run RCCL. See the wiki (`mi50-turboquant` → CAR plan) for the five failure
modes and the fix (guard the amdsmi lookup in `platforms/rocm.py`).

Rebuild:
```
# inside a container that has hipcc + the ROCm headers
hipcc -O3 -shared -fPIC libcar3.c -o libcar3.so
```

## `car-tools/` — deploy/bench helpers

`deploy.sh`, `acceptance_boot.sh`, `arms_135.*.sh`, `pp_nocache.sh`, `diff_images.sh`, `recover_pp.py`, …
Small shell/python helpers used while swapping images, running acceptance boots, and diffing builds.

## `bench/` — the measurement harness

91 top-level scripts (`bench_gemm_tiles.py`, `check_dot4_dispatch.py`, `p2p_probe.py`, `gate.py`,
`wave*.sh`, `champ_ladder.sh`, …) — the harness that produced every number in the wiki.

**Results are deliberately NOT in git.** There are 350 run directories / 40 MB of logs under
`bench/results/<UTC>_<tag>/`, and the binding rule for a benchmark run is that each directory contains
`cmd.txt`, `env.txt`, `run.log`, `README.md`. They live on localhost's NVMe and ride the NAS backup.
If a specific result needs to be permanent, summarise it into the wiki rather than committing the raw logs.

## Conventions

- Commit *sources* and *harnesses*; keep binaries out except where an image references them by path
  (`libcar3.so`, `_gfx906_fa_C*.so`) — those carry a recorded sha256 in their repo's build doc.
- Never commit model weights or the PLE int4 table (70 GiB + 30 GiB).
- Every image must be rebuildable from `mi50-vllm` alone; every runtime launcher from `p2p-tools` alone.
