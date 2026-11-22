# W4A8 lane-col GEMV — sources, measured state, and the variants that failed

The W4A8 (`u4` weights × `int8` activations, gs128 offset-binary) decode path for Qwen3.8-27B on
gfx906 / MI50. Shipped as `/usr/local/lib/w4a8_lanecol.so` in `v31-dflash:1.44-w4a8pg`.

**This directory is the version-controlled home for the GEMV kernel.** Until 2026-11-22 the source
existed only at `/srv/patch-stage/w4a8/w4a8_lanecol_lib.cu` on `localhost`.

## Build

```bash
docker run --rm -v $PWD:/w 0.31-mi50-int8-ship2:latest bash -c \
  'cd /w && hipcc -O3 --offload-arch=gfx906 -shared -fPIC \
     -o w4a8_lanecol.so w4a8_lanecol_lib.cu'
```

The runtime images carry **no hipcc**; only the build image does. `dot4_serve.so` also supplies
`dot4_act_quant_f16`, which this library's host wrappers call.

## Measured state (2026-11-22, GPU 2, anchors 11.02–11.06 TFLOPS / 774–775 GB/s)

`w4a8_gemv_{1,2,4,8}` vs `dot4_w4a8_pg` (the staging GEMM), six production shapes:

| M | vs W8A8 `dot4_gemv` | vs `pg_44` | note |
|---|---|---|---|
| 1–4 | **1.56 / 1.70 / 1.41×** | — | 84–86 % of the 775 GB/s wall at M=2–4 |
| 8 | **1.01×** (parity) | — | 405→ down from 663 GB/s at M=4 |
| 9–16 | — | **2.90–2.99×** via 2-pass `gemv<8>` | bit-exact |
| 17–32 | — | **1.40–1.60×** via 4-pass `gemv<8>` | bit-exact |
| 48 | — | 1.13× | marginal |
| 64+ | — | **0.91–0.78×** (pg_44 wins) | crossover ≈ M=32–48 |

At M=8 the kernel is at ~24.5 % of the sdot4 peak **and** ~52 % of the memory wall — neither saturated.

## `w4a8_lanecol_multipass.py` — the loader patch that ships the M=9..32 win

A drop-in replacement for
`vllm/model_executor/kernels/linear/mixed_precision/w4a8_lanecol.py`. Routes M ≤ 32 through
`ceil(M/8)` passes of the **existing** `gemv<8>` with row offsets instead of the tile-starved
`pg_44`. `max|diff| = 0.000000` against `pg_44` at every M. Env-revertible:
`VLLM_W4A8_MULTIPASS=0`, cap `VLLM_W4A8_MULTIPASS_MAX_M` (default 32).

**Install in BOTH paths** — the overlay silently wins:
- `/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mixed_precision/w4a8_lanecol.py`
- `/opt/gfx906-overlays/w4a8_lanecol.py`

## Variants kept on purpose — do not ship either

| file | what | verdict |
|---|---|---|
| `w4a8_lanecol_lib_split_acc_REJECTED.cu` | 2-way accumulator split (`acc[m][2]`, two independent `sdot4` chains summed in the epilogue) | **Built and measured: BIT-EXACT, ZERO speedup** (1.00× at M=1/2/4/8, all six shapes). Falsifies the "32-deep serial chain is the limiter" hypothesis. Costs VGPRs for nothing. |
| `w4a8_lanecol_lib_u8_UNMEASURED.cu` | 2 groups in flight (8 `uint4` loads staged before the first group's epilogue) to stop the pipeline draining at each G128 boundary | **Built (`BUILD_EXIT=0`) but never measured.** `.so` is 563 464 B vs 379 736 shipped — a +48 % jump that looks like register spilling, the same failure that made `<8,8>` 139 ms. Treat as probably-bad until the bit-exact + timing test runs. |

## `tools/` — the harnesses

- `bench_mband.py` — the M-band map (GEMV M=1..8 vs pg_44 M=9..64) on the six production shapes. Gates
  on the anchors first.
- `bench_multipass.py` — kernel-only cross-check of the multi-pass idea.
- `test_multipass_loader.py` — correctness gate for the loader patch: runs both routes on identical
  inputs and diffs them (must be 0.000000), then times both.
- `test_split_acc.py` — old `.so` vs new `.so` side by side; produces the bit-exactness column.

All four must be run with the box quiet; they fail loudly if the anchors miss (fp16 4096³ ≥ 10 TFLOPS,
1 GiB copy ≥ 700 GB/s).

## Open, in priority order

1. **The M=4→8 collapse** (663 → 405 GB/s) is unfixed and every multi-pass leg inherits it. ILP is ruled
   out by the rejected split, so the lever is the feed: one G128 group is exactly 4 `uint4` = a single
   U=4 iteration, so the memory pipeline restarts every 4 loads. The U=8 attempt targets this.
2. **`M=16` template bug** — `W=10` only divides `K/16` for K=5120; it faults on 3072/4096/6144/8192/8704/
   17408, which is why `W4A8_GEMV_MAX_M` is pinned to 8. Fixing it (a `pick_W` with the LDS cap
   `W*M*64*4 ≤ 16–32 KiB`) would unblock `nspec=15` (+55 % measured on this drafter family).
3. **M=33..64** still runs `pg_44` at 3–7 % of ceiling; a small-M tile GEMM is the medium-term answer.
