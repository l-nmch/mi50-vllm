# dot4 kernels (W8A8 int8 GEMM + GEMV, single canonical tiled layout)

`dot4_serve.cu` — GEMM (`dot4_gemm_44/84/48/88`, `_pg` family) and `act_quant`.
`dot4_gemv.cu` — decode GEMV, lane-per-column (`dot4_gemv_lc<M,W>`), M ≤ 8.
`dot4_gemv_lanecol.cu` — the pre-October reference copy of the lane-per-column design.

Both are compiled into `/usr/local/lib/dot4_serve.so`; the seam is
`vllm/model_executor/kernels/linear/mixed_precision/exllama.py` (`vllm_dot4::apply`), which routes
`x.shape[0] <= DOT4_GEMV_MAX_M` (8) to `dot4_gemv` and everything else to the GEMM.

## Current dispatch (2026-11-18)

```
M <= 1                -> <1,8>   slab
M <= 2                -> <2,8>   slab
M <= 4 && N >= 4096   -> <4,8>   INTERLEAVED K
M <= 4 && N <  4096   -> <4,8>   slab          (TP4 qkv: N=2048, interleave measured 0.83x there)
M >  4                -> <8,8>   slab
```
Bit-exact vs the previous dispatch (48/48 cells, 6 shapes × M=1..8). `dot4_gemv_template_id(M,N)` is
exported for the CI/boot assertion. Measured: 1.02–1.24× per op at M=2/3/4; 0 at M=1/M=8.

## Build

```
hipcc -O3 --offload-arch=gfx906 --shared -fPIC dot4_serve.cu dot4_gemv.cu -o /usr/local/lib/dot4_serve.so
nm -D /usr/local/lib/dot4_serve.so | grep dot4_gemv_lc     # 8 slab templates + dot4_gemv_lc_il<4, 8>
```

## Shipping as an image tag

`Dockerfile.kernel-overlay` rebuilds only the `.so` on top of a prod tag (~10 s). Recipe and rollback are in
the file's header. The deployed tag produced this way on 2026-11-18 was `v31-dflash:1.43-dot4v12`.
