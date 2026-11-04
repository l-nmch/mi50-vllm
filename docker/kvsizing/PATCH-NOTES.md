# gfx906 KV sizing — measured, not assumed

Image: `v31-dflash:1.39-kv-native4` (launcher default as of 2026-11-04).
Base: `v31-dflash:1.39-kv-multikv` (q4 packed KV + Multikv + Mooncake). This overlay changes exactly one
file: `vllm/v1/worker/gpu_worker.py`.

## What was wrong

The fork's `#16.3` physical sizer (`determine_available_memory`) contained two hard-coded reservations that
upstream does not have:

| term | fork (before) | upstream | consequence |
|---|---|---|---|
| CUDA-graph capture | **3.0 GiB constant** | `profile_cudagraph_memory()` — *measured* | double-counted: subtracted on top of the full `gpu_memory_utilization` budget |
| GPTQ `temp_dq` scratch | **2.37 GiB** (vocab×hidden×2) | nothing | reserved for memory that is lazy and allocates out of the same slack |

Net: ~3.7 GiB per card withheld from the KV pool, which is why the same box that ran 791,970 tokens pinned
would only auto-size to **491,058**.

## What this overlay does

```python
_cudagraph_measured = int(getattr(self, "cudagraph_memory_estimate", 0))
if _cudagraph_measured > 0:
    _capture_default, _capture_source = _cudagraph_measured, "measured(profile_cudagraph_memory)"
else:
    _capture_default = int(getattr(self.init_snapshot, "total_memory", 0)
                            * max(0.0, 1.0 - float(self.cache_config.gpu_memory_utilization)))
    _capture_source = "util-margin fallback"
capture_reserve = int(os.environ.get("VLLM_GFX906_KV_CAPTURE_RESERVE_BYTES", str(_capture_default)))
quant_scratch   = int(os.environ.get("VLLM_GFX906_KV_QUANT_SCRATCH_BYTES", "0"))
logger.info("gfx906 KV provenance: capture_reserve=%d B (%s), quant_scratch=%d B, fa_reserve=%d B, "
            "platform=%d B, fragmentation=%d B", ...)
```

The provenance line exists because the previous code printed a `quant_scratch` value it never subtracted —
misleading evidence is worse than none.

## Verified result (no flag: `KVMEM=` / `KVMEM_D=` empty)

```
gfx906 KV provenance: capture_reserve=1717148057 B (util-margin fallback), quant_scratch=0 B,
                      fa_reserve=3288334336 B, platform=1073741824 B, fragmentation=536870912 B
P: 780,893 tokens (2.98x @262,144)     D: 808,585 tokens (3.08x)
```

Arithmetic closes: `31.98 − 15.65 weights − 3.0625 FA − 1.0 platform − 0.5 frag − 1.599 capture = 10.17 GiB`.

## Notes that matter

- `profile_cudagraph_memory()` returns **0 on this ROCm path**, so the util-margin fallback is what runs.
  The value it produces (1.599 GiB) matches the engine's own `Graph capturing finished … took 1.65 GiB`,
  i.e. the same quantity derived two ways.
- The **FA gather reserve (3.06 GiB at 4 seqs) is real and must stay.** A 153,552-token request drove VRAM
  from 28.14 → **31.66 GiB** (99% of the card) with no OOM; the gather allocates on demand for long-context
  decode. Removing it would trade a bigger pool for a crash.
- `sequences × context` is a fixed budget: 10 seqs claims 7.66 GiB of gather → ~5.6 GiB pool (~400k tokens);
  4 seqs claims 3.06 GiB → 10.17 GiB pool (780,893). Production runs 4.
- `KVMEM`/`KVMEM_D` are the **only** way to pin a pool. Empty = automatic. Do not reintroduce constants.

## Build

```bash
docker build -t v31-dflash:1.39-kv-native4 /srv/patch-stage/ship/docker/kvsizing
```
