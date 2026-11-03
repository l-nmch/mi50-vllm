# 27B champ ladder — THE canonical serving benchmark

This directory holds the **only** benchmark we quote 27B serving numbers from. It reproduces the
recorded champ measurement exactly (originally `m8-integ/warm8_batch4095.sh`, 2026-10-11).

## What it measures

| rung | requests | tokens each | metric |
|---|---|---|---|
| C1 | 1 (x3 runs) | 256 | `256 / wall` per run |
| C8 | 8 parallel (x3 runs) | 256 | `2048 / wall` aggregate |
| C16 | 16 parallel (x1) | 256 | `4096 / wall` aggregate |

Wall clock is **total request time including prefill** — that is the convention the champ numbers
were recorded with. `--per-request-spec-decode-metrics detailed` is on, so each response carries
`metrics.speculative_decoding` (acceptance rate, mean acceptance length) and the script prints the
average per rung.

**Prompt (identical every rung):** `What is the derivative of f(x) = x^3 sin(x)? Show each step.`
with `(r{i})` / `(v{i})` suffixes at C8 / C16. Temperature 0. This prompt is part of the protocol —
it produces ~78 % draft acceptance; a generic code prompt gives ~32 % and is **not comparable**.

## Fixed configuration

```
image   vllm-gfx906:0.31.0-dot4-tiled-dlwin    (override IMAGE=)
env     VLLM_USE_V2_MODEL_RUNNER=1  FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
        VLLM_GFX906_DOT4=col  VLLM_GFX906_SINGLE_LAYOUT=1
        VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0  HIP_VISIBLE_DEVICES=0,1,2,3
args    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16
        --mamba-ssm-cache-dtype float32 --max-model-len 262144
        --max-num-seqs 16 --max-num-batched-tokens 4095
        --gpu-memory-utilization 0.92 --enable-prefix-caching
        --per-request-spec-decode-metrics detailed
        --compilation-config '{"cudagraph_capture_sizes":[128,...,1]}'
        --speculative-config '{"method":"dflash","model":"<DFlash2 int8 PTQR>",
                               "num_speculative_tokens":7,"kv_cache_dtype":"float16",
                               "attention_backend":"CUSTOM"}'
load    8 x 2000-token essay burn before any measurement
```

Clocks: idle mclk 350 / sclk 925; under load the box boosts to **mclk 1000 / sclk 1725** by itself —
no manual lock is needed on the current driver (verified 2026-10-18).

## Reproduced 2026-10-18 (exact)

| rung | recorded 2026-10-11 | reproduced |
|---|---|---|
| C1 | 125.3 / 116.9 / 122.6 | 123.1 / 123.3 / 120.4 |
| C8 | 179.4 / 180.9 / 212.8 | 179.4 / 180.3 / 217.0 |
| C16 | 261.7 | 260.5 |
| acceptance | 78.6 / 79.8 / 83.1 % | 79.4 / 80.7 / 81.6 % |

The quoted "180 tok/s champ" is the **C8 rung**, not single-stream. C1 is ~120-125.

## Recorded champ numbers (2026-10-11, same protocol)

| rung | champ |
|---|---|
| C1 | **98–100 tok/s** |
| C8 | **215–218 agg** |
| C16 | **230–231 agg** |
| acceptance | 78.6 % / MAL 6.51 (C1) |

Anything quoted as "the champ" must be one of these rungs, measured with this script.

## Usage

```bash
# champ image, default name/port
/srv/patch-stage/bench/champ_ladder.sh

# an improved image / same image + extra env (e.g. the GDN kernel)
IMAGE=vllm-gfx906:0.31.0-dot4-ptqr-mc \
EXTRA_ENV="-e VLLM_GFX906_MGK_GDN=1 -e VLLM_GFX906_MGK_LIB=/usr/local/lib/libmgk_serve.so" \
MOUNTS="-v /srv/patch-stage/v031-merge-recon/wt/vllm/gfx906_mgk:/tmp/x:ro" \
served_name=my-arm /srv/patch-stage/bench/champ_ladder.sh my-arm 8502

# bench an already-running server (no boot/burn)
SKIP_BOOT=1 /srv/patch-stage/bench/champ_ladder.sh <served-name> <port>
```

Artifacts (per-request JSONs, `run.log`, acceptance summary) land in
`/srv/patch-stage/bench/results/<UTC timestamp>/`.

## Rules

- **Never** compare a number from a different prompt, different token count, or streaming-TG
  protocol against these rungs. Different protocol = different number, and we have burned days on
  that mistake.
- One variable per boot. Env/flag A/B = two boots.
- Report acceptance alongside throughput; a TG delta with a big acceptance delta is a content
  difference, not a speed difference.
