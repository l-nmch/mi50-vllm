# mi50-vllm

Special thanks to [@KIntegrated](https://github.com/KIntegrated/vllm-gfx906-mobydick),
[@mobydick](https://github.com/ai-infos/vllm-gfx906-mobydick),
[@cassettesgoboom](https://github.com/cassettesgoboom/gfx906-fa-vllm),
[@curvedinf](https://github.com/curvedinf/int8-vllm) (the int8-vllm),
[@leapdragon](https://github.com/leapdragon/vllm-rdna2-qwen),
[@nlzy](https://github.com/nlzy/vllm-gfx906)  and I'm sure I've missed some of you, plus everyone in the
[gfx906-discord](https://discord.gg/VSqu8gXq2) and [gfx906-hub](https://github.com/hermesbradgharrison/gfx906-hub).

This fork of vLLM is optimised specifically for **GPTQ GS128 "W4" and "W8" dense models**, and for W4A8 MoE.
You will not see improvements with any other format.

## What's in it

- **INT8 / INT4 KV cache** — K at 16 or 8 bit, V at 16 / 8 / 4 bit, read through the vendored gfx906
  FlashAttention backend. `k8v4` packs a KV cell from 1024 B down to 416 B (2.46x), which is what lets
  262k context fit on these cards.
- **Qwen 3.6 DFlash2** speculative decode.
- **PLE CPU offload** — the quantised n-gram table lives in host memory (~32 GiB RSS, ~0.2 GiB on
  the card) instead of VRAM. The table is not in the checkpoint, so a separately quantised table
  directory has to be provided alongside it. The offload process is vendored from
  [leapdragon/vllm-rdna2-qwen](https://github.com/leapdragon/vllm-rdna2-qwen) at `160184aa` (Apache-2.0).
- **Mooncake disaggregated serving** — prefill and decode split across ranks, KV handed over Mooncake with an
  L1 DRAM / L2 SSD cache. On a cache hit this cuts prompt processing heavily (measured ~14x on PCIe 3.0 versus a
  cold prefill of the same context).
- **KV spilling to RAM and disk** — context lives well beyond VRAM. My own box runs TP2 prefill + TP2 decode
  with 48 GB of DDR3 and an array of 7 SATA drives, for **~1.4 TB of usable context**. That figure is RAM plus
  storage, not GPU memory.

The custom kernels are for W4 / W8A8 GPTQ GS128 **only**. (W4 uses 8-bit activations.)

Nothing above needs enabling: the policy layer reads the checkpoint's quant format and turns the matching
kernels on. `FORK-CHANGES.md` carries the switch that turns each one back off.

## Requirements

PCIe P2P between the cards has to work. The preflight gate is mandatory and the boot refuses without it.


## Getting started

Build one image from a clean clone — one command, no `--build-arg`:

```bash
docker build -f images/v31-dflash/Dockerfile.kernels -t mi50-vllm:2.1.0 .
```

The recipe is a single stage on the published base (`hermesbradgharrison/mi50-vllm:2.0.0`). Every fork
file it installs is asserted at build time — line counts plus the marker strings for the QSA top-k
guard, the chunked WNA16 repack, the KV sizing print and the CAR seam — so a base that would silently
ship an older copy fails the **build** instead of the boot. That failure mode is real: it shipped once
and died with `torch.OutOfMemoryError` inside the FA gather on a 159k-token prompt.

Regular serving will automatically use custom kernels if model is correct, logs will clearly state any issues you may run into while attempting to use the forks custom flags.

To use split PP/TG serving, point your agent at [`disagg/AGENTS.md`](disagg/AGENTS.md)  it covers setup, boot, the verification checks that actually mean something, and the traps that cost real time.

> The proxy is a stripped-down version of my development suite. You may hit issues with it.
> (feel free to let me know)

## Everything added to the fork

[`FORK-CHANGES.md`](FORK-CHANGES.md) lists every addition with its environment variables — and, for
everything that is on by default, the value that turns it off. Shipped and work-in-progress are kept
apart.

## Benchmarks

TP4, Qwen3.8-27B W8A8 GS128, DFlash2 NS7, 262144 ctx, temp 0, median of 5 with 2 warmups discarded:

![Decode and prefill](docs/gfx906/charts/rc2-tg-pp-20261128.png)

| | C1 / 1k | C8 / 8k | C16 / 32k | 128k |
|---|---|---|---|---|
| **Decode (tok/s, aggregate)** | 123.1 | 226.5 | 274.6 | — |
| **Prefill (tok/s)** | 668.5 | 609.6 | 545.1 | 445.9 |

Measured on **TP4 single-engine**. The disaggregated split is not characterised in these numbers — expect a
different shape, including no speculative decode on the split path.

## Example launch commands

### Single engine, TP4 — W8A8 27B

```bash
docker run -d --name mi50-tp4 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc host --network host \
  -v /path/to/models:/models:ro \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  hermesbradgharrison/mi50-vllm:2.1.0 vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    --served-model-name qwen27b \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 16 --max-num-batched-tokens 4095 \
    --gpu-memory-utilization 0.92 --trust-remote-code \
    --host 0.0.0.0 --port 8500 \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_capture_sizes":[128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1]}' \
    --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}'
```

That is the whole command. The fork's kernels and the policy layer pick themselves from the
checkpoint's quant format — there is no flag to add for dot4, the single weight layout, or the
profile-time graph estimate, and [`FORK-CHANGES.md`](FORK-CHANGES.md) is where you go to turn any of
them *off*.

Notes on that command:

- `--compilation-config` may be omitted entirely: with the graph estimate on (the default) vLLM
  generates the capture sizes from `--max-num-seqs`, so keep `--max-num-seqs` at or above the largest
  batch you actually serve, or the bigger batches run without graphs.
- Drop `--speculative-config` (and the DFlash2 model) if you are not running a drafter.
- Drop `--enable-prefix-caching` for prefill benchmarking — a cache-enabled server will not measure prefill.
- `KV tokens:` in the boot log is the number that matters; read it there rather than comparing to anyone else's.

### Single engine, TP4 — Flash-Next W4A8 MoE, PLE table in host memory

This is the exact configuration booted and measured on 2026-12-03: PLE registered on all four ranks,
**497,247 tokens** of KV (1.90x at 262k), zero faults.

```bash
docker run -d --name mi50-flashnext \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add 993 \
  --shm-size=32g --network host \
  --cap-add=SYS_NICE --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  -v /path/to/models/Qwen3.8-Flash-Next-W4A8-ple-int4:/models/Qwen3.8-Flash-Next-W4A8-ple-int4:ro \
  -v /path/to/models/ple-quant-ours:/ple:ro \
  -v /path/to/cache/vllm:/root/.cache/vllm \
  -v /path/to/cache/triton:/root/.triton/cache \
  -v /path/to/cache/inductor:/root/.cache/torchinductor \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e VLLM_MTP_DENSE=1 \
  -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 \
  -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 \
  -e PLE_OFFLOAD_ANON=0 \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e VLLM_MI50_CAR=1 \
  -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_carflags$(date +%s) \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  -e VLLM_GFX906_BANNER=1 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  hermesbradgharrison/mi50-vllm:2.1.0 \
  vllm serve /models/Qwen3.8-Flash-Next-W4A8-ple-int4 \
    --served-model-name local-flashnext \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.93 --trust-remote-code \
    --host 0.0.0.0 --port 8000 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}'
```

Notes on that command:

- `/ple` must contain `ples_int4` — the table is not in the checkpoint. Startup spends several minutes
  pre-warming it into page cache, which is why the readiness timeout is 3600 and not 600.
- `PLE_OFFLOAD_ANON=0` is the mode to use: file-backed, so the kernel can evict table pages under
  pressure. `1` keeps them anonymous — faster to fault in, impossible to reclaim, and it will push the
  box into swap.
- `VLLM_MI50_CAR=1` is optional and experimental. Drop the four CAR envs and the seam falls back to
  stock custom all-reduce with no other change. See [`FORK-CHANGES.md`](FORK-CHANGES.md).
- `--max-num-batched-tokens 512` is deliberate here; this model's MoE path does not want large batches.
- The `KV cache size:` line in the boot log is the number to read. On this config it reports 497,247 tokens.

## Models tested

**W8A8 dense**
- https://huggingface.co/curvedinf/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
- https://huggingface.co/curvedinf/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR

**W4A8 MoE**
- https://huggingface.co/bradharrison/Qwen3.8-Flash-Next-W4A8-INT4-PLE — **testing only.** The quant may degrade at longer context, so I don't recommend it for anything beyond testing — I'm making a new quant. The int4 PLE table is not in the checkpoint; point `VLLM_PLE_QUANT_DIR` at a separate table directory.

**W4A8 dense**
- https://huggingface.co/bradharrison/Qwen3.8-27B-W4A8-GPTQ-GS128

## Status

Apache-2.0, following upstream vLLM and Qwen3.8-27B.

This repo is a **snapshot of the vLLM line**: I'm porting the work to SGLang, and this tree will be archived
when that lands.
