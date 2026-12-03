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

## Example launch — single engine, TP4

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

## Models tested

**W8A8 dense**
- https://huggingface.co/curvedinf/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
- https://huggingface.co/curvedinf/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR

**W4A8 MoE**
- https://huggingface.co/bradharrison/Qwen3.8-Flash-Next-W4A8-INT4-PLE — Flash-Next W4A8 body with an int4 PLE table. Boots and serves TP4 at 262k on the current image (PLE registered 4/4, table host-resident). The table is **not** in the checkpoint, so it needs a separately quantised table directory via `VLLM_PLE_QUANT_DIR`.

**W4A8 dense**
- https://huggingface.co/bradharrison/Qwen3.8-27B-W4A8-GPTQ-GS128

## Status

Apache-2.0, following upstream vLLM and Qwen3.8-27B.

This repo is a **snapshot of the vLLM line**: I'm porting the work to SGLang, and this tree will be archived
when that lands.
