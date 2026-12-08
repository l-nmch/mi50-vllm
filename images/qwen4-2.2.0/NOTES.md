# Qwen4-35B-A3B on one MI50 (gfx906): serving notes

Image recipe, patches and measurements for serving `Qwen4-35B-A3B` (GPTQ int4 experts, fp8 PLE table) with vLLM on a single 32 GB MI50.

## Build and run

What you need:

- The base image `hermesbradgharrison/mi50-vllm:2.2.0` (see the `BASE` argument of the Dockerfile).
- Two checkpoints from the Hub: the community `Qwen4-35B-A3B-W4A16-FP8PLE` quantization (about 24 GB, INT4 experts, FP8 PLE table, the rest BF16) and the `Qwen4-35B-A3B-GPTQ-Int4` directory, used only for its tokenizer, chat template and processor files. Check the exact repositories on the Hub before downloading.
- A 32 GB gfx906 card and about 54 GB of host RAM for the container (the PLE table stays pinned in host memory).

Steps, from the root of this repository:

```sh
# 1. Build the image
docker build -f images/qwen4-2.2.0/Dockerfile -t mi50-vllm:2.2.0-qwen4-head .

# 2. Derive the two config files the image needs (the checkpoints use the qwen4_moe names)
python3 images/qwen4-2.2.0/make_configs.py "$MODEL_DIR" "$TOKENIZER_DIR" "$CONFIG_DIR"

# 3. Start the server (first boot compiles for several minutes, later boots reuse CACHE_DIR)
cd images/qwen4-2.2.0
MODEL_DIR=... TOKENIZER_DIR=... CONFIG_DIR=... CACHE_DIR=... GPU=0 docker compose up -d
```

`make_configs.py` renames the architecture to `Qwen4ExpForConditionalGeneration`, the model types to `qwen4_exp`, and the sparse-attention layers to `qwen_sparse_attention`, and adds the few fields the image reads (`norm_topk_prob`, `number_of_conv_states`, `pad_token_id`, `seed`, the vision rope parameters). Its output was checked to be identical to the files used for every measurement in this note.

[docker-compose.yml](docker-compose.yml) carries these environment variables, and [vllm.perf.yaml](vllm.perf.yaml) carries the server options:

| Variable | Value | Why |
| --- | --- | --- |
| `VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH` | `1` | The pinned PLE lookup is a GPU kernel reading host memory, so a full graph is safe. 36 to 54 tok/s at 1 request. |
| `VLLM_GFX906_GPTQ_MOE` | `1` | gfx906 MoE kernel for the symmetric GPTQ checkpoint. |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | |
| `GFX906_FA_KV_SLOT` | `k16v16` | KV cell packing of the gfx906 attention backend. |
| `VLLM_GFX906_TILED_GEMM` | `1` (default) | Tiled dense GEMM, see below. |

Notes on the options:

- `gpu-memory-utilization` 0.975 and `max-num-seqs` 32 leave room for 32 concurrent requests (about 5 blocks of 2112 tokens each).
- Switching `VLLM_GFX906_TILED_GEMM` on or off needs a separate compile cache, because the compiled graph depends on the weight layout.
- The container memory and swap limits are equal on purpose: the pinned table must never be swapped to disk.

## What the patches do

- `tiled-gemm-gfx906`, `tiled-linear-gfx906`, `tiled-lmhead-gfx906`: dense weights have a 4 KiB row stride (K = 2048 in fp16), which makes memory channels conflict on MI50. Weights are re-laid out in 256-row tiles and read by `csrc/rocm/gfx906_tiled/gemm_tiled_gfx906.cu` (variants for 1 to 64 tokens, a single-token GEMV, a per-shape plan in `gfx906_tiled_gemm.py`). Large weights and the output head keep only the tiled copy, so memory does not grow. Above 64 tokens the weight is un-tiled for `F.linear`.
- `qsa-rows-gfx906`: the one-row-per-program QSA scoring kernel was gated to gfx942. On gfx906 the 16-row tile kernel looped over every request of the tile.
- `qsa-sparse-gfx906`: the sparse QSA split-k kernel visited all 129 tiles of the 2051-wide index list even when they were empty. A semantics-preserving skip guard and a gfx906 config (block 16, 2 warps, 64 splits up to 16 rows) cut one layer at 16 requests from 1340 us to 72 to 525 us.

## Throughput (decode, tokens per second, 200-token greedy runs)

| Concurrency | 1 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| Starting image | 36 | 134 | 145 | 183 | not possible |
| Full graph | 54 | 135 | 144 | 186 | |
| This image | 73 | 207 | 300 | 457 | 691 |

Graph capture sizes `[1,2,3,4,6,8,12,16,24,32]` (in `vllm.perf.yaml`) avoid padding odd concurrencies up to the next power of two: 6 requests 240 to 247, 12 requests 379 to 399, 24 requests 589 to 605, 32 requests 691 to 713 (small, within a few percent).

Prefill of a 31k-token prompt: 754 tok/s with `max-num-batched-tokens` 1024, 792 with 2048, 826 with 4096. The shipped setting is now 512 (about 720 tok/s): with eight streams decoding while a 19.7k-token prompt is prefilled, the longest gap between tokens drops from 1.34 s to 0.74 s, because every decode token waits for the current prefill step. Prefill throughput, time to first token and prefix caching measurements are in [QWEN4-MI50.md](../../QWEN4-MI50.md). Larger chunks are not safe at `gpu-memory-utilization` 0.975: with 4096, 32 running requests with 2.6k-token prompts used 99 % of the KV cache and a 1.06 GB allocation (4096 tokens x 259072 bytes, proportional to the chunk size) failed with about 750 MB free, which killed the engine. 1024 is the largest value that passed that test; 512 was not put through it.

With 2.6k-token prompts (shared prefix): 68 at 1 request, 407 at 16, 480 at 32.

## Measured and rejected

- Async scheduling: no change (the step is GPU bound).
- MoE token tile 1, 2, 8 instead of 4 (`VLLM_GFX906_MOE_BM`): no better at 32 requests, worse at 8 to 16.
- fp16 recurrent state (`mamba-ssm-cache-dtype float16`): decode +5 % at 16 requests and +7 % at 32 (480 and 737 tok/s against 458 and 690, chunk 512), about 2 to 4 % slower prefill, and the attention block halves from 2112 to 1088 tokens (the mamba page is half as big), so a repeated prefix reuses 10 880 of 11 855 tokens instead of 10 560 and its warm time to first token drops from 1.9 s to 1.3 s. Quality checks found no difference from fp32: GSM8K on 400 questions 90.50 % (fp32 91.25 %), mean log-probability of a 65.8k-token natural text within 0.0005 of fp32 (two fp32 runs differ by 0.0003) in every position band up to 60k, needle recall 20 of 20 at 32k and 60k tokens (fp32: 19 of 20, the miss is run-to-run noise). Not made the default: those checks cover English technical text and short reasoning, not tool calls or other languages at long context. To try it, set the option in `vllm.perf.yaml`; the fp32 state stays the shipped setting.
- `long-prefill-token-threshold` (per-request cap of prefill tokens per step, 128 and 256): a lone prompt prefills at the same 780 tok/s and decode is unchanged, but short requests queued behind long prefills are not served any sooner (four 31k-token prompts in flight and a 316-token prompt every 4 s: median first token 115 s without the cap, 93 s with 256, 54 s with 128), because the running long prefills still use the whole 512-token step budget; with a cap of 128 the four long prompts finish together instead of one after the other (first tokens all at about 163 s against 47 to 161 s). Not adopted. The only levers left for waiting short requests are faster prefill or fewer long prompts in flight.
- Pipeline parallel 2 (the 16 GB card takes the first stage, `VLLM_PP_LAYER_PARTITION`): it boots and runs on the 2.2.0 image without a patch. A 19.7k-token prompt prefills at 1026 to 1139 tok/s with 14 layers on the small card (one card: 775), 934 to 989 with 10 layers; the KV pool is 425k tokens with 14 layers and 1.06 M tokens with 10 (the weights left on the small card decide it, 18 layers leave 114k). Decode is worse where it matters: 4 requests 114 to 126 tok/s (one card 206), 8 requests 192 to 276 (300), 16 requests 322 to 371 (458), 32 requests 645 to 710 (690); a request pays about 14 ms more per token because it crosses two engine steps and the host between the stages (inferred). Eight streams plus a long prompt: longest gap between tokens 1.06 to 1.44 s against 0.70 s. Not adopted; it fits a profile of long prompts and few streams, or a need for 1 M tokens of KV.
- MTP speculative decoding: acceptance length 2.25 with 2 drafts and 1.78 with 1, but a step costs 25 to 30 ms, so 72 to 76 tok/s at 1 request and worse at 4. It also needs three fixes in the image (guard on `use_eagle`, a `launch_pdl` name in the conv-update kernel, `VLLM_MTP_DENSE=0`).
- Tensor parallel 2 on a 16 GB plus a 32 GB MI50 (PCIe only, no peer access, RCCL goes through host memory): slower at every concurrency and far less capacity. The weights split to 12.1 GiB per card, which leaves 0.59 GiB of KV on the 16 GB card, so 58k tokens in total and about 8 short requests instead of 348k tokens and 32 requests (the context limit has to drop to 32768 to boot at all). Decode with 8 request slots, tokens per second at 1, 4 and 8 requests: 58, 190 and 267 against 71, 201 and 307 on one card. Eighty all-reduces per step cost 1.1 ms at one request and 3.0 ms at 32 inside a graph. This was measured without tiled GEMM plans for the halved shapes and with an untiled output head, so it understates TP2, but even a generous catch-up leaves it near parity at 8 requests and behind at 1 while losing most of the capacity.
- The prebuilt GDN decode kernel in `libmgk_serve.so` fails at launch.
- PLE (lookup, projection, gate, short conv) costs 2 to 3 ms per step at 16 and 32 requests, about 6 %.

## Where the time goes

Ablation inside the real full graph (replace a module by identity), milliseconds per step at 1 / 16 / 32 requests before the last rounds of tuning: MoE 4 / 13 / n.a., GDN 4.8 / 9.8 / 16.6, QSA 2 / 3 / 2, everything else about 5 / 10 / 13. The MoE kernel is 2.1 to 2.7 times above its bandwidth floor at 16 tokens and the GDN recurrence is near the fp32 state floor. The remaining levers are a faster int4 MoE kernel and fewer small kernels per layer.

## Host memory taken by the PLE table

The FP8 PLE table is 19.1 GiB in the checkpoint (the BF16 variant is 38.1 GiB), but the engine process holds a single 32.0 GiB shared mapping for it. PyTorch's pinned host allocator rounds every allocation up to the next power of two, and the table is allocated with `torch.empty(..., pin_memory=True)`. Measured with small allocations in a throwaway container: 1.0 GiB requested gives +1.0 GiB resident, 2.5 and 3.0 GiB both give +4.0 GiB, and `pinned_use_cuda_host_register:True` does not change that. Allocating normally and then pinning the exact size with `cudaHostRegister` gives +2.50 GiB for 2.5 GiB, so about 12.9 GiB of the container's 54 GiB limit is rounding waste. `pinned-exact-gfx906.patch` does this in `Qwen4ExpPLEPinnedHostEmbedding.allocate_embedding_weight` (registration flags portable and mapped, falling back to `pin_memory=True` if the registration fails). Checked on the real model: the table mapping is 19.1 GiB instead of 32.0 GiB and the host's used memory dropped from 42 to 31 GB; the UVA view reads back exactly the bytes written by the CPU (tested on a 2.5 GiB registered tensor); decode is unchanged (72 tok/s at 1 request, 456 at 16); GSM8K on the 400 questions gives 90.50 % against 91.25 % before, with 369 of 400 identical verdicts (17 lost, 14 gained), which is within the run-to-run noise. Greedy outputs of short prompts are not bit-stable from one run to the next on this server, so identical token ids were not used as the check. The BF16 table would round from 38.1 GiB to 64 GiB without the patch.

## KV offload to disk

`vllm.perf.yaml` enables `SimpleCPUOffloadConnector` with the disk backend (`kv_offload_backend: disk`, 30 GB, 2 GB of host staging) and the compose file sets `VLLM_USE_SIMPLE_KV_OFFLOAD=1` and mounts `${CACHE_DIR}/kvcache` at `/kvcache`. Blocks evicted from the GPU cache are written as they are computed and read back on a prefix hit; the model's state blocks (gated delta net) are handled by the connector. Measurements are in [QWEN4-MI50.md](../../QWEN4-MI50.md): a 11.9k-token prefix evicted by 476k tokens of other prompts comes back in 3.6 s instead of 15.8 s, with no visible prefill slowdown.

- The backend writes `disk_path` plus `.rank_0`: with `disk_path: /kvcache` the file is `/kvcache.rank_0`, inside the container layer and not in the mounted directory. Use `/kvcache/kv` so the file lands in the mount.
- The file is sparse (30 GB allocated, 7.9 GB used after 40 prompts of 11.9k tokens).
- Not tested: reuse of the file after a restart, and the offload with several clients competing for the GPU cache.

## Where the prefill time goes

Share of a 1024-token prefill chunk on a 31k-token prompt (Triton kernels timed from inside the engine; the rest from isolated kernel benchmarks): sparse attention (QSA scoring, split-k, merge) about 32 %, dense GEMM about 25 % (inferred: about 1.4 B dense weights, rocBLAS at 9 to 17 TFLOPS), int4 MoE about 17 to 20 % (45 % of a practical 20 TFLOPS), gated delta net about 10 %, the rest 10 to 15 %.

Levers measured on isolated kernels, none shipped:

- Sparse split-k kernel at 1024 rows: the best configuration (block 16, 2 warps, 1 split) takes 26.3 ms against 29.1 ms for the shipped one, about 2 % of a 31k prefill. One or four warps are 40 to 60 % slower.
- The same kernel on an fp16 cache takes 16.7 ms against 26.0 ms: the software fp8 to fp16 conversion costs about a third of it. The rest is gather and small-tile dot products, so a faster conversion gives at most 1.5x on this kernel, about 6 % of a 31k prefill. This lever is now shipped, see "FP8 to fp16 conversion by bit arithmetic" below.
- A custom dense GEMM or MoE kernel could save about 5 to 6 % each at best.

## FP8 to fp16 conversion by bit arithmetic

`qsa-fp8-bits-gfx906.patch` replaces the software fp8 (e4m3fn) to fp16 conversion that Triton emits on gfx906 in two kernels of `qsa.py`. An e4m3 byte `b` becomes the fp16 bit pattern `((b & 0x7F) << 7) | ((b & 0x80) << 8)`, which is exactly the value times 2^-8 (the exponent bias differs by 8 and the subnormals line up, so no value is rounded). The factor 256 is folded into something that is already multiplied: the query for the keys of the sparse kernel, the accumulator for its values, and the score scale of the MQA scoring kernel. Active only for an fp8 cache on gfx906 with fp16 activations (`FP8_BITS`); other cases keep the original path.

- The launcher also uses fewer splits for prefill chunks: 64 up to 16 rows (unchanged), 16 up to 128 rows, 4 up to 384 rows, 1 above (measured on 256 to 1024 rows). Decode, at 32 rows or fewer, keeps the earlier split counts.
- Isolated kernels on the idle 16 GB card, 1024 rows: the sparse kernel goes from 28.9 and 26.0 ms to 20.5 and 17.8 ms (about -30 to -38 %, L=4096 and L=31000); the outputs are identical to the old path on the tested shapes. The MQA scoring kernel gains about 15 % (largest difference 1.2e-07 on the visible columns).
- On the server (chunk 512): a 19.7k-token prompt prefills at 770 tok/s against about 720 before; with eight streams decoding the longest gap between tokens is 695 ms against 740 ms, and the prefill runs at 735 tok/s alongside them; decode at 1 and 16 requests is unchanged (72.8 and 458 tok/s); GSM8K on 100 questions gives 96 %.
- Not done, because there is nothing to gain: the INT4 expert kernel already converts with the `0x6400` magic-number trick, dense weights are converted once at load, and the gated delta net state is fp32.

## Benchmark scripts

`bench/bench.py` measures steady-state decode (use the 200-token line of each pair), `bench/bench_ctx.py` adds prompt padding, `bench/quality.py` compares decode and prefill logprobs. `bench/stall.py` starts several decode streams, injects one long prompt and reports how long the streams are held up, and `bench/prefix_test.py` measures prefix-cache hits and time to first token (run both on the machine hosting the server). `bench/nll_long.py` scores a 66k-token natural text by position band and runs needle questions at 32k and 60k tokens, `bench/soak.py` runs closed-loop clients with mixed prompt sizes for a given number of minutes, `bench/ttftmix.py` measures short-request latency behind long prefills and `bench/conc.py` the prefill throughput of several concurrent prompts. The word-to-token factor of this tokenizer on these generated prompts is about 3.95, size prompts from `usage.prompt_tokens` when it matters.
