# Qwen4-35B-A3B on a single MI50: what this fork adds

This note records what the `feat/qwen4-gfx906` work brings for one model on one card. It is separate from the README on purpose. The recipe, the patches and the list of rejected ideas are in [images/qwen4-2.2.0/NOTES.md](images/qwen4-2.2.0/NOTES.md).

## Model and setup

- Model: `Qwen/Qwen4-35B-A3B`, a mixture of experts with 3 B active parameters (30 gated-delta-net layers, 10 sparse-attention layers, 256 experts with 8 active).
- Checkpoint: `Qwen4-35B-A3B-W4A16-FP8PLE`, a community quantization of that model. The routed experts are INT4 (group size 32, symmetric, compressed-tensors). The n-gram (PLE) table is FP8, taken byte for byte from Qwen's own FP8 release. Everything else is BF16.
- Serving: one 32 GB MI50 (gfx906), `dtype float16`, FP8 KV cache, FP32 recurrent state, full CUDA graph, 32 concurrent requests, prefill chunks of 512 tokens.

## What the fork adds

Dense weights have a 4 KiB row stride, which makes memory channels conflict on gfx906. A tiled weight layout with its own GEMM kernels, a one-row-per-program scoring kernel and a sparse-attention kernel that skips empty tiles remove the main costs. The full graph removes the CPU bound at one request. Details are in the notes file above.

## Decode speed

Tokens per second summed over all requests, 200-token greedy runs, short prompts.

| Concurrent requests | 1 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| Starting point | 36 | 134 | 145 | 183 | not possible |
| This fork | 71 | 201 | 307 | 468 | 718 |
| Per request, this fork | 71 | 50 | 38 | 29 | 22 |

Other measurements:

- 32 simultaneous requests with distinct prompts of about 6k tokens all complete without error.
- With 2.6k-token prompts sharing a prefix: 68 tokens/s at one request, 407 at 16, 480 at 32.
- The decode figures above were measured with prefill chunks of 1024 tokens. Decode-only steps do not depend on the chunk size, but the table was not repeated at 512.

## Prefill and time to first token

Measured with chunks of 512 tokens (`llama-benchy`, concurrency 1 to 8, three runs after a warm-up, no failures).

| Prompt tokens | Prefill, tokens/s (whole server) | Time to first token at 1 request | At 8 simultaneous requests |
| --- | --- | --- | --- |
| 512 | 880 to 915 | 0.55 s | 2.9 s |
| 2048 | 850 to 875 | 2.2 s | 10.1 s |
| 8192 | 750 to 775 | 9.8 s | 44.4 s |

- Prefill is compute bound and its rate does not depend on the number of requests, so the time to first token of simultaneous requests is a queue: with eight 8192-token prompts the mean is 44 s, which matches the arithmetic (eight prefills of 10.6 s, mean position 4.5).
- Decode at one request stays at 65 to 69 tokens/s from 512 to 8192 tokens of context.
- Chunk size is a trade-off between prefill rate and how long running streams are held up by a prefill step. With eight streams decoding and a 19.7k-token prompt arriving: longest gap between tokens 1.34 s at 1024 and 0.74 s at 512; prefill 756 tokens/s at 1024 and about 720 at 512. The smaller chunk also halves the chunk-proportional allocation, and the KV cache grows from 336k to 357k tokens.
- The 32-request stress test also passes at 512: 32 distinct prompts of about 6k tokens complete in 310 s, no error, no preemption.
- With the fp8 to fp16 bit conversion in the sparse-attention kernels (`qsa-fp8-bits-gfx906.patch`), a 19.7k-token prompt prefills at about 775 tokens/s at chunk 512 (720 before) and 850 at chunk 1024; decode is unchanged.

Prefix caching works once the shared prefix is longer than one cache block (2112 tokens, only whole blocks are reused). One request at a time, same prefix with a different question:

| Prompt tokens | Cold | Same prefix | Reused tokens |
| --- | --- | --- | --- |
| 2979 | 3.6 s | 1.17 s | 2112 |
| 5952 | 7.6 s | 2.35 s | 4224 |
| 11873 | 15.7 s | 1.93 s | 10560 |

The earlier figure of 0.3 % hits came from few-shot prompts shorter than one block.

With the GPU cache full, evicted blocks are kept by the simple KV offload connector (disk backend, 30 GB, `kv-transfer-config` in `vllm.perf.yaml`). One 11.9k-token prefix, then 40 other prompts of the same size (476k tokens, more than the 357k-token GPU cache), then the same prefix again:

| Step | Time to first token |
| --- | --- |
| Cold | 15.84 s |
| Same prefix, still in the GPU cache | 1.93 s |
| Same prefix after eviction, reloaded from disk (5 blocks, 10 560 tokens) | 3.56 s |

Without the offload the third line would be a full recomputation, 15.8 s. Saving every block while prefilling did not slow prefill down (476k tokens at 747 tokens/s, against about 750). Reloading from the container's own (hard disk) filesystem took 3.56 s; with the file on the NVMe mount the same test gives 1.90 s against 1.82 s for a hit in the GPU cache, so the reload is no longer visible. The offload store is a buffer for the running server, not a cache that survives a restart: the block index lives in the server's memory (this follows from the connector design and was not tested).

## Endurance

A 40-minute run with 16 clients looping on mixed prompts (about 300 to 95k tokens, 30 % sharing one of five long prefixes, 30 to 400 output tokens, sampling on) completed 183 requests with no error and no restart. Host memory stayed flat at about 32 GB, swap at 118 MB and GPU memory at 31.2 to 31.4 GiB of 32. Three preemptions were logged. The load saturates the prefill (mean prompt about 10.7k tokens), so first-token times were long: a short prompt waits for the long prefills already running, 28 s at the median in that run.

## Accuracy

Same questions for every configuration, greedy decoding. GSM8K is 8-shot chain of thought on the first 400 test questions. MMLU is 5-shot with the answer letter taken from the logprobs, on 6 random questions per subject (342 in total).

| Configuration | GSM8K | MMLU |
| --- | --- | --- |
| This fork (tiled kernels, FP8 KV cache) | 91.25 % | 83.04 % |
| Tiled GEMM switched off | 92.25 % | 83.33 % |
| FP16 KV cache | 89.50 % | 81.87 % |
| This fork, current image (bit conversion, exact PLE pinning, disk KV offload, chunk 512) | 90.75 % | 82.75 % |

Question by question, the tiled kernels and the stock path give the same verdict on 372 of 400 GSM8K questions and on 335 of 342 MMLU questions, and the differences go both ways. The FP8 KV cache is not worse than FP16 beyond the measurement noise (about 1.5 to 2 points on 400 questions). Decode-versus-prefill log-probability gaps stay around 0.03 nat from 1 to 32 requests, and needle recall is 4 out of 4 up to 55k tokens.

What this does not show: the INT4 checkpoint was not compared with the original BF16 model, which does not fit on one MI50. The subsets are small, so these numbers are for regression checks, not for reporting a benchmark score.

## Reproducing

- `images/qwen4-2.2.0/Dockerfile` builds the image, `images/qwen4-2.2.0/vllm.perf.yaml` is the server configuration.
- `images/qwen4-2.2.0/bench/bench.py` and `bench_ctx.py` measure decode speed, `quality.py` checks decode against prefill, and `eval.py` runs the GSM8K and MMLU subsets against a running server (`GSM_N` and `MMLU_PER` set the sizes, the data files are the public GSM8K and MMLU test sets).
