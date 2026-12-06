# Qwen4-35B-A3B on a single MI50: what this fork adds

This note records what the `feat/qwen4-gfx906` work brings for one model on one card. It is separate from the README on purpose. The recipe, the patches and the list of rejected ideas are in [images/qwen4-2.2.0/NOTES.md](images/qwen4-2.2.0/NOTES.md).

## Model and setup

- Model: `Qwen/Qwen4-35B-A3B`, a mixture of experts with 3 B active parameters (30 gated-delta-net layers, 10 sparse-attention layers, 256 experts with 8 active).
- Checkpoint: `Qwen4-35B-A3B-W4A16-FP8PLE`, a community quantization of that model. The routed experts are INT4 (group size 32, symmetric, compressed-tensors). The n-gram (PLE) table is FP8, taken byte for byte from Qwen's own FP8 release. Everything else is BF16.
- Serving: one 32 GB MI50 (gfx906), `dtype float16`, FP8 KV cache, FP32 recurrent state, full CUDA graph, 32 concurrent requests, prefill chunks of 1024 tokens.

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
- Prefill of a 31k-token prompt: about 750 tokens/s.
- Prefix caching has almost no effect on this hybrid model (0.3 % hits on repeated few-shot prompts).

## Accuracy

Same questions for every configuration, greedy decoding. GSM8K is 8-shot chain of thought on the first 400 test questions. MMLU is 5-shot with the answer letter taken from the logprobs, on 6 random questions per subject (342 in total).

| Configuration | GSM8K | MMLU |
| --- | --- | --- |
| This fork (tiled kernels, FP8 KV cache) | 91.25 % | 83.04 % |
| Tiled GEMM switched off | 92.25 % | 83.33 % |
| FP16 KV cache | 89.50 % | 81.87 % |

Question by question, the tiled kernels and the stock path give the same verdict on 372 of 400 GSM8K questions and on 335 of 342 MMLU questions, and the differences go both ways. The FP8 KV cache is not worse than FP16 beyond the measurement noise (about 1.5 to 2 points on 400 questions). Decode-versus-prefill log-probability gaps stay around 0.03 nat from 1 to 32 requests, and needle recall is 4 out of 4 up to 55k tokens.

What this does not show: the INT4 checkpoint was not compared with the original BF16 model, which does not fit on one MI50. The subsets are small, so these numbers are for regression checks, not for reporting a benchmark score.

## Reproducing

- `images/qwen4-2.2.0/Dockerfile` builds the image, `images/qwen4-2.2.0/vllm.perf.yaml` is the server configuration.
- `images/qwen4-2.2.0/bench/bench.py` and `bench_ctx.py` measure decode speed, `quality.py` checks decode against prefill, and `eval.py` runs the GSM8K and MMLU subsets against a running server (`GSM_N` and `MMLU_PER` set the sizes, the data files are the public GSM8K and MMLU test sets).
