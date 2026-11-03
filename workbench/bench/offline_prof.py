#!/usr/bin/env python3
"""offline_prof.py — kernel-level decode budget via in-process torch.profiler.

Loads the champ model exactly like the serving config, warms, then profiles one 96-token
generation and writes a chrome trace. Avoids the HTTP profiler endpoints, which this fork
does not mount.

Env: TAG (name), OUT (trace path).
"""
import json
import os

import torch
from vllm import LLM, SamplingParams

def main():
    TAG = os.environ.get("TAG", "ctrl")
    OUT = os.environ.get("OUT", f"/tmp/trace-{TAG}.json")
    MODEL = "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
    DRAFT = "/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR"
    PROMPT = "What is the derivative of f(x) = x^3 sin(x)? Show each step."

    comp = {"cudagraph_capture_sizes": [128, 96, 64, 48, 32, 24, 16, 8, 4, 2, 1]}
    spec = {"method": "dflash", "model": DRAFT, "num_speculative_tokens": 7,
            "kv_cache_dtype": "float16", "attention_backend": "CUSTOM"}

    llm = LLM(
        model=MODEL,
        tensor_parallel_size=4,
        dtype="float16",
        kv_cache_dtype="float16",
        mamba_ssm_cache_dtype="float32",
        max_model_len=32768,
        max_num_seqs=8,
        max_num_batched_tokens=4095,
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
        enable_prefix_caching=True,
        compilation_config=comp,
        speculative_config=spec,
    )

    sp = SamplingParams(max_tokens=96, temperature=0.0, ignore_eos=True)
    llm.generate([PROMPT], sp)
    llm.generate([PROMPT], sp)
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        out = llm.generate([PROMPT], sp)
    torch.cuda.synchronize()

    prof.export_chrome_trace(OUT)
    n = len(out[0].outputs[0].token_ids)
    print(f"profiled generation: {n} tokens -> {OUT}")
    print("spec metrics:", getattr(out[0], "metrics", None))


if __name__ == "__main__":
    main()
