"""car_decode_bench.py — long-decode wall-clock bench against a running server.

Mirrors the champ protocol shape: temperature 0, fixed prompt, N output tokens, wall clock,
tokens/elapsed. Reports per-run and median. No streaming, so it measures end-to-end decode.

    python3 car_decode_bench.py --port 8600 --runs 3 --tokens 256
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request

PROMPT = "What is the derivative of f(x) = x^3 sin(x)? Show each step."


def one(port: int, tokens: int, prompt: str) -> dict:
    body = json.dumps({
        "model": "Qwen-27B",
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    elapsed = time.perf_counter() - t0
    out = data["usage"]["completion_tokens"]
    return {"tokens": out, "elapsed": elapsed, "tps": out / elapsed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    # warm up: the first request pays compile/alloc
    print("warmup...", flush=True)
    one(a.port, 32, "warmup")

    res = []
    for i in range(a.runs):
        r = one(a.port, a.tokens, f"{PROMPT} (r{i})")
        res.append(r)
        print(f"  run{i}: {r['tokens']} tok in {r['elapsed']:.2f}s = {r['tps']:.2f} t/s", flush=True)

    med = statistics.median(x["tps"] for x in res)
    print(f"{a.tag or 'result'}: median {med:.2f} t/s over {a.runs} runs, {a.tokens} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
