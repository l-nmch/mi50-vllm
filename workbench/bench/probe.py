#!/usr/bin/env python3
"""probe.py -- canonical c1 decode bench, metrics-free.

Why streaming: this build exposes **no** /metrics endpoint (0 lines), so spec-decode counters are unavailable and any MAL
derived from them is fiction. With `stream=true` vLLM emits one chunk per decode step, so counting chunks gives the exact
step count, and tokens/chunk gives acceptance directly:

    steps      = number of SSE chunks (excluding the final finish chunk)
    MAL        = completion_tokens / steps            (mean tokens accepted per step)
    step_ms    = wall_between_first_and_last_chunk / steps
    ttft       = time to first chunk

Output format is kept compatible with ab.sh, which parses `step=([0-9.]+)ms` and `MAL=([0-9.]+)`:
    [TAG] pt=10189 512tok 18.8s 27.30t/s steps=195 step=96.2ms MAL=2.63

usage: probe.py <tag> [--reps N] [--max-tokens 512] [--url http://127.0.0.1:8500]
"""
import argparse
import json
import time
import urllib.request

PROMPT = ("You are a meticulous engineer. Explain, step by step and in detail, how a modern diesel engine works: "
          "air intake, turbocharging, fuel injection, combustion, exhaust, and emissions control. ")


def run_once(url: str, maxtok: int) -> dict:
    prompt = PROMPT * 260          # ~10.1k tokens, matching the historic baseline prompt size
    body = json.dumps({
        "model": "Qwen-27B", "prompt": prompt, "max_tokens": maxtok,
        "temperature": 1.0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})

    t_start = None
    t_first = None
    t_last = None
    steps = 0
    text = []
    usage = {}

    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            now = time.perf_counter()
            if t_start is None:
                t_start = now
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                piece = ch.get("text") or ""
                if piece:
                    text.append(piece)
                    steps += 1
                    if t_first is None:
                        t_first = now
                    t_last = now

    ctok = int((usage or {}).get("completion_tokens") or 0)
    ptok = int((usage or {}).get("prompt_tokens") or 0)
    wall = (t_last - t_start) if (t_start and t_last) else 0.0
    decode = (t_last - t_first) if (t_first and t_last) else 0.0
    steps = max(1, steps)
    return {
        "ptok": ptok, "ctok": ctok or len("".join(text)),
        "wall": (time.perf_counter() - t_start) if t_start else 0.0,
        "decode": decode, "steps": steps,
        "ttft": (t_first - t_start) if (t_start and t_first) else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--url", default="http://127.0.0.1:8500")
    a = ap.parse_args()

    run_once(a.url, 64)  # warmup, not reported

    for _ in range(a.reps):
        r = run_once(a.url, a.max_tokens)
        mal = r["ctok"] / r["steps"] if r["steps"] else 1.0
        step_ms = r["decode"] * 1e3 / r["steps"] if r["steps"] else 0.0
        tps = r["ctok"] / r["wall"] if r["wall"] else 0.0
        print(f"[{a.tag}] pt={r['ptok']} {r['ctok']}tok {r['wall']:.1f}s {tps:.2f}t/s "
              f"steps={r['steps']} step={step_ms:.1f}ms MAL={mal:.2f} ttft={r['ttft']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
