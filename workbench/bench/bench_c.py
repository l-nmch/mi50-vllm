#!/usr/bin/env python3
"""Concurrency bench for the Qwen-27B endpoint: aggregate tok/s and per-stream latency at c=1,2,4...

Each stream sends the same 10k-token prompt for N output tokens, all started together. Reports wall time, aggregate
tok/s, per-stream tokens/s and the spread (min/median/max stream time) so head-of-line effects are visible.

usage: bench_c.py <concurrency> [reps] [max_tokens]
"""
import json
import statistics
import sys
import threading
import time
import urllib.request

URL = "http://127.0.0.1:8500/v1/completions"
MODEL = "Qwen-27B"
PROMPT_BASE = ("You are a meticulous engineer. Explain, step by step and in detail, how a modern diesel engine works: "
               "air intake, turbocharging, fuel injection, combustion, exhaust, and emissions control. ")

C = int(sys.argv[1]) if len(sys.argv) > 1 else 2
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 512

PAYLOAD = {}


def one(idx, out):
    body = json.dumps(PAYLOAD).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.load(r)
        dt = time.time() - t0
        usage = data.get("usage") or {}
        ntok = int(usage.get("completion_tokens") or 0)
        out[idx] = (dt, len(data["choices"][0]["text"]), ntok, True)
    except Exception as exc:  # noqa: BLE001
        out[idx] = (time.time() - t0, 0, 0, str(exc)[:60])


def main() -> None:
    # ignore_eos: every stream must produce exactly MAXTOK so c=1/2/4 are comparable
    PAYLOAD.update({"model": MODEL, "prompt": PROMPT_BASE, "max_tokens": MAXTOK,
                    "temperature": 1.0, "ignore_eos": True})
    for rep in range(1, REPS + 1):
        out = {}
        threads = [threading.Thread(target=one, args=(i, out)) for i in range(C)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
        times = [v[0] for v in out.values()]
        toks = [v[2] for v in out.values()]
        total_tok = sum(toks)
        ok = all(v[3] is True for v in out.values())
        print(f"[c{C}-rep{rep}] wall={wall:6.1f}s tokens={total_tok:5d} agg={total_tok/wall:6.2f} t/s "
              f"per-stream median={statistics.median(times):6.1f}s min={min(times):6.1f}s max={max(times):6.1f}s "
              f"{'OK' if ok else 'PARTIAL-FAIL'}", flush=True)
        for i, v in sorted(out.items()):
            if v[3] is not True:
                print(f"   stream{i}: {v[3]}")


if __name__ == "__main__":
    main()
