#!/usr/bin/env python3
"""bench_ladder.py — C1/C8/C16 decode ladder with per-rung warmup, for any served model.

One discarded warmup run per rung, then N reps; reports median + IQR aggregate tok/s and
per-stream. Non-streaming /v1/completions, temperature 0, ignore_eos, fixed 256-token output
(the same shape the 27B ladder uses).
"""
import argparse, json, statistics, threading, time, urllib.request

P = "What is the derivative of f(x) = x^3 sin(x)? Show each step."

def one(port, model, tokens=256, timeout=1800):
    body = json.dumps({"model": model, "prompt": P, "max_tokens": tokens,
                       "temperature": 0.0, "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    el = time.perf_counter() - t0
    return d["usage"]["completion_tokens"], el

def rung(port, model, conc, reps, tokens):
    vals = []
    one(port, model, tokens)                      # discarded warmup at rung shape
    for _ in range(reps):
        ths, out = [], []
        def w():
            try: out.append(one(port, model, tokens))
            except Exception as e: out.append((0, 1))
        for _ in range(conc):
            t = threading.Thread(target=w); t.start(); ths.append(t)
        for t in ths: t.join()
        el = max(o[1] for o in out); toks = sum(o[0] for o in out)
        vals.append(toks / el)
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    iqr = (statistics.quantiles(vals, n=4)[2] - statistics.quantiles(vals, n=4)[0]) / med * 100 if len(vals) >= 4 else 0.0
    flag = "  ** UNSTABLE (iqr>5%)" if iqr > 5 else ""
    print(f"C{conc}: agg med={med:.1f} min={lo:.1f} max={hi:.1f} iqr={iqr:.1f}% "
          f"per_stream={med/conc:.1f} n={len(vals)}{flag}", flush=True)
    return med

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8500)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rungs", default="1,8,16")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args()
    for c in [int(x) for x in a.rungs.split(",")]:
        rung(a.port, a.model, c, a.reps, a.tokens)
