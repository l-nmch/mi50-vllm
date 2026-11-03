#!/usr/bin/env python3
"""fleet_sweep.py — concurrency sweep at a fixed output length.

Aggregate throughput is bounded by (tokens per step) / (step time), and a step reads all weights
regardless of batch. So concurrency is the lever: more sequences per step = more tokens per weight
pass, until KV or scheduling limits bite.

Usage: fleet_sweep.py <port> <model> [length] [conc_list]
"""
import json
import sys
import threading
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8781
MODEL = sys.argv[2] if len(sys.argv) > 2 else "fleet"
L = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
CONC = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else "8,16,32,64".split(","))]
MATH = "What is the derivative of f(x) = x^3 sin(x)? Show each step."


def one(i, out):
    payload = {"model": MODEL, "prompt": f"{MATH} (f{i})", "max_tokens": L,
               "temperature": 0, "seed": 42, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            d = json.loads(r.read())
        m = (d.get("metrics") or {}).get("speculative_decoding") or {}
        out[i] = (d.get("usage", {}).get("completion_tokens", 0), time.time() - t0,
                  m.get("mean_acceptance_length"))
    except Exception as e:  # noqa: BLE001
        out[i] = (0, time.time() - t0, None)


# warm
w = {}
ths = [threading.Thread(target=one, args=(i, w)) for i in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
time.sleep(1)

for n in CONC:
    out = {}
    t0 = time.time()
    ths = [threading.Thread(target=one, args=(i, out)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.time() - t0
    toks = sum(v[0] for v in out.values())
    mals = [v[2] for v in out.values() if v[2]]
    mal = sum(mals) / len(mals) if mals else float("nan")
    ok = sum(1 for v in out.values() if v[0] > 0)
    print(f"C{n:>3} @{L}: ok={ok}/{n} {toks} tok in {wall:.1f}s = {toks/wall:7.1f} agg "
          f"({toks/wall/n:5.1f}/stream) MAL={mal:.2f} tok/step={1+mal:.2f}", flush=True)
