#!/usr/bin/env python3
"""summarize_arms.py — median PP per context for every arm dir under bench135."""
import json, glob, os, re, statistics, sys

BASE = "/srv/patch-stage/bench135"
ARMS = sys.argv[1:] or ["A", "B", "C", "D"]

def decode_rungs(d):
    """C1/C8/C16 lines from run.log"""
    out = {}
    p = os.path.join(d, "run.log")
    if not os.path.exists(p):
        return out
    for line in open(p, errors="replace"):
        m = re.match(r"^(C1|C8|C16): agg med=([\d.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out

def pp_rows(d):
    p = os.path.join(d, "pp.json")
    if not os.path.exists(p):
        return {}
    rows = json.load(open(p))
    by_ctx = {}
    for r in rows:
        if r.get("metric") != "PP" or "pps" not in r:
            continue
        by_ctx.setdefault(r["ctx_nominal"], []).append(r["pps"])
    return {k: statistics.median(v) for k, v in by_ctx.items()}

print(f"{'arm':4} {'C1':>7} {'C8':>7} {'C16':>7} | {'PP2k':>7} {'PP8k':>7} {'PP32k':>7}")
for arm in ARMS:
    dirs = sorted(glob.glob(os.path.join(BASE, f"{arm}_*")))
    if not dirs:
        print(f"{arm:4} (no run)")
        continue
    d = dirs[-1]
    dr = decode_rungs(d); pp = pp_rows(d)
    def f(x): return f"{x:7.1f}" if isinstance(x, float) else f"{'-':>7}"
    print(f"{arm:4} {f(dr.get('C1'))} {f(dr.get('C8'))} {f(dr.get('C16'))} | "
          f"{f(pp.get(2048))} {f(pp.get(8192))} {f(pp.get(32768))}")
