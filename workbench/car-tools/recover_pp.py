#!/usr/bin/env python3
"""recover_pp.py — rebuild pp.json from a ctx_sweep stdout capture in arm.log.

Needed because a Terminated ctx_sweep loses its json while its per-point prints survive.
Output matches ctx_sweep's schema: [{ctx_nominal, prompt_tokens, metric: PP|TG, pps|tps, ttft_ms, sample}]

    python3 recover_pp.py <arm_dir>
"""
import json, re, sys, pathlib

d = pathlib.Path(sys.argv[1])
log = (d / "arm.log").read_text(errors="replace")
rows = []
# ctx=2079 PP 531 t/s (ttft 3918 ms) [cold s1]
for m in re.finditer(r"ctx=(\d+)\s+PP\s+([\d.]+)\s+t/s\s+\(ttft\s+(\d+)\s+ms\)\s+\[[^\]]*s(\d+)\]", log):
    rows.append({"ctx_nominal": int(m.group(1)), "prompt_tokens": None,
                 "metric": "PP", "pps": float(m.group(2)), "ttft_ms": int(m.group(3)),
                 "sample": int(m.group(4))})
for m in re.finditer(r"ctx=(\d+)\s+TG\s+([\d.]+)\s+t/s", log):
    rows.append({"ctx_nominal": int(m.group(1)), "prompt_tokens": None,
                 "metric": "TG", "tps": float(m.group(2))})
out = d / "pp.recovered.json"
out.write_text(json.dumps(rows, indent=1))
ctxs = sorted({r["ctx_nominal"] for r in rows if r["metric"] == "PP"})
print(f"recovered {len(rows)} rows for ctx {ctxs} -> {out.name}")
for c in ctxs:
    vals = [r["pps"] for r in rows if r["metric"] == "PP" and r["ctx_nominal"] == c]
    print(f"  ctx={c}: PP med={sum(vals)/len(vals):.1f} n={len(vals)}")
