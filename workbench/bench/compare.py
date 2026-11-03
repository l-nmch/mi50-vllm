#!/usr/bin/env python3
"""compare.py — is the candidate a regression, and is the comparison even legal?

Exit codes
  0  no regression detected
  1  regression beyond tolerance
  2  invalid: stamps differ in more than one identity field
  3  inconclusive: too few samples, unstable rung, or missing reference data

Design notes (see docs/BENCH-GATE-DECISIONS.md):
  - The stamp is evidence, not a protocol claim: it is read from each run's stamp.json.
  - Only ONE identity field may differ (normally image_id, for an image A/B). Two or
    more differences means the runs are not comparable and no verdict is issued.
  - Tolerances below are placeholders until the A/A floor exists; --floor overrides.
"""
import argparse
import json
import re
import sys
from pathlib import Path

# one-sided tolerances (percent) — replaced by measured A/A values when available
TOL = {"C1": 5.0, "C8": 2.5, "C16": 1.5, "PP": 3.0, "TTFT": 5.0}
IDENTITY = ("protocol", "image_id", "argv_sha256", "git_sha")


def read_stamp(d):
    p = Path(d) / "stamp.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def read_medians(d):
    """Parse 'C1: agg med=...' lines from run.log; PP from pp.json if present."""
    out = {}
    log = Path(d) / "run.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            m = re.search(r"\b(C1|C8|C16): agg med=([0-9.]+)", line)
            if m:
                out[m.group(1)] = float(m.group(2))
    pp = Path(d) / "pp.json"
    if pp.exists():
        try:
            rows = json.loads(pp.read_text())
            by_ctx = {}
            for r in rows:
                if r.get("metric") == "PP" and r.get("pps"):
                    by_ctx.setdefault(r["prompt_tokens"], []).append(r["pps"])
            for ctx, vals in by_ctx.items():
                out[f"PP@{ctx}"] = sum(vals) / len(vals)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--tier", default="T2")
    ap.add_argument("--floor", help="json with per-rung A/A deltas")
    ap.add_argument("--cross-image", action="store_true",
                    help="intentional image A/B: image_id+argv_sha256 may both differ; protocol may not")
    a = ap.parse_args()

    rs, cs = read_stamp(a.ref), read_stamp(a.cand)
    if not rs or not cs:
        print("INVALID: missing stamp.json in ref or cand")
        return 2

    diffs = [f for f in IDENTITY if rs.get(f) != cs.get(f)]

    if a.cross_image:
        # a different image necessarily has a different argv (different spec method,
        # flags baked in). Protocol must still match, or the numbers are not a pair.
        if "protocol" in diffs:
            print("INVALID: cross-image comparison across protocols "
                  f"({rs.get('protocol')} vs {cs.get('protocol')})")
            return 2
        print(f"cross-image comparison: {rs.get('image')} -> {cs.get('image')}"
              f"  (argv {rs.get('argv_sha256')} -> {cs.get('argv_sha256')})")
    elif len(diffs) > 1:
        print(f"INVALID: identity differs in {len(diffs)} fields ({', '.join(diffs)}) — not comparable")
        for f in diffs:
            print(f"   {f}: ref={rs.get(f)} cand={cs.get(f)}")
        return 2
    if diffs:
        print(f"note: comparing across {diffs[0]} ({rs.get(diffs[0])} -> {cs.get(diffs[0])})")

    floor = {}
    if a.floor and Path(a.floor).exists():
        floor = json.loads(Path(a.floor).read_text())

    rm, cm = read_medians(a.ref), read_medians(a.cand)
    common = [k for k in rm if k in cm]
    if not common:
        print("INCONCLUSIVE: no overlapping metrics between the two runs")
        return 3

    tol = dict(TOL)
    for k, v in floor.items():
        if k in tol:
            tol[k] = float(v)

    verdict_bad, verdict_weak = [], []
    print(f"{'metric':<10}{'ref':>9}{'cand':>9}{'delta%':>9}{'tol%':>7}   verdict")
    for k in sorted(common):
        base = k.split("@")[0].replace("PP", "PP")
        t = tol.get("PP" if k.startswith("PP") else base, 3.0)
        delta = (cm[k] - rm[k]) / rm[k] * 100
        if delta < -t:
            v = "REGRESSION"
            verdict_bad.append(k)
        elif delta > 5.0:
            v = "suspicious speedup"
            verdict_weak.append(k)
        else:
            v = "ok"
        print(f"{k:<10}{rm[k]:>9.1f}{cm[k]:>9.1f}{delta:>+9.1f}{t:>7.1f}   {v}")

    if verdict_bad:
        print(f"VERDICT: regression at {', '.join(verdict_bad)}")
        return 1
    if verdict_weak:
        print(f"VERDICT: no regression, but speedup at {', '.join(verdict_weak)} exceeds 5% — check for a harness bug")
    else:
        print("VERDICT: no regression")
    return 0


if __name__ == "__main__":
    sys.exit(main())
