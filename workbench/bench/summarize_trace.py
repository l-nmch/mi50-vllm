#!/usr/bin/env python3
"""summarize_trace.py — aggregate a torch/profiler chrome trace into a per-kernel breakdown.

Input: one or more .json / .json.gz chrome traces produced by torch.profiler via vLLM's /stop_profile.
Output: kernels aggregated by name (count, total ms, mean us, % of traced device time), plus the
sum of kernel time vs the trace's wall span so the "gaps" are visible.

Why: the old bucket ledger was sync-inflated beyond possibility (918 calls x 3808 us = 3.5 s inside a
90 ms step). This reads actual device kernel durations instead of per-call synchronised timers.

Usage: summarize_trace.py <trace.json[.gz]> [top_n]
"""
import gzip
import json
import sys
from collections import defaultdict


def load(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as f:
            return json.load(f)
    with open(path, errors="replace") as f:
        return json.load(f)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    topn = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    d = load(path)
    ev = d.get("traceEvents") or d
    if not isinstance(ev, list):
        print("unexpected trace shape")
        return 1

    # torch profiler emits kernel events with cat in {"kernel","Kernel","gpu_user_annotation"...}
    per = defaultdict(lambda: [0, 0.0])   # name -> [count, total_us]
    total_us = 0.0
    span_lo, span_hi = None, None
    kinds = defaultdict(int)
    for e in ev:
        cat = str(e.get("cat", ""))
        kinds[cat] += 1
        if cat.lower() not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = e.get("dur") or 0.0
        ts = e.get("ts") or 0.0
        name = e.get("name") or "?"
        per[name][0] += 1
        per[name][1] += dur
        total_us += dur
        span_lo = ts if span_lo is None else min(span_lo, ts)
        span_hi = ts + dur if span_hi is None else max(span_hi, ts + dur)

    if not per:
        print(f"no device kernel events found. event categories present: {dict(sorted(kinds.items(), key=lambda x: -x[1])[:8])}")
        return 3

    span_us = (span_hi - span_lo) if span_lo is not None else 0.0
    print(f"trace: {path}")
    print(f"device kernel events: {sum(v[0] for v in per.values())}   distinct kernels: {len(per)}")
    print(f"sum of kernel time: {total_us/1000:.2f} ms   device span: {span_us/1000:.2f} ms   "
          f"kernel/span = {100*total_us/span_us if span_us else 0:.1f} %")
    print(f"(the remainder of the span is gaps: launch latency, syncs, CPU-bound segments)\n")
    print(f"{'kernel':52s} {'count':>7s} {'total ms':>10s} {'mean us':>9s} {'% kern':>7s}")
    for name, (cnt, tot) in sorted(per.items(), key=lambda kv: -kv[1][1])[:topn]:
        print(f"{name[:52]:52s} {cnt:7d} {tot/1000:10.2f} {tot/cnt:9.1f} {100*tot/total_us:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
