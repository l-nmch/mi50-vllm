import statistics
import sys

# input lines: "<elapsed_s> <completion_tokens> <n_streams>"
rows = []
for line in open(sys.argv[1]).read().splitlines():
    parts = line.split()
    if len(parts) < 2:
        continue
    rows.append((float(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0))

c = int(sys.argv[2])
expected = 256 * c

if not rows:
    print(f"C{c}: NO DATA — rung failed")
    raise SystemExit(1)

# bug 1.2: never assume the requested token count was returned. An EOS-shortened
# or truncated response inflates throughput by 256/actual, and nothing noticed.
short = [(e, t, n) for e, t, n in rows if t < expected * 0.95]
if short:
    for e, t, n in short:
        print(f"C{c}: SHORT REP — {t} tokens across {n} streams, expected ~{expected}")
    print(f"C{c}: RUNG INVALID (a rep returned <95% of requested tokens)")
    raise SystemExit(2)

agg = [t / e for e, t, n in rows]
med = statistics.median(agg)
spread = (max(agg) - min(agg)) / med * 100
q = statistics.quantiles(agg, n=4) if len(agg) >= 4 else [min(agg), med, max(agg)]
iqr_pct = (q[2] - q[0]) / med * 100
ramp = (agg[0] - med) / med * 100 if len(agg) > 1 else 0.0
print(f"C{c}: agg med={med:.1f} min={min(agg):.1f} max={max(agg):.1f} "
      f"spread={spread:.1f}% iqr={iqr_pct:.1f}% ramp_rep1={ramp:+.1f}% "
      f"per_stream={med/c:.1f} n={len(agg)}"
      + ("  ** UNSTABLE (iqr>5%)" if iqr_pct > 5 else ""))
