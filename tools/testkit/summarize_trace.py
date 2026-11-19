#!/usr/bin/env python3
"""summarize_trace.py TRACE [--top N] | --selftest

Summarise a perfetto trace with the official trace_processor (SQL). Reports:
  - GPU kernel total (tracks named *GPU*), count, busiest kernels
  - CPU slice total + busiest slices
  - trace span and GPU-busy fraction  <- the "is the step GPU work or host gaps" number
"""
import sys

def selftest():
    import perfetto.trace_processor  # noqa: F401
    print("trace_processor import OK")

def summarize(path, top=25):
    from perfetto.trace_processor import TraceProcessor
    tp = TraceProcessor(trace=path)
    span = list(tp.query("select (max(ts+dur)-min(ts))/1e9 as s from slice"))[0].s or 0
    gpu = list(tp.query(f"""
        select s.name, count(*) c, sum(s.dur)/1e6 ms, avg(s.dur)/1e3 us
        from slice s join track t on s.track_id = t.id
        where lower(t.name) like '%gpu%' or lower(t.name) like '%queue%'
        group by s.name order by ms desc limit {top}"""))
    gpu_tot = sum(r.ms for r in gpu)
    gpu_n = sum(r.c for r in gpu)
    cpu = list(tp.query(f"""
        select s.name, count(*) c, sum(s.dur)/1e6 ms, avg(s.dur)/1e3 us
        from slice s group by s.name order by ms desc limit {top}"""))
    cpu_tot = sum(r.ms for r in cpu)
    print(f"trace: {path}\nspan: {span:.2f} s")
    print(f"GPU kernels: {gpu_n:,} slices, {gpu_tot:.1f} ms total"
          + (f" ({100*gpu_tot/(span*1000):.1f}% of span)" if span else ""))
    if gpu:
        print(f"\n{'GPU kernel':<58}{'count':>8}{'total_ms':>10}{'avg_us':>9}")
        for r in gpu:
            print(f"{(r.name or '?')[:57]:<58}{r.c:>8,}{r.ms:>10.1f}{r.us:>9.1f}")
    # GPU busy/power counters (rocprof-sys/amdsmi) — the "GPU work vs host gaps" discriminator
    try:
        ctr = list(tp.query("""
            select ct.name n, avg(c.value) v, max(c.value) m, count(*) k
            from counter c join counter_track ct on c.track_id = ct.id
            where ct.name like '%GFX Busy%' or ct.name like '%Power%' or ct.name like '%UMC%'
            group by ct.name order by ct.name"""))
    except Exception:
        ctr = []
    if ctr:
        print("\nGPU counters (avg / max over the window):")
        for r in ctr:
            print(f"   {str(r.n)[:44]:<46}{r.v:>10.1f} / {r.m:>7.1f}   (n={r.k})")
    print(f"\nCPU slices (top {len(cpu)}, sum {cpu_tot:.1f} ms):")
    print(f"{'CPU slice':<58}{'count':>8}{'total_ms':>10}{'avg_us':>9}")
    for r in cpu[:top]:
        print(f"{(r.name or '?')[:57]:<58}{r.c:>8,}{r.ms:>10.1f}{r.us:>9.1f}")

if __name__ == "__main__":
    if "--selftest" in sys.argv or len(sys.argv) < 2:
        selftest()
    else:
        t = 25
        if "--top" in sys.argv:
            t = int(sys.argv[sys.argv.index("--top") + 1])
        summarize(sys.argv[1], t)
