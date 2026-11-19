#!/usr/bin/env python3
"""rocpd_summary.py RESULTS.db [--top N]

Summarise a rocprofv3 "rocpd" results database:
  - GPU kernel dispatches: count, total, mean per kernel name (the O3 bucket table)
  - HIP API regions: count, total, mean per API (the host-side picture)
  - timeline span + GPU-busy fraction  <- the "GPU work vs host gaps" number
Table names carry a per-run UUID suffix, so they are discovered from sqlite_master.
"""
import sqlite3, sys

def tables(c):
    return [r[0] for r in c.execute("select name from sqlite_master where type='table'")]

def pick(ts, prefix):
    for t in ts:
        if t.startswith(prefix):
            return t
    return None

def q(c, sql):
    try:
        return list(c.execute(sql))
    except sqlite3.Error as e:
        return [("ERR", str(e))]

def main(db, top=25):
    c = sqlite3.connect(db)
    ts = tables(c)
    kd, ks, rg, st = (pick(ts, "rocpd_kernel_dispatch"), pick(ts, "rocpd_info_kernel_symbol"),
                      pick(ts, "rocpd_region"), pick(ts, "rocpd_string"))
    j = lambda *cols: ", ".join(cols)
    print(f"db: {db}")

    if kd and ks:
        rows = q(c, f"""
            select ks.kernel_name, count(*) n, sum(kd.end-kd.start)/1e6 ms, avg(kd.end-kd.start)/1e3 us
            from {kd} kd join {ks} ks on kd.kernel_id = ks.id
            group by ks.kernel_name order by ms desc limit {top}""")
        tot = q(c, f"select sum(end-start)/1e6, count(*) from {kd}")
        gpu_ms = tot[0][0] or 0; kn = tot[0][1] or 0
        span = q(c, f"select (max(end)-min(start))/1e9 from {kd}")
        print(f"kernels: {kn:,} dispatches, {gpu_ms:.1f} ms total")
        print(f"\n{'kernel':<58}{'count':>8}{'total_ms':>10}{'avg_us':>9}")
        for r in rows:
            print(f"{str(r[0])[:57]:<58}{r[1]:>8,}{r[2]:>10.1f}{r[3]:>9.1f}")
        if span and span[0][0]:
            print(f"\nkernel timeline span: {span[0][0]:.2f} s | GPU-busy fraction: {100*gpu_ms/(span[0][0]*1000):.1f}%")

    if rg:
        cols = [r[1] for r in c.execute(f"PRAGMA table_info({rg})")]
        name_col = "name_id" if "name_id" in cols else ("region_name_id" if "region_name_id" in cols else None)
        if name_col and st:
            rows = q(c, f"""
                select s.string, count(*) n, sum(r.end-r.start)/1e6 ms, avg(r.end-r.start)/1e3 us
                from {rg} r join {st} s on r.{name_col} = s.id
                group by s.string order by ms desc limit {top}""")
            tot = q(c, f"select sum(end-start)/1e6, count(*) from {rg}")
            print(f"\nHIP API regions: {tot[0][1]:,} calls, {tot[0][0] or 0:.1f} ms total")
            print(f"{'api':<58}{'count':>8}{'total_ms':>10}{'avg_us':>9}")
            for r in rows:
                print(f"{str(r[0])[:57]:<58}{r[1]:>8,}{r[2]:>10.1f}{r[3]:>9.1f}")
        else:
            print(f"\nregion table columns: {cols[:10]}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    t = 25
    if "--top" in sys.argv:
        t = int(sys.argv[sys.argv.index("--top") + 1])
    main(sys.argv[1], t)
