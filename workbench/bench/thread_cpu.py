#!/usr/bin/env python3
"""thread_cpu.py — attribute host CPU to threads without perf.

Why: `perf_event_paranoid=2` blocks unprivileged perf on this box, and the NixOS perf wrapper cannot find a
matching kernel perf binary. But the step is host-bound (784 % CPU during decode) and we need to know WHICH
threads burn it, because that picks the fix:
    * the 4 TP workers' main threads   -> Python/orchestration between graph pieces
    * NCCL/RCCL helper threads         -> collective staging
    * one or two threads only          -> a serialised critical path (sync), not throughput work
    * the API server thread            -> detokenisation / SSE overhead

Reads /proc/<pid>/task/*/stat twice and reports per-thread CPU deltas as % of one core.

Usage: thread_cpu.py <interval_s> <pid> [pid ...]
"""
import sys
import time


def snapshot(pids):
    out = {}
    for pid in pids:
        try:
            import os
            tids = os.listdir(f"/proc/{pid}/task")
        except (FileNotFoundError, PermissionError):
            continue
        for tid in tids:
            try:
                with open(f"/proc/{pid}/task/{tid}/stat", "rb") as f:
                    raw = f.read().decode("ascii", "replace")
                comm = raw[raw.index("(") + 1: raw.rindex(")")]
                rest = raw[raw.rindex(")") + 2:].split()
                # after comm: state is field 3; utime=field 14, stime=field 15 -> indices 11,12 here
                utime, stime = int(rest[11]), int(rest[12])
                out[(pid, int(tid))] = (comm, utime + stime)
            except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
                continue
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    interval = float(sys.argv[1])
    pids = [int(x) for x in sys.argv[2:]]
    hz = 100  # USER_HZ

    a = snapshot(pids)
    time.sleep(interval)
    b = snapshot(pids)
    if not a or not b:
        print("no samples — pids unreadable")
        return 1

    rows = []
    total = 0.0
    for key, (comm, t1) in b.items():
        if key not in a:
            continue
        d = t1 - a[key][1]
        if d <= 0:
            continue
        cpu = 100.0 * d / hz / interval
        total += cpu
        rows.append((cpu, key[0], key[1], comm))

    rows.sort(reverse=True)
    print(f"interval {interval:.1f}s   threads sampled {len(rows)}   total CPU {total:.0f} % "
          f"(= {total/100:.1f} cores)")
    print(f"{'cpu%':>7s} {'pid':>8s} {'tid':>8s}  comm")
    for cpu, pid, tid, comm in rows[:20]:
        print(f"{cpu:7.1f} {pid:8d} {tid:8d}  {comm[:40]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
