# /opt/testkit — measurement toolchain (sibling image v31-dflash:1.44-testkit)

Built ON TOP of prod `v31-dflash:1.43-dot4v12`. Prod is untouched; this image is for windows.

## What actually works on this box (measured, 2026-11-19)

| capability | tool | status |
|---|---|---|
| Python/CPU call stacks | **rocprof-sys** (`--sample`) | ✅ works (launch-wrapped) |
| Python frames only | **py-spy** | ✅ works (needs `CAP_SYS_PTRACE`) |
| GPU busy %, power, temp, UMC | **rocprof-sys** (amdsmi counters) | ✅ works |
| **per-kernel GPU timeline** | **rocprofv3, launch-wrapped** | ✅ **WORKS on gfx906 + torch** — `rocprofv3 --kernel-trace -d DIR -- <cmd>` writes `<pid>_results.db` (SQLite); query with `rocpd_summary.py` |
| per-kernel GPU timeline | rocprofv3 `--attach` | ❌ target has no rocprofiler-register attach thread (irrelevant: launch mode works) |
| per-kernel GPU timeline | torch/kineto | ❌ CPU events only, 0 GPU events (use rocprofv3 instead) |
| step time ladder | `bench_c.py` (gate's own tool) | ✅ the only stable instrument (±0.1 %) |
| kernel correctness/dispatch | `gate_prodlib.py` | ✅ 48-cell bit-exact + dispatch assertion |

**Consequence:** the "GPU work vs host gaps" question is answered by **GFX Busy % over the step window**
(≈100 % ⇒ GPU-bound; ≈60 % at a 50 ms step ⇒ ~20 ms host/gaps) **plus** the CPU call-stack profile,
which names the Python functions burning the host time. Per-kernel attribution is not available live; use
per-op micro-benchmarks (`opbench`) for kernel-level numbers.

## Files
| file | use |
|---|---|
| `bench_c.py` | step-time ladder (per-concurrency TPOT via the proxy) |
| `gate_prodlib.py` | 48-cell bit-exact gate + dispatch assertion on the deployed `.so` |
| `greedy_check.py` | 3 fixed greedy prompt hashes (acceptance A/B for non-bit-exact swaps) |
| `profiled_leg.sh C [out]` | one ladder leg under `rocprof-sys` sampling (CPU stacks + GPU counters) |
| `summarize_trace.py TRACE` | perfetto traces: GPU counters + top CPU slices + span |
| **`rocpd_summary.py DB`** | **rocprofv3 results.db: kernels by name (count/total/mean), HIP API totals, timeline span + GPU-busy fraction** |
| `split_supervisor_profiled.sh` | **prod supervisor copy with per-role engine wrapper hooks** |

## rocprofv3 recipe (the per-kernel route)
```
rocprofv3 --kernel-trace --hip-trace -d /tmp/rp -- <command>     # writes /tmp/rp/<hash>/<pid>_results.db
python3 /opt/testkit/rocpd_summary.py /tmp/rp/*/*_results.db --top 30
```
Gotchas learned the hard way: **do not pass `-o` or `--summary`** (empty run), the output is a **`.db`** not CSVs,
and `--hip-trace` on a big workload produces a very large db (the arg table alone hit ~1 M rows on a toy run) —
for engine legs use `--kernel-trace` only and short generations.

## The engine-wrapper recipe (this is how you profile the *engine*, not the client)
`split_supervisor_profiled.sh` is `split_supervisor.sh` with exactly two lines changed:

```
taskset -c ${CPUS_P:-...} ${ENGINE_WRAP_P:-} vllm serve ... --port 8100 ...
taskset -c ${CPUS_D:-...} ${ENGINE_WRAP_D:-} vllm serve ... --port 8101 ...
```

So an overlay can mount it as the supervisor and set only the decode side:

```yaml
services:
  q27split:
    environment:
      - ENGINE_WRAP_D=/opt/rocm/bin/rocprof-sys-run --sample --trace-gpu --
```

Then the decode engine boots **under the profiler**, producing
`/opt/testkit/../rocprofiler-systems-python3-output/<ts>/perfetto-trace-*.proto`, which
`summarize_trace.py` reduces to GPU-busy + top CPU slices.

## Window recipe
1. `POST :8443/api/models/hold` (blocks until drained; lease 30 min, re-POST = heartbeat renewal).
2. recreate; **wait for `end-to-end gate PASSED`** — the proxy is 000/Bad Gateway for ~5 min after a recreate.
3. `/opt/testkit/profiled_leg.sh 1 /tmp/p1` and `... 4 /tmp/p4`.
4. `python3 /opt/testkit/summarize_trace.py /tmp/p1/*/*/perfetto-trace-*.proto --top 30`
5. release; on lease expiry the orchestrator re-provisions from the base compose (auto-rollback).

## Build

    docker build -t v31-dflash:1.44-testkit tools/testkit

Derived FROM `v31-dflash:1.43-dot4v12` (the deployed prod image). Sibling tag: prod keeps running
1.43-dot4v12. Rebuild it whenever the prod image moves so the toolchain stays aligned.
