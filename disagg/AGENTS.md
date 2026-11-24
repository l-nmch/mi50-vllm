# AGENTS.md — `disagg/` (agent-guided setup and operation)

Scope: **this directory only.** It is the standalone serving layer. The vLLM source around it has its own
`AGENTS.md` at the repo root, which governs code contributions to the fork — read that one before touching
`vllm/`, `csrc/` or `bench/`.

You are being asked, in practice, to do one of two things:

1. **Set up and run the disaggregated split on a human's box**, then prove it works.
2. **Diagnose a split that does not come up.**

Both are covered below. Every command is meant to be run from this directory.

---

## 0. Never claim success without evidence

The failure mode that wastes the most human time is an agent reporting "the stack is up" because a command
exited 0. A vLLM boot takes **5-6 minutes to reach the gate**, and several failure modes leave the container
running and unhealthy. Before you say anything is working, you must have:

- `setup.sh --check` exiting 0 (preflight, see §1)
- a `[gate] PASS` line from **`docker logs q27split`** (§3) — this is the only authoritative verdict
- an actual 200 from the API with a real completion (§3)

Paste the commands and their output into your report. Do not summarise from memory.

---

## 1. Preflight — before booting anything

```bash
cd disagg
./setup.sh --check                 # default profile: env/w4a8.env
./setup.sh --check env/w8a8.env    # or the other profile
```

This is read-only and takes seconds. It verifies the cards, the image contents (both mooncake binaries and all
three kernels), the W4A8 loader state, the weights, the serving files, compose validity, host dirs, and whether
the ports are free.

- **Any FAIL → stop.** Fix it or ask the human. Do not "try booting anyway".
- **WARNs are advisory.** "port already listening" usually means the stack is already up; check before
  recreating it.
- `env/w4a8.env` is the default. If the human has not edited the host paths in it, the models/SATA/cache/logs
  roots are almost certainly wrong for their machine — ask which they are.

Do not edit `env/*.env` to work around a FAIL without saying so; the paths and the image tag are the human's
decision.

---

## 2. Boot

```bash
docker compose --env-file env/w4a8.env up -d
docker compose --env-file env/w4a8.env ps
```

Three services start, **all from one image**: `mc-master`, `mc-client`, `q27split`. Ordering is enforced by
`depends_on`; the engines start last, after a deliberate stagger (NCCL/PLX init).

Then wait. **Do not poll the API in a tight loop and conclude it is broken after 2 minutes.** The boot goes:
prefill ready → stagger → decode → boot gate (KV band + upstream probe) → end-to-end gate through the proxy →
traffic opens. Expect **5-8 minutes**, longer on a first boot with a cold compile cache.

Watch it properly:

```bash
# progress (human-readable, one line per phase)
tail -f "$(ls -t ${LOGS_DIR:-/path/to/logs}/supervisor-*.log | head -1)"
```

---

## 3. Verify — the only trustworthy checks

**The gate verdict lives in the container log, not the supervisor log.** This is the single most common
misdiagnosis: the supervisor can look healthy while the gate has refused to open traffic.

```bash
docker logs q27split 2>&1 | grep -a '\[gate\]' | tail -15
```

You want:

```
[gate] rung 2048: served · TTFT ... ms · TPOT ... ms
[gate] rung 8192: served · ...
[gate] PASS — this boot may serve traffic
[gate] proxy /health 200 (:8500)
[gate] proxy ready:true
[gate] KV tokens: <N>
```

`[gate] REFUSED` is not a crash. It means one of the boundaries failed — read the line immediately before it:

| line | meaning | action |
|---|---|---|
| `FAIL: KV <N> above required maximum <max>` | the sizer produced a pool bigger than `GATE_KV_MAX` | see the KV note in §5 before touching anything |
| `FAIL: KV <N> below required minimum <min>` | the pool is too small — usually a weights/util problem | check `MAXLEN`, `KV_UTIL_*`, and that the model loaded at the expected size |
| `no 'GPU KV cache size' line in the log` | the engine never got far enough to size KV | read the engine log; this is a boot failure, not a gate failure |

Then prove traffic actually flows:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -m 30 http://127.0.0.1:${PORT:-8500}/health
curl -s -m 120 -X POST http://127.0.0.1:${PORT:-8500}/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-27B","prompt":"The capital of France is","max_tokens":16}'
```

A 200 from `/health` alone is **not** proof — it answers before the engines can generate. Send the completion.

---

## 4. Basic testing and diagnostics

From `disagg/single/`:

```bash
./champ_ladder.sh            # the canonical benchmark (TP4). Long; needs the box to yourself.
```

For day-to-day health, in `q27split`:

```bash
docker exec q27split env | grep -E '^(MODEL|SPEC_P|SPEC_D|KV_P|KV_D)='   # what is actually running
docker logs q27split 2>&1 | grep -ac 'Memory Fault'                     # must be 0
docker inspect q27split --format 'restarts={{.RestartCount}}'            # must be 0
curl -s http://127.0.0.1:8101/metrics | grep -E 'spec_decode_num_(draft|accepted)_tokens_total'
```

That last one only returns data when spec decode is on. **Acceptance on bench prompts is not acceptance on
real traffic** — say which one you measured.

Symptom table:

| symptom | look at | usually means |
|---|---|---|
| container up, `/health` 000 | `docker logs q27split \| grep '\[gate\]'` | gate refused, or the proxy never started |
| `Memory Fault` lines | engine log in `LOGS_DIR` | kernel path faulting — check the W4A8 loader (§5), not the model |
| `restarts` climbing | engine log | boot-time OOM or a missing kernel `.so` |
| gate passes, requests hang | engine log `generation throughput` lines | the engine is generating but the request path is stalled — check the store tier, not the kernels |
| KV jumped a lot after a restart | §5 | expected: the sizer learned its real graph footprint |
| `no space left on device` on the SATA array | `df -h "${SATA_DIR}"` | the store tier wrote without its caps — see `MOONCAKE_OFFLOAD_*` in `compose.yml` |

---

## 5. Traps that cost real time

- **The KV sizer self-corrects across boots.** The first boot of a new config has no measured cudagraph
  footprint, so it reserves a conservative fallback and produces a smaller pool. It then persists the real
  number, and the *next* boot of the same config produces a much larger pool. A big KV jump after a restart is
  the fix working, not a regression — but the jump can exceed `GATE_KV_MAX` and refuse the boot. Compare the
  provenance in the sizing line (`measured-actual` vs `unmeasured->margin floor`) before concluding anything.
- **`GATE_KV_MAX` is a tripwire, not a target.** It exists because the auto-sizer has silently produced bad
  pools before. Raise it only with a reason, and record the reason in the env file.
- **The W4A8 loader must carry `Mact`.** The `.so` and its loader are ABI-locked: an old loader against the
  new kernel passes `N` where `Mact` is expected and writes past the output buffer. `setup.sh --check` fails
  if the importable loader lacks it. If a stale copy exists under `/opt/gfx906-overlays`, it is harmless
  **only** while that directory is off `sys.path` — verify rather than assume.
- **Do not import `vllm` in a GPU-less `docker run`** to inspect it. Importing queries the device and fails.
  Grep the file, or exec into the running container.
- **Never pick engine logs with `ls -t` right after a boot.** The new log does not exist for the first tens of
  seconds, so you silently read the *previous* boot. Touch a marker before `up` and use `find -newer`.
- **One image.** `mc-master` and `mc-client` use the same tag as the engines. Do not introduce a second
  mooncake image; the engine image already ships both binaries.
- **Do not set `GMU`/`GMU_D`.** They are not read by the supervisor (only `KV_P`/`KV_D` are interpolated), and
  setting them misleads the next reader.
- **Never benchmark while a human is using the box.** The numbers are worthless and you degrade their session.
  Ask first.

---

## 6. If you run llama-dev

This stack is deliberately independent of it, and must stay that way: the serving path contains **no**
llama-dev, llama-swap or `:8443` code (comments may mention them; `setup.sh --check` strips comments before
checking). If llama-dev is present it drives this same compose file and needs nothing else:

- start: `docker compose --env-file env/<profile>.env -f <repo>/disagg/compose.yml up -d q27split`
- stop: `docker compose --env-file env/<profile>.env -f <repo>/disagg/compose.yml stop q27split`
- proxy: `http://127.0.0.1:8500`

Keep the service name `q27split`, the ports, and followable `docker logs` — other tooling assumes them.

---

## 7. When to stop and ask

Ask the human rather than guessing when:

- `setup.sh --check` fails on **cards, the image, or the weights** — those are their machine and their build.
- the gate refuses and the cause is a boundary value you would have to *change* (`GATE_KV_MAX`, `MAXLEN`,
  `KV_UTIL_*`) — that is a policy decision with a memory-safety consequence.
- a benchmark lands well below the recorded champion — report the number and the config, do not start tuning.
- anything requires editing `env/*.env` host paths, the image tag, or pushing to a remote.
