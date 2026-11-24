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

## Setup dialogue — ask these, do not assume

Work through this with the user before touching the compose. Each answer maps to specific
variables; the defaults are the reference production configuration.

1. **How many MI50s, and which cards for each role?** → `GPU_P` / `GPU_D`.
   Default: 2 cards prefill, 2 cards decode. A 4-card box is `GPU_P=0,1`, `GPU_D=2,3`.
2. **What context length do you need?** → drives the KV target, and therefore `KV_UTIL_P` / `KV_UTIL_D`.
   262k is what the defaults are tuned for; a 32k target wastes most of a card if left alone.
3. **VRAM budget — accept the baseline or set it?** → `KV_UTIL_P` (default `0.92`) and
   `KV_UTIL_D` (default `0.95`). These are fractions of the card the KV pool may claim, not bytes.
   Explain plainly: the remaining ~5-8 % is weights, graph capture and FA workspace, and it cannot
   be reclaimed. Setting `1.0` does not add KV, it makes the boot gate refuse.
4. **Do you want disk-backed L3 staging — yes or no?** → default **yes**, because that is what
   production runs. Ask, do not silently choose.
5. **If yes: how much disk?** → `OFFLOAD_TOTAL_BYTES` (default `1342177280000`, 1.34 TB) and
   `DISK_STAGING_RATIO` (default `0.25`). Sizing rule: the staging area must exceed one full
   request's KV at the target context, or a single long prompt has nowhere to land and the
   transfer stalls until `MOONCAKE_ABORT_TIMEOUT`.

### What the baseline actually is

The values in `disagg/compose.yml` **are** the reference production configuration: two roles,
two cards each, `k8v4` KV, 1.34 TB disk staging, `KV_UTIL` 0.92/0.95, gate ladder `2048,8192`.
Any user who accepts every default gets the setup that runs daily.

**Known gap, state it honestly:** "no disk staging at all" is **not validated**. Setting
`OFFLOAD_TOTAL_BYTES` very small keeps everything in the local buffer, but a true diskless mode
has not been tested end to end. If the user says no to storage, say that this path is untested
rather than claiming it works.

---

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

### The P2P gate — mandatory, before `setup.sh` even matters

This fork does not run without working PCIe P2P between the MI50s. P2P is not a performance
knob here: it is the data path that tensor-parallel shards use to talk to each other. If it is
broken, the engine will not produce correct output and may appear to hang during load.

**Run this before anything else, and do not proceed past a failure:**

```bash
./disagg/mi50-p2p-check.sh --deep
```

| result | meaning | action |
|---|---|---|
| exit 0 and `DEEP-OK` | byte-exact GPU→GPU copy verified | **proceed** |
| exit 0, `GATES PASS, transfer UNVERIFIED` | gates pass, no byte-level proof | **re-run with `--deep`** and get `DEEP-OK` before proceeding |
| exit 1, `P2P BLOCKED` | a hardware / BIOS / kernel gate fails | **STOP** — fix the failing gate |
| exit 2 | no MI50s found | **STOP** |

Each `FAIL` line prints its own remedy. The gates that most often fail on MI50 hardware:

- `amdgpu` module parameter `pcie_p2p=Y` (`/sys/module/amdgpu/parameters/pcie_p2p`)
- IOMMU flags on the kernel command line (`amd_iommu=on`, or `intel_iommu=on iommu=pt` on an Intel/X99 board)
- the kernel's p2pdma whitelist accepting the PCIe bridge above the cards
- `rocm-smi --showtopoaccess` reporting `True` for every pair
- ACS redirection breaking peer access (see `DByte308/mi50-p2p-fixes`, which is the reference for this)

**Agent rule: if the preflight fails, stop and report it.** Do not start the compose, do not
"try anyway", do not work around it. A box that fails P2P cannot serve this model, and every
downstream step will produce confusing symptoms instead of a clear error.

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

---

## Environment reference — every variable the compose reads

All 69 are listed here. Defaults shown are the compose defaults; set them in `env/<profile>.env`,
`env/local.env`, or the shell. Group 1 is what you must change; the rest have working defaults.

### 1. Hardware — the four cards

| var | default | meaning |
|---|---|---|
| `GPU_P` | `0` | comma list of card IDs for the **prefill** role |
| `GPU_D` | `1` | comma list of card IDs for the **decode** role |
| `CPUS_P` / `CPUS_D` | `24-47` | CPU set for each engine (pin to the NUMA node of its cards) |
| `CPUS_PROXY` | `0-7` | CPU set for the proxy |
| `CPUSET_ENGINE` | `16-47` | CPU set for the store/engine containers |
| `CPUSET_STORE` | `0-15` | CPU set for the Mooncake store |

Two cards per role is the reference topology. A four-card box splits 0,1 → prefill and 2,3 → decode.
On a 64-thread box each card usually owns one CCD (8 cores); confirm with `lscpu -e`.

### 2. Model

| var | default | meaning |
|---|---|---|
| `MODEL_ID` | (profile) | path **inside** the container, e.g. `/models/Qwen3.8-27B-GPTQ-Int4` |
| `MODELS_DIR` | `/models` | host dir mounted to `/models`, read-only |
| `CACHE_DIR` | `./cache` | host dir for compiled-graph and sizer caches |
| `LOGS_DIR` | `./logs` | host dir for engine logs |

### 3. Engine shape

| var | default | meaning |
|---|---|---|
| `SEQS_P` / `SEQS_D` | `8` / `16` | max concurrent sequences per role |
| `MAXBATCH_P` / `MAXBATCH_D` | `4096` / `2048` | max batched tokens per step |
| `KV_UTIL_P` / `KV_UTIL_D` | `0.92` / `0.95` | fraction of the card the KV pool may claim |
| `LONG_PREFILL_P` | `8192` | prefill length above which the long path is used |
| `STAGGER` | `0` | seconds to wait between starting the two roles |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | use the v2 runner (leave on) |
| `VLLM_GFX906_BANNER` | `1` | print the gfx906 banner (harmless; `0` to silence) |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | `TRUE` | required for the Triton FA path |

`KV_UTIL_*` is a *fraction*, not bytes. The sizer turns it into a token count. Pushing it to
`1.0` does not give you more KV — it makes the boot gate refuse, because the non-KV terms
(weights, graph capture, FA workspace) still have to fit.

### 4. KV codec

| var | default | meaning |
|---|---|---|
| `GFX906_FA_KV_SLOT` | `k8v4` | KV cell format. `k16v16` (1024 B) / `k8v16` (784) / `k8v8` (544) / `k8v4` (416) per head-token. Legacy words `off`/`fp16`/`int8`/`q4` accepted. **Unset means `k16v16` — no packing.** |

### 5. Mooncake — the disaggregation transport

Mooncake moves KV from the prefill cards to the decode cards over RDMA. It is **baked into the
image** (`mooncake_master`, `mooncake_client`, `mooncake_http_metadata_server` in `/usr/local/bin`,
plus the `mooncake` python module) — there is nothing to build or install.

Three processes, and the compose brings up all three:

- **store** (`entrypoint: mooncake_master`) — the KV staging store
- **proxy** (`mooncake_connector_proxy.py`) — the front door both engines talk to
- **engines** — each loads `mooncake_connector.py` via `MOONCAKE_CONFIG_PATH`

| var | default | meaning |
|---|---|---|
| `MOONCAKE_CONFIG_PATH` | `/mc/mooncake.json` | connector config, bind-mounted from `mooncake_disagg.json` |
| `MC_RPC_TIMEOUT_MS` | `10000` | RPC timeout between connector and store |
| `MOONCAKE_ABORT_TIMEOUT` | `7200` | seconds before an in-flight transfer is aborted |
| `OFFLOAD_TOTAL_BYTES` | `1342177280000` | total size of the disk-backed staging store (1.34 TB) |
| `DISK_STAGING_RATIO` | `0.25` | fraction of the staging disk the engine may use |
| `ENGINE_OFFLOAD_BUFFER_BYTES` | `4294967296` | per-engine offload ring (4 GiB) |
| `OFFLOAD_LOCAL_BUFFER_BYTES` | `1342177280` | store-side local buffer (1.28 GiB) |

Store internals — only touch these if you are chasing eviction behaviour:

| var | default |
|---|---|
| `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` | `/data/file_storage` |
| `MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR` | `bucket_storage_backend` |
| `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES` | `${OFFLOAD_TOTAL_BYTES}` |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE` | `${OFFLOAD_TOTAL_BYTES}` |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES` | `${OFFLOAD_TOTAL_BYTES}` |
| `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY` | `fifo` |
| `MOONCAKE_OFFLOAD_DISK_EVICTION_HIGH_WATERMARK_RATIO` | `0.85` |
| `MOONCAKE_OFFLOAD_DISK_EVICTION_LOW_WATERMARK_RATIO` | `0.75` |
| `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | `${OFFLOAD_LOCAL_BUFFER_BYTES}` |
| `MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_TTL_MS` | `30000` |
| `MOONCAKE_OFFLOAD_CLIENT_BUFFER_GC_INTERVAL_SECONDS` | `1` |
| `VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO` | `${DISK_STAGING_RATIO}` |

**Sizing rule:** the staging store must exceed one full request's KV at your target context,
otherwise a single long prompt has nowhere to land and the transfer stalls until
`MOONCAKE_ABORT_TIMEOUT`. The 1.34 TB default assumes a 262k context.

### 6. Transport / collectives

| var | default | meaning |
|---|---|---|
| `NCCL_SOCKET_IFNAME` | `lo` | NIC for NCCL. **Set to your real interface** for multi-node; `lo` is correct for one box |
| `NCCL_P2P_LEVEL` | `SYS` | P2P level; `SYS` for xGMI-connected cards |
| `NCCL_IB_DISABLE` | `1` | no InfiniBand on these cards |
| `GLOO_SOCKET_IFNAME` | `lo` | same, for the gloo control plane |
| `SEGMENT_SIZE` | `1048576` | transfer segment size |
| `MMAP_ARENA_BYTES` | `1073741824` | shared-memory arena for the connector |
| `EXEC_TIMEOUT` | `600` | per-request engine timeout |

### 7. Boot gate

| var | default | meaning |
|---|---|---|
| `GATE_KV_MIN` | `250000` | fail the boot if the KV pool is below this |
| `GATE_LADDER` | `2048,8192` | prompt sizes the gate exercises before allowing traffic |
| `POST_GATE_LADDER` | `2048` | ladder re-run after the gate passes |

The gate exists because the auto-sizer has silently produced bad pools before. If it refuses,
read the printed KV number and the cap — do not just raise the cap.

### 8. Custom allreduce — off by default

The CAR lane is legacy and **disabled**; these exist only so old launchers still parse.

`CAR_CAP_MODE`, `CAR_D`, `CAR_DEBUG`, `CAR_EAGER`, `CAR_SHM` — leave unset.
`VLLM_W4A8_GEMV_MAX_M` (default `8`) belongs to the W4A8 kernel, not CAR: GEMV for m≤8,
rows kernel 9..64, per-group GEMM above. `=0` disables the GEMV and rows paths.
