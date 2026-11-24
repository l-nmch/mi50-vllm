# disagg — disaggregated prefill/decode on 4× MI50

Serve one big model across four MI50/MI60 cards as two cooperating engines instead of one:

```
client ──▶ disagg proxy :8500 ──▶ prefill engine :8100  (TP2, GPUs 0,1)
                                └▶ decode  engine :8101  (TP2, GPUs 2,3)
                                        ↕ KV handoff
                          Mooncake store  :50051 master + :50052 client
                          (DRAM segment, optional disk L2)
```

Prefill is compute-bound and decode is bandwidth-bound, so splitting them lets each pair of cards be tuned
for its job. The KV handoff between them goes through Mooncake, which doubles as an L1/L2 cache.

**If you only want to serve a model on four cards and don't care about the split, use `single/serve-tp4.sh`
instead** — one engine, much less moving parts.

## What you need

- 4× MI50 or MI60 (gfx906), 32 GB each, and a ROCm driver with `/dev/kfd`
- The engine image (`DISAGG_IMAGE` in your env file) built from this fork — see
  `images/v31-dflash/Dockerfile.kernels`
- Weights: a GPTQ gs128 checkpoint in `/models`. W4A8 and INT8 W8A8 both work; see the two profiles
- Enough host RAM for the Mooncake DRAM segment (48 GB by default), and optionally a disk tier

## Setup

The committed profiles are templates. Create your box-local copy first:

```bash
cp env/w4a8.env.example env/w4a8.env
$EDITOR env/w4a8.env          # set MODELS_DIR, CACHE_DIR, LOGS_DIR for this machine
```

`env/*.env` is gitignored on purpose — it carries host paths. `env/*.env.example` is what ships.


```bash
cd disagg
$EDITOR env/w4a8.env     # your host paths: MODELS_DIR, SATA_DIR, CACHE_DIR, LOGS_DIR, DISAGG_IMAGE
./setup.sh --check       # read-only preflight; must exit 0
docker compose --env-file env/w4a8.env up -d
```

The boot takes 5-8 minutes (prefill, a deliberate stagger, decode, then a boot gate that sends real requests
before traffic opens). Watch `docker logs -f q27split`. When it passes you will see:

```
[gate] PASS — this boot may serve traffic
[gate] KV tokens: <N>
```

Then:

```bash
curl -s -X POST http://127.0.0.1:8500/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-27B","prompt":"The capital of France is","max_tokens":16}'
```

## Profiles

| profile | target | notes |
|---|---|---|
| `env/w4a8.env` **(default)** | W4A8 GPTQ G128 | the current production quant |
| `env/w8a8.env` | INT8 GPTQ W8A8 | the config the dot4 kernels were tuned for |

Both run the same compose file and the same image; only the env file changes.

## Driving it with an external orchestrator

An external tool may drive this stack; the entire interface is this compose file, the service
`q27split`, and ports 8500/8100/8101. There is no library to import, no API, and no state file in
this repo. The invocation is exactly:

```bash
docker compose --env-file env/w4a8.env -f compose.yml up -d q27split
docker compose --env-file env/w4a8.env -f compose.yml stop q27split
docker logs -f --tail 0 q27split
```

The env file is the only configuration surface.

## Regular (non-disaggregated) serving

`single/serve-tp4.sh` runs one engine on all four cards — the TP4 single-engine path, with optional DFlash2
speculative decoding (`SPEC=1`). `single/champ_ladder.sh` is the canonical benchmark for that topology, so your
numbers stay comparable to the recorded ones.

## Is it working?

`AGENTS.md` in this directory is the full operator guide: preflight, verification, a symptom→cause table, and
the traps. The short version:

- the gate verdict is in `docker logs q27split` (`grep '[gate]'`), **never** in the supervisor log
- a 200 from `/health` is not proof — send a completion
- `Memory Fault` lines or climbing `restarts` mean stop and read the engine log
- the KV pool **grows on the second boot of a config** while the sizer learns its real graph footprint; that is
  the fix working, not a regression

## Layout

```
compose.yml                    3 services, one image
env/{w4a8,w8a8}.env            profile knobs + host paths
setup.sh                       preflight (--check), read-only
split_supervisor.sh            starts both engines, runs the gate, opens the proxy
mooncake_connector_proxy.py    the P/D router on :8500
boot_gate.sh                   traffic gate: KV band, upstream probe, end-to-end rungs
warmup.sh                      per-shape warmup
mooncake_disagg.json           KV connector config
mi50-p2p-check.sh              PCIe/P2P capability probe — run this first on a new board
single/serve-tp4.sh            regular TP4 serving
single/champ_ladder*.sh        the canonical benchmarks
AGENTS.md                      operator guide (start here if you are an agent)
```

The gfx906 Python overlays (KV auto-sizer, FA gather fixes) and the W4A8 kernels are **in the image**, not
bind-mounted from this directory — the `.so` and its loader are ABI-locked and must never desync.
