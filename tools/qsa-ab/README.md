# tools/qsa-ab — the QSA / Flash-Next A/B harness

Proves the gfx906 QSA top-k guard that `qa` ships in `vllm/models/qwen4_exp/amd/ops/qsa.py`:

```
_TOPK_KERNEL_MAX_WIDTH = 8192      # _C.top_k_per_row_decode is verified only to here;
                                   # 12288 and 16384 raise `illegal memory access`
block_topk <= 8192  -> tuned kernel
block_topk >  8192  -> _reference_block_ranks   (correct, untuned)
```

`mi50-vllm:rc2` / `2.0.0` (`e5fa9c963bcf`) never got that guard: the retired base recipe COPYed a
2026-11-22 overlay snapshot over the installed QSA, so the port that landed 2026-11-24 is dead code
in those images. `mi50-vllm:2.1-qsa` (`6a2ab0a217c2`) ships the tree's files and asserts them at
build time.

## Files

| file | what it is |
|---|---|
| `qsa_ab3.sh` | one arm of the A/B. `./qsa_ab3.sh qsa21` (image `mi50-vllm:2.1-qsa`, :8792) or `./qsa_ab3.sh rc2` (:8791). Boots, waits for `Application startup complete`, sends a short and a ~80k-token prompt, greps the evidence, removes its container. |
| `config-fullctx.json` | the trigger config: `text_config.indexer_budget = 262144` (= `max_position_embeddings`). Bind-mounted read-only over `/model/config.json`; the model directory on disk is never edited. |
| `flatten.sh` | produces `mi50-vllm:2.0.0-flat` — export\|import of `2.0.0` with the container config reconstructed from `docker inspect` and diffed for parity. It is `2.1-qsa`'s parent; see the reproducibility warning below. |
| `window-*.log` | per-window harness output from the 2026-12-01 session (all five). |
| `qsa21-<stamp>.log` | one raw engine log (the 22:36Z window — the failing frame quoted in the wiki comes from it). |

Logs larger than ~2 MB stay on the box; none were.

## Preconditions — this harness expects prod to be DOWN and does not touch it

```bash
systemctl --user is-active llama-dev      # must print: inactive
ss -ltnp | grep :8443                     # must show nothing
docker ps --filter name=q27split          # must show nothing (stopped is not enough)
rocm-smi --showmeminfo vram               # every card < 1 GiB, two samples 5 s apart
```

The service is stopped by **Brad, by hand** — `systemctl --user stop llama-dev` has hung for 420 s
and taken the SSH session with it. If a stopped `q27split` container is still holding the cards,
`docker stop -t 30 q27split` is the one sanctioned exception; nothing else about prod is ours.
**Nothing is started again at the end.** Prod down is the correct end state of a window.

The reason for this shape: llama-dev's acquire/restore cycle cost more than it protected. In
`job-000036` the window was acquired at `21:11:14` and the *previous* job's restore started
`q27split` at `21:11:17` — three seconds later — so the harness found the cards filling under it
and refused to boot (`cards did NOT come free`). That refusal is correct behaviour; the acquire was
not trustworthy.

## The exact boot line

```bash
docker run -d --name qsa-ab-qsa21 \
  --network host \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc=host --cap-add=SYS_NICE --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  -v /srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4:/model:ro \
  -v config-fullctx.json:/model/config.json:ro \
  -v /srv/models/ple-quant-ours:/ple:ro \
  -v /srv/patch-stage/ship/transformers/configuration_utils.py:/usr/local/lib/python3.12/dist-packages/transformers/configuration_utils.py:ro \
  -v /srv/patch-stage/ship/vllm/models/qwen4_exp/amd/ple_layer.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/ple_layer.py:ro \
  -v /srv/patch-stage/ki/mtp_dense.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/mtp.py:ro \
  -v /srv/patch-stage/ki/int_wna16_gfx906.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/oracle/int_wna16.py:ro \
  -e TRITON_CACHE_DIR=/root/.triton/cache -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 \
  -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload-qsa21.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 -e PLE_OFFLOAD_ANON=1 \
  -e VLLM_MTP_DENSE=1 -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE -e VLLM_USE_V2_MODEL_RUNNER=1 \
  mi50-vllm:2.1-qsa \
  vllm serve /model \
    --served-model-name q38fn \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.90 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}' \
    --skip-mm-profiling --trust-remote-code \
    --host 0.0.0.0 --port 8792
```

No `--rm` on the engine container: a crashed engine must survive so `docker logs` can still read
the fault. The script's `trap` removes it on every exit path.

## Why those numbers (the history)

| knob | tried | why it changed |
|---|---|---|
| `--gpu-memory-utilization` | 0.93 → **0.90** | 0.93 is what `flashnext_min_137.sh` used; 0.90 is the runbook value (`boot_flashnext.sh` `UTIL`) and the documented "lower it if init OOMs" setting in the archived `_serve_qsa_flash_gfx906.sh` launcher (the inductor prefill buffer wants headroom) |
| `--max-num-batched-tokens` | 1600 → 512 → **1632** | 1600 was `flashnext_min_137.sh`'s; 512 was my attempt to shrink the per-layer QSA buffer (300 MiB → 96 MiB, freeing 2.39 GiB/card) and it changed nothing; 1632 is the runbook value (`boot_flashnext.sh` `BATCH`) |

Both are the runbook's numbers, not tuned to a failure.

## Trigger derivation

```
indexer_qsa.py:145   token_topk = addressable_token_topk(indexer_budget, compress_ratio, max_model_len)
ops/qsa.py:856/995   block_topk = token_topk // compress_ratio
ops/qsa.py:951       block_topk <= 8192 -> tuned kernel ; else -> _reference_block_ranks

stock    budget 2048            -> block_topk    512   (guard never fires)
fullctx  budget 262144 = maxpos -> addressable 65536 -> token_topk 65536 -> block_topk 16384
```

`width = min(block_topk, columns)` and `columns = ceil(seq_len / compress_ratio)`, so the reference
selection only runs at its full 16384 width when `seq_len > 4 × 16384 = 65,536` tokens. Hence an
~80k-token prompt, not merely "a long one".

## ✅ THE WORKING RECIPE (2026-12-02) — `brad_working_cmd.sh`

**This is the one that boots and serves.** Everything else in this directory is diagnostic scaffolding
around it. `brad_working_cmd.sh` is Brad's known-good Flash-Next command with the `/srv` paths mapped.

```
image            hermesbradgharrison/vllm-gfx906:1.37
mounts           model + /ple (int4 sidecar) + caches + optionally the three tree QSA files
                 NO ple_layer.py / int_wna16 / mtp overlays — the image carries them
flags            TP4, EP, float16, mamba float32, maxlen 262144, seqs 10, MBT 512,
                 gmu 0.93, MTP k=3, capture [4..40] FULL, CAR on,
                 --shm-size=32g  (NOT --ipc host), NO PYTORCH_CUDA_ALLOC_CONF
```

Two env knobs the recipe needs on this box:

| knob | why |
|---|---|
| `SHM_PRIVATE=1` | uses `--shm-size=32g` instead of `--ipc host`. `/dev/shm` holds 411 stale root-owned `nccl-*`/`psm_*` segments (no sudo to remove them), and the engine then loops `shm_broadcast.py:812 No available shared memory broadcast block` forever with the container `Up` and no error. |
| `MBT=512` | the 16384-wide QSA output buffers cost `MBT × 65539 × 4 B × 12 layers`; at MBT 1600 that is 4.69 GiB/card and KV starves (`3.68 GiB KV needed > 1.23 GiB available`). At 512 it is 1.50 GiB and the boot fits. **`block_topk` is unaffected** — it depends only on `indexer_budget` and `max_model_len`. |

Result (image 1.37 + the three tree QSA files + `indexer_budget 262144`):

```
READY 546 s · KV 359,790 tokens · PleOffload registered ×4
(Worker_TP0_EP0) WARNING [qsa.py:964] QSA selection width 16384 is beyond the top-k kernel's
                 verified ceiling (8192); using the reference selection path (correct, but untuned).
request: 103,312 prompt tokens, 64 decode steps, 9.54 s, coherent output
illegal memory access 0 · HSA 0 · hipErrorInvalidValue 0 · OutOfMemoryError 0
```

**Do not mount the repo's `ple_layer.py`.** The image has `Qwen4ExpNGramEmbedding(PleOffloadLayer)`;
the repo tree has `Qwen4ExpNGramEmbedding(nn.Module)` under the same name, and
`vllm/v1/ple_offload/connector.py:188` requires the former — mounting the tree copy forces
`RuntimeError: … the model has no PleOffloadLayer`. That overlay is what broke the first eight boots.

## Result of the 2026-12-01 run (llama-dev stopped, plain docker)

Every attempt failed during **weights formatting**, never in the QSA selection:

| window | config | rc2 | 2.1-qsa |
|---|---|---|---|
| 20:32 (llama-dev) | fullctx 16384 | OOM `amd/qsa.py:421` `torch.empty(1600, 262147)` = 1.56 GiB/layer — the stale overlay has **no** `addressable_token_topk` | OOM, 200 MiB short; cap logged |
| 20:51 | 12288 | OOM `int_wna16.py:1800` repack 400 MiB | OOM, same frame |
| 21:11 | 12288 + mounts | no data — restore raced the window | — |
| 21:19 | 12288 + mounts | OOM, same frame | OOM, same frame |
| 21:37 | 12288, MBT 512 | OOM, same frame | OOM, same frame 800 MiB |
| **22:36 (this one)** | **fullctx 16384, gmu 0.90, MBT 1632** | **not run** (2.1-qsa never booted) | **OOM `int_wna16.py:1801/1828` after 4m39s** |

Final failure, verbatim:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 200.00 MiB. GPU 1 has a total
capacity of 31.98 GiB of which 0 bytes is free. Of the allocated memory 24.88 GiB is allocated
by PyTorch, and 55.96 MiB is reserved by PyTorch but unallocated.
```

**What is proven:** the guard exists and behaves (CPU harness, `GUARD OK 8192`); the tree's
`addressable_token_topk` cap fires and is logged; the stale overlay lacks that cap entirely.

**What is NOT proven:** the guarded *runtime* path. The `illegal memory access` premise is unproven
because no configuration reached the selection at all. The remaining suspect is ~6–12 GiB per card
held outside the PyTorch allocator before the repack's 200–800 MiB transient.

## Diagnosis 2026-12-01 (late) — what actually blocks the boot

Three diagnostic boots on free cards, recorded in `diag-*/`:

| experiment | result |
|---|---|
| **stock config** (`budget 2048` → `block_topk 512`) | **same failure as the trigger config** — QSA is not implicated |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **`OutOfMemoryError: 0`** — the repack OOM was allocator fragmentation; the boot runs past it |
| MTP dropped | per-card peaks even out at 18.73/18.56/18.53/18.53 vs 18.62/18.62/18.59/**30.25** with MTP |

With the OOM cleared, the boot stops at worker init on 3 of 4 ranks:

```
RuntimeError: VLLM_PLE_CPU_OFFLOAD is enabled, but the model has no PleOffloadLayer
```

That is structural, not a mount problem:

```
Qwen4ExpPLELayer MRO: ['Qwen4ExpPLELayer', 'Module', 'MambaBase', 'AttentionLayerBase']
issubclass(Qwen4ExpPLELayer, PleOffloadLayer) = False
```

`vllm/v1/ple_offload/connector.py:188` requires `isinstance(module, PleOffloadLayer)`; the class is
`(nn.Module, MambaBase)` in the repo tree, `patch-stage/ship`, `patch-stage/image-1.33`,
`patch-stage/ple-port`, and in images `v31-dflash:1.37`, `v31-dflash:car`,
`hermesbradgharrison/vllm-gfx906:0.31.0-dot4-ptqr`. The sidecar is gated only on
`envs.VLLM_PLE_CPU_OFFLOAD` (`gpu_worker.py:1966`), so it cannot be skipped while keeping the 4-bit
table.

**Note for anyone reading logs:** a 15 s sampler sees the *plateau* (~18.7 GiB/card), not the repack
transient. Host `rocm-smi`, the container's own `rocm-smi` and the allocator agree at the spike
(~31–32 GiB of a 31.98 GiB card). Do not conclude "half the card was free" from a coarse sample.

## Environment knobs the harness accepts

| var | default | purpose |
|---|---|---|
| `CFG` | `config-fullctx.json` | override the model config (pass the checkpoint's own for the stock control) |
| `SPEC` | MTP k=3 JSON | set to `''` to drop speculative decoding |
| `ALLOC_CONF` | unset | passed as `PYTORCH_CUDA_ALLOC_CONF`; `expandable_segments:True` clears the repack OOM |
| `GMU` / `MBT` / `SEQS` | 0.90 / 1632 / 4 | launch numbers (see the history table above) |
| `BOOT_TIMEOUT` | 1200 | seconds from `docker run` to `Application startup complete` |
| `MODEL` / `PLE` / `CFG` / `CACHE` / `OUT` / `CHUNK` | this box's layout | path overrides — set one instead of editing a launcher |

**Host paths.** The defaults are the layout these scripts were written on
(`/srv/models/…`, `/srv/vllm-caches/…`). They are defaults, not requirements:
every one is `${VAR:-…}`, so on another box set `MODEL`, `PLE`, `CFG` and `CACHE` and the scripts
run unchanged. The 192.168.x addresses elsewhere in the repository are upstream vLLM's buildkite
test subnet, not a LAN — leave them alone.

`diag_boot.sh <label> [config]` wraps one arm with per-15 s sampling of host VRAM, the container's
own VRAM view, per-process VRAM and host RAM.

## Reproducibility warning — this blocks any future image, not just this one

`mi50-vllm:2.1-qsa` descends from **`mi50-vllm:2.0.0-flat`, a local `export|import` image**. Nothing
in the repo produces `2.0.0-flat`, so `2.1-qsa` **cannot be rebuilt from the repo** — the same class
of defect as the unpublished `v31-dflash:1.44` base that this programme has already been bitten by.
The flatten was forced by overlay2's 128-layer cap (`2.0.0` already carries 121). A real fix is a
shallow, published base. Tracked in `ROADMAP.md` under RC-3.
