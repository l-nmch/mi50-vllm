# MI50 custom all-reduce (gfx906 TP4) — `extension/custom_allreduce`

A PCIe-P2P all-reduce for 4x MI50 (gfx906) that **takes over vLLM's custom all-reduce path**. It is a
drop-in for `CustomAllreduce`: `CudaCommunicator` constructs `CarAllreduce` as `self.ca_comm`, so every
`should_custom_ar()` / `custom_all_reduce()` call lands here.

## Result on Qwen3.8 Flash-Next W4A8, TP4, MTP k=3

| run length | CAR (this code) | RCCL | verdict |
|---|---|---|---|
| 256 tokens | 68.84 t/s | 68.56 t/s | tie |
| 1024 tokens | **51.64 t/s** | 44.58 t/s | **+16 %** |

MAL holds at 3.1–3.9 on both backends at both lengths. Measured in-graph per collective:
5 KB = 44.0 µs (RCCL 41.1), 20 KB = 62.4 µs (RCCL 44.9) — hence the 8 KB size gate below.

## Design

* **Staged init across independent processes.** Workspace IPC handles travel through
  `torch.distributed.all_gather_object`; the shared flags page is a `/dev/shm` file that every rank maps and
  then `hipHostRegister`s **one rank at a time** (concurrent registration of the same pages is a KFD
  page-table deadlock).
* **Data path = SDMA graph nodes.** Peer transfers are recorded as `hipGraphAddMemcpyNode1D` nodes. Kernels
  that push into peer memory were tried three ways and **all fail on gfx906**: atomic release store to peer
  device memory (flag never observed), plain posted store + volatile poll (same), and push-kernel →
  reduce-kernel on kernel-boundary ordering (wrong sums 14/16, and slower).
* **Capture = direct node insertion.** Peer `hipMemcpyAsync` issued *during* stream capture moves no data,
  so the collective's nodes are inserted straight into the graph vLLM is capturing
  (`hipStreamGetCaptureInfo_v2` → add nodes → `hipStreamUpdateCaptureDependencies`). A nested child-graph
  node works in the test harness but corrupted the real model.
* **Completion = last-block-arrival epilogue.** Each block bumps a monotonic done-counter; the block that
  sees the generation's final count publishes the free flag and advances the generation. One node fewer than
  a separate publish kernel, capture-safe, no cooperative launch.
* **Size gate 8 KB.** We win at 1-token shapes and lose at the 20 KB verify shape (we move 3×B per rank,
  RCCL's ring moves 1.5×B), so the gate hands ≥8 KB to RCCL.

## Files

| file | purpose |
|---|---|
| `libcar3.c` | the collective: staged init, plan cache, capture insertion, reduce, completion epilogue. Also contains the failed push/flag experiments (`car_pushpull_test`) so they are not re-derived |
| `car_allreduce.py` | the vLLM backend (`should_custom_ar`, `custom_all_reduce`, `capture()`) |
| `vllm_car_seam.py` | source edits: `platforms/rocm.py::use_custom_allreduce()` gfx906 gate + `cuda_communicator.py` construction site. Idempotent, `.bak-car` backups, refuses on anchor drift |
| `vllm_mtp_top_tokens.py` | adds `get_top_tokens` to the Qwen4Exp MTP head (required by `use_local_argmax_reduction`; the option is neutral here, kept for availability) |
| `Dockerfile` | bakes all of the above into `v31-dflash:car` |
| `car_flashnext.sh` | production launcher. `CAR=1` selects this backend, `CAR=0` is the RCCL baseline; `IMAGE=`, `CARCAP=`, `CAREAGER=`, `LOCALARGMAX=` |
| `car_capture4.py` | **correctness oracle** — varied data per collective + `--eager` control. Any change must pass this |
| `car_capture3.py` | in-graph per-collective timing |
| `rccl_capture_bench.py` | the RCCL comparator (eager sync-per-call vs captured in-graph) |
| `pushpull_test.py` | the experiment that killed the fused kernel |
| `car_decode_bench.py` | production A/B bench |

## Enable

```bash
docker build -t v31-dflash:car -f Dockerfile .
IMAGE=v31-dflash:car CAR=1 CARCAP=7 CAREAGER=0 bash car_flashnext.sh car-test 8600
```

`CAR=0` on the same image gives the RCCL baseline for an A/B.

## Do not enable on this hardware

* `GPU_MAX_HW_QUEUES=1` — **−13 %** (60.35 vs 69.05 t/s)
* `HIP_FORCE_DEV_KERNARG=1` — **−28 %** (49.75 t/s)
* kernel-push / fused single-kernel collectives — see above
* reduce-scatter + all-gather — with SDMA nodes it needs 10–11 nodes instead of 8 and nets slower than RCCL

## Verify

```bash
CAR_LIB=./libcar3.so python3 car_capture4.py --bytes 5120 --per-graph 57 --replays 20   # PASS
CAR_LIB=./libcar3.so python3 car_capture3.py --bytes 20480 --per-graph 96 --replays 8   # per-collective us
```
