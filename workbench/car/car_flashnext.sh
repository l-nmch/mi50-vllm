#!/bin/bash
# car_flashnext.sh — Qwen3.8 Flash-Next W4A8 with the MI50 custom all-reduce enabled.
#
# Identical to llama_swap_flashnext.sh EXCEPT:
#   * --disable-custom-all-reduce is REMOVED (that flag is what forces RCCL in prod)
#   * VLLM_MI50_CAR=1 selects our backend at the CudaCommunicator seam
#   * /srv/patch-stage/car is mounted at /car and, at container start, car_allreduce.py is
#     installed into the vllm package and vllm_car_seam.py is applied (the image itself is untouched)
#
# Called as: car_flashnext.sh <MODEL_ID> <PORT>
set -u

NAME="${1:-car-test}"
PORT="${2:-8600}"
# CAR=0 gives the baseline (platform gate closes -> disable_custom_all_reduce=True -> RCCL/PYNCCL)
CAR="${CAR:-1}"
LOCALARGMAX="${LOCALARGMAX:-0}"
if [ "$LOCALARGMAX" = "1" ]; then
  SPEC_JSON='{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}'
else
  SPEC_JSON='{"method":"mtp","num_speculative_tokens":3}'
fi
MODEL_DIR=/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4
CAR_DIR=/srv/patch-stage/car

docker rm -f "$NAME" flashnext >/dev/null 2>&1
rm -f /dev/shm/vllm_mi50_car_flags

exec docker run --rm --name "$NAME" \
  --network host \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc=host --cap-add=SYS_NICE --cpuset-mems="0,1" --cpuset-cpus="0-35" \
  --security-opt seccomp=unconfined --cap-add=IPC_LOCK \
  -v "$MODEL_DIR":/model:ro \
  -v /mnt/lmcache_sata:/mnt/lmcache_sata:rw \
  -v /srv/models/ple-quant-ours:/srv/models/ple-quant-ours:ro \
  -v /srv/vllm-cache:/root/.cache/vllm:rw \
  -v /srv/vllm-cache/triton:/root/.triton/cache:rw \
  -v /srv/vllm-cache/torchinductor:/root/.cache/torchinductor:rw \
  -v "$CAR_DIR":/car:ro \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MTP_DENSE=1 \
  -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/srv/models/ple-quant-ours/ples_int4 \
  -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e PLE_OFFLOAD_ANON=1 \
  -e NCCL_P2P_LEVEL=PIX \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_MI50_CAR=${CAR:-1} \
  -e VLLM_MI50_CAR_LIB=/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_car_flags \
  -e CAR_CAP_MODE=${CARCAP:-7} \
  -e CAR_EAGER=${CAREAGER:-0} \
  -e GPU_MAX_HW_QUEUES=${HWQUEUES:-4} \
  -e HIP_FORCE_DEV_KERNARG=${DEVKERNARG:-0} \
  -e SPEC_JSON="$SPEC_JSON" \
  -e LOCALARGMAX="$LOCALARGMAX" \
  ${IMAGE:-v31-dflash:1.33} \
  bash -c '
    set -e
    V=/usr/local/lib/python3.12/dist-packages/vllm
    # Images >= 1.34 bake the seam (VLLM_MI50_CAR in platforms/rocm.py + cuda_communicator.py),
    # so patching at runtime is only a fallback for older images. Mutating a modern image hides
    # what is actually being served and was on the production-readiness P0 list.
    if grep -q "MI50 CAR" "$V/platforms/rocm.py" 2>/dev/null; then
      echo "[car] seam already baked in the image - no runtime patch"
    else
      cp /car/car_allreduce.py "$V/distributed/device_communicators/car_allreduce.py"
      echo "[car] module installed (legacy image)"
      python3 /car/vllm_car_seam.py --vllm-root "$V" --write
      echo "[car] seam applied (legacy image)"
    fi
    if [ "$LOCALARGMAX" = "1" ] && ! grep -q "def get_top_tokens" "$V/models/qwen4_exp/amd/mtp.py" 2>/dev/null; then
      python3 /car/vllm_mtp_top_tokens.py --vllm-root "$V" --write
      echo "[car] mtp get_top_tokens added (local argmax reduction)"
    fi
    exec vllm serve /model \
      --served-model-name "Qwen-27B" "Qwen-FlashNext" \
      --tensor-parallel-size 4 \
      --enable-expert-parallel \
      --dtype float16 \
      --kv-cache-dtype float16 \
      --mamba-ssm-cache-dtype float32 \
      --max-model-len 262144 \
      --max-num-seqs 10 \
      --max-num-batched-tokens 1600 \
      --gpu-memory-utilization 0.93 \
      --speculative-config "$SPEC_JSON" \
      --compilation-config "{\"cudagraph_capture_sizes\":[4,8,12,16,24,32,40],\"cudagraph_mode\":\"FULL\"}" \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_xml \
      --reasoning-parser qwen3 \
      --skip-mm-profiling \
      --host 0.0.0.0 \
      --port '"$PORT"' \
      --trust-remote-code
  '
