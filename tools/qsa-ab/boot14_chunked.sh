#!/bin/bash
# boot14 — boot #13 + ONE change: the chunked WNA16 repack bind-mounted over the
# image's copy. Everything else identical to boot13_manual_run.sh (no python file
# mounts other than this one; PLE envs on; MBT 512; gmu 0.93; shm 32g).
set -eu
NAME=qsa-ab-boot14
IMG=${IMG:-mi50-vllm:2.1-qsa}
MODEL=${MODEL:-/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4}
PLE=${PLE:-/srv/models/ple-quant-ours}
CFG=${CFG:-/srv/worktrees/disagg/tools/qsa-ab/config-fullctx.json}
CACHE=${CACHE:-/srv/vllm-caches/boot14}
CHUNK=${CHUNK:-/srv/patch-stage/qsa-test/chunk/int_wna16.py}
mkdir -p "$CACHE"/{vllm,triton,inductor}

docker rm -f "$NAME" >/dev/null 2>&1 || true

docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add 993 \
  --shm-size=32g --network host \
  --cap-add=SYS_NICE --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  -v "$MODEL":/models/Qwen3.8-Flash-Next-W4A8-ple-int4:ro \
  -v "$CFG":/models/Qwen3.8-Flash-Next-W4A8-ple-int4/config.json:ro \
  -v "$PLE":/ple:ro \
  -v "$CHUNK":/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/oracle/int_wna16.py:ro \
  -v "$CACHE/vllm":/root/.cache/vllm \
  -v "$CACHE/triton":/root/.triton/cache \
  -v "$CACHE/inductor":/root/.cache/torchinductor \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e VLLM_MTP_DENSE=1 \
  -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 \
  -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 \
  -e PLE_OFFLOAD_ANON=1 \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e VLLM_MI50_CAR=1 \
  -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_carflags$(date +%s) \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  -e VLLM_GFX906_BANNER=1 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  "$IMG" \
  vllm serve /models/Qwen3.8-Flash-Next-W4A8-ple-int4 \
    --served-model-name local-flashnext \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.93 --trust-remote-code \
    --host 0.0.0.0 --port 8000 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}'

echo "started $NAME from $IMG at $(date -u +%H:%M:%SZ)"
echo "bind-mounted chunked repack: $CHUNK"
