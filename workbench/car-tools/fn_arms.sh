#!/bin/bash
# fn_arms.sh — Flash-Next W4A8 full suite on a given image (default: v31-dflash:car).
#
# Boot is a faithful copy of car_flashnext.sh (TP4+EP, MTP k=3, PLE sidecar, FULL cudagraph,
# 262144 ctx, gmu 0.93, batched 1600) with the container run detached so it can be measured.
#
#   bash fn_arms.sh <CAR:0|1> [IMAGE]
#
# Measures: decode ladder C1/C8/C16 (warmup per rung) + PP sweep 2k/8k/32k/128k/256k.
set -u
CAR=${1:?usage: fn_arms.sh <0|1> [image]}
IMG=${2:-v31-dflash:car}
PORT=${PORT:-8820}
source /tmp/bench_lock.sh
bench_acquire "fn $CAR"
NAME=fnbench
SHM=/vllm_mi50_car_flags_${CAR}_$(date -u +%H%M%S)   # unique per run: stale root-owned pages cannot interfere
OUT=/srv/patch-stage/bench135/FN_car${CAR}_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/arm.log"; }

MODEL_DIR=/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4
CAR_DIR=/srv/patch-stage/car
SPEC_JSON='{"method":"mtp","num_speculative_tokens":3}'

say "Flash-Next CAR=$CAR on $IMG (port $PORT)"
docker rm -f $NAME >/dev/null 2>&1
sudo rm -f /dev/shm/vllm_mi50_car_flags 2>/dev/null || rm -f /dev/shm/vllm_mi50_car_flags 2>/dev/null || true

docker run -d --name $NAME \
  --network host \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc=host --cap-add=SYS_NICE --cpuset-mems="0,1" --cpuset-cpus="0-35" \
  --security-opt seccomp=unconfined --cap-add=IPC_LOCK \
  -v "$MODEL_DIR":/model:ro \
  -v /srv/models/ple-quant-ours:/srv/models/ple-quant-ours:ro \
  -v /srv/vllm-caches/vllm-cache:/root/.cache/vllm:rw \
  -v /srv/vllm-caches/vllm-cache/triton:/root/.triton/cache:rw \
  -v /srv/vllm-caches/vllm-cache/torchinductor:/root/.cache/torchinductor:rw \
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
  -e PLE_OFFLOAD_ANON=0 \
  -e NCCL_P2P_LEVEL=PIX \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_MI50_CAR=$CAR \
  -e VLLM_MI50_CAR_LIB=/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=$SHM \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  "$IMG" \
  vllm serve /model \
    --served-model-name Qwen-FlashNext \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 1600 \
    --gpu-memory-utilization 0.93 \
    --speculative-config "$SPEC_JSON" \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
    --skip-mm-profiling --host 0.0.0.0 --port $PORT --trust-remote-code \
  >/dev/null 2>&1 || { say "docker run failed"; exit 1; }

say "waiting READY (max 25 min)"
ok=0
for i in $(seq 1 300); do
  if curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health"; then ok=1; say "READY (iter $i)"; break; fi
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { say "DIED"; docker logs $NAME 2>&1 | tail -15 | tee -a "$OUT/arm.log"; break; }
  sleep 5
done
[ "$ok" = 1 ] || { docker rm -f $NAME >/dev/null 2>&1; say "BOOT FAILED"; exit 3; }

docker logs $NAME 2>&1 | grep -aiE "KV cache size|Using .*backend|MI50 CAR|PLE" | tail -8 | tee -a "$OUT/arm.log"

say "decode ladder"
python3 /tmp/bench_ladder.py --port $PORT --model Qwen-FlashNext --rungs 1,8,16 --reps 5 --tokens 256 \
  2>&1 | tee -a "$OUT/decode.log"

say "PP sweep 2k..256k"
CTX_MODEL=Qwen-FlashNext python3 /srv/fresh-bench/ctx_sweep.py --port $PORT \
  --ctxs 2048,8192,32768,131072,262144 --out "$OUT/pp.json" >> "$OUT/arm.log" 2>&1

say "teardown"
docker rm -f $NAME >/dev/null 2>&1
say "DONE -> $OUT"
