#!/bin/bash
# prof_run.sh — kernel-level trace of real decode on the champ image.
# Boots the server with VLLM_TORCH_PROFILER_DIR, warms it, then profiles a 96-token generation.
# Usage: prof_run.sh <tag> <port> [extra docker env ...]
set -u
TAG=${1:?tag}
PORT=${2:?port}
shift 2
IMG=${IMG:-vllm-gfx906:0.31.0-dot4-tiled-dlwin}
C="prof-$TAG"
PROF=/tmp/prof-$TAG
WT=/srv/patch-stage/v031-merge-recon/wt
OUT=/srv/patch-stage/bench/results/prof-$TAG
mkdir -p "$OUT"

[ "${KEEP:-0}" = "1" ] || docker rm -f "$C" >/dev/null 2>&1
docker create --name "$C" \
  --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video \
  --ipc host --network host \
  -v /srv/models:/models:ro \
  -v $WT/vllm/model_executor/models/qwen3_dflash.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro \
  -v $WT/vllm/model_executor/models/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  -e VLLM_TORCH_PROFILER_DIR=$PROF \
  "$@" \
  "$IMG" vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    --served-model-name "$TAG" \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 \
    --max-model-len 32768 --max-num-seqs 8 --max-num-batched-tokens 4095 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --compilation-config '{"cudagraph_capture_sizes":[128,96,64,48,32,24,16,8,4,2,1]}' \
    --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}' >/dev/null

docker start "$C" >/dev/null
echo "[$(date -u +%H:%M:%S)] waiting READY"
for i in $(seq 1 240); do
  curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && { echo "[$(date -u +%H:%M:%S)] READY"; break; }
  docker ps --format '{{.Names}}' | grep -q "^$C$" || { echo DIED; docker logs "$C" 2>&1 | tail -20; exit 1; }
  sleep 5
done

# short warm: 3 x 600 tokens
for i in 1 2 3; do
  curl -s "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$TAG\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step.\",\"max_tokens\":600,\"temperature\":0}" >/dev/null
done
echo "[$(date -u +%H:%M:%S)] warm done, starting profiler"

echo "[start_profile] $(curl -s -X POST "localhost:$PORT/start_profile")"
curl -s "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$TAG\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step.\",\"max_tokens\":96,\"temperature\":0,\"ignore_eos\":true}" > "$OUT/resp.json"
echo "[stop_profile] $(curl -s -X POST "localhost:$PORT/stop_profile")"
sleep 2

echo "[trace dir inside container]"; docker exec "$C" bash -lc "find $PROF -maxdepth 2 -type f 2>&1 | head -5; du -sh $PROF 2>&1"
docker cp "$C:$PROF" "$OUT/trace" 2>&1 | head -3
ls -la "$OUT/trace" 2>/dev/null | head -5
echo "[$(date -u +%H:%M:%S)] trace copied to $OUT/trace"
[ "${KEEP:-0}" = "1" ] || docker rm -f "$C" >/dev/null 2>&1
