#!/bin/bash
# disagg/single/serve-tp4.sh — REGULAR (non-disaggregated) serving: one engine, all four cards.
#
# This is the TP4 single-engine path, not the P/D split. Use it when you want maximum
# throughput on one model without Mooncake, the supervisor or the proxy in the way.
#
#   ./serve-tp4.sh                 # W4A8 target, no spec decode
#   SPEC=1 ./serve-tp4.sh          # W4A8 target + the shipped DFlash2 drafter (nspec 7)
#   MODEL=/models/... NS=6 ./serve-tp4.sh
#
# The champion reference for this topology (INT8 W8A8 + dot4 + DFlash2, TP4, 262k) is
# C1 ~121 / C8 ~215 / C16 ~263 tok/s, acceptance 78-83 %, KV ~448k at NS7. Benchmark it
# with disagg/single/champ_ladder.sh — same protocol, so numbers stay comparable.
#
# NOTE: the dot4/single-layout ENVs are the IMAGE default here (envs.py sets
# VLLM_GFX906_DOT4=col and VLLM_GFX906_SINGLE_LAYOUT=1), so they are not repeated.
set -euo pipefail

MODEL=${MODEL:-/models/Qwen3.8-27B-W4A8-G128-GPTQ}
DRAFT=${DRAFT:-/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR}
SERVED=${SERVED:-Qwen-27B}
PORT=${PORT:-8500}
IMAGE=${IMAGE:-hermesbradgharrison/vllm-gfx906:2.0.0}
CONTAINER=${CONTAINER:-single-tp4}
NS=${NS:-7}
UTIL=${UTIL:-0.92}
SEQS=${SEQS:-16}
MAXLEN=${MAXLEN:-262144}
GPU=${GPU:-0,1,2,3}
SPEC=${SPEC:-0}

# Spec verify runs at M = 1 + nspec, so the capture list MUST contain 8 (and 16 for
# concurrency). Omitting it caused a 2 GiB allocation ~8s AFTER a passing boot gate.
CAPTURE=${CAPTURE:-'[128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1]'}

if [ "$SPEC" = "1" ]; then
  SPEC_JSON="{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$NS,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}"
  SPEC_ARGS=(--speculative-config "$SPEC_JSON")
  echo "== spec decode ON (dflash, nspec=$NS, drafter $DRAFT)"
else
  SPEC_ARGS=()
  echo "== spec decode OFF"
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

echo "== boot: $MODEL on TP4 (GPUs $GPU), util $UTIL, seqs $SEQS, len $MAXLEN"
docker run -d --name "$CONTAINER" \
  --device=/dev/kfd --device=/dev/dri --group-add video --shm-size=32g \
  --network host --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$GPU" \
  -e VLLM_DFLASH_DRAFT_DTYPE=fp32 \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e VLLM_W4A8_GEMV_MAX_M="${VLLM_W4A8_GEMV_MAX_M:-8}" \
  -v "${MODELS_DIR:-/models}:/models:ro" \
  "$IMAGE" \
  vllm serve "$MODEL" \
    --served-model-name "$SERVED" \
    --tensor-parallel-size 4 --dtype float16 \
    --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" \
    --gpu-memory-utilization "$UTIL" \
    --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --compilation-config "{\"cudagraph_capture_sizes\":$CAPTURE}" \
    "${SPEC_ARGS[@]}"

echo "== waiting for /health (the first compile can take minutes)"
for _ in $(seq 1 150); do
  if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "== READY on :$PORT"; docker logs "$CONTAINER" 2>&1 | grep -a "KV cache size\|gfx906 KV sizing" | tail -2; exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "== SERVER DIED — last 40 lines:"; docker logs "$CONTAINER" 2>&1 | tail -40; exit 1
  fi
  sleep 10
done
echo "== TIMEOUT waiting for /health — last 40 lines:"; docker logs "$CONTAINER" 2>&1 | tail -40; exit 1
