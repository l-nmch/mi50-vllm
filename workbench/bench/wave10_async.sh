#!/bin/bash
# wave10_async.sh — --async-scheduling A/B on ptqr-mc (the flag vnext runs, prod lacks).
# Target: the ~60-80 ms inter-step host time the remainder split exposed.
set -u
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt
SP=/usr/local/lib/python3.12/dist-packages/vllm
C=async-ctr
PORT=8877

docker rm -f $C >/dev/null 2>&1
sleep 3
docker create --name $C --device=/dev/kfd --device=/dev/dri \
  --group-add 993 --group-add video --ipc host --network host \
  -v /srv/models:/models:ro \
  -v "$WT/vllm/model_executor/models/qwen3_dflash.py:$SP/model_executor/models/qwen3_dflash.py:ro" \
  -v "$WT/vllm/model_executor/models/qwen3_dflash2.py:$SP/model_executor/models/qwen3_dflash2.py:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  "$IMG" vllm serve "$MODEL" --served-model-name async \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.90 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --async-scheduling \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
    >/dev/null 2>&1
docker start $C >/dev/null
echo "waiting READY on :$PORT ..."
for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY"; break; }
  docker ps --format '{{.Names}}' | grep -qx $C || { echo DIED; docker logs $C 2>&1 | grep -aoE '(RuntimeError|ValueError|AssertionError)[^\\]{0,130}' | sort -u | head -4; exit 1; }
  sleep 5
done

echo "=== ASYNC: C1 @1024 x3 ==="
for r in 1 2 3; do python3 /srv/patch-stage/bench/fleet_sweep.py $PORT async 1024 1 2>&1 | tail -1; done
echo "=== ASYNC: C16 @4095 (x2 for variance) ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT async 4095 16 2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT async 4095 16 2>&1 | tail -1
echo "=== ASYNC: C6 / C12 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT async 1024 6  2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT async 1024 12 2>&1 | tail -1
echo "--- KV + acceptance ---"
docker logs $C 2>&1 | grep -a 'GPU KV cache size' | tail -1
docker logs $C 2>&1 | grep -a 'Mean acceptance length' | tail -1
