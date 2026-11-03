#!/bin/bash
# dual_tp2.sh — two TP2 replicas on 4 cards, then 8+8 concurrent requests = C16 split across engines.
set -u
IMG=vllm-gfx906:0.31.0-dot4-tiled-dlwin
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt/vllm/model_executor/models

boot() {  # boot <name> <gpus> <port>
  local NAME=$1 GPUS=$2 PORT=$3 C=$1-ctr
  docker rm -f "$C" >/dev/null 2>&1
  docker create --name "$C" --device=/dev/kfd --device=/dev/dri \
    --group-add 993 --group-add video --ipc host --network host \
    -v /srv/models:/models:ro \
    -v "$WT/qwen3_dflash.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro" \
    -v "$WT/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro" \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
    -e HIP_VISIBLE_DEVICES=$GPUS -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
    -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
    "$IMG" vllm serve "$MODEL" --served-model-name "$NAME" \
      --tensor-parallel-size 2 --dtype float16 --kv-cache-dtype float16 \
      --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
      --max-num-seqs 8 --max-num-batched-tokens 4095 \
      --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
      --enable-prefix-caching --per-request-spec-decode-metrics detailed \
      --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
      >/dev/null 2>&1
  docker start "$C" >/dev/null
}

echo "booting A (0,1):8830 and B (2,3):8831"
boot a 0,1 8830
sleep 20
boot b 2,3 8831

for i in $(seq 1 240); do
  HA=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8830/health)
  HB=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8831/health)
  [ "$HA" = "200" ] && [ "$HB" = "200" ] && { echo "BOTH READY (iter $i)"; break; }
  sleep 5
done
docker logs a-ctr 2>&1 | grep -a 'KV cache size' | tail -1
docker logs b-ctr 2>&1 | grep -a 'KV cache size' | tail -1

echo "=== C1 on each engine (sequential) ==="
for P in 8830 8831; do python3 /srv/patch-stage/bench/fleet_sweep.py $P x 1024 1 2>&1 | tail -1; done

echo "=== C16 split 8+8, BOTH ENGINES CONCURRENTLY ==="
python3 /srv/patch-stage/bench/fleet_sweep.py 8830 a 1024 8 > /tmp/fa.txt 2>&1 &
PA=$!
python3 /srv/patch-stage/bench/fleet_sweep.py 8831 b 1024 8 > /tmp/fb.txt 2>&1 &
PB=$!
wait $PA $PB
echo "A: $(tail -1 /tmp/fa.txt)"
echo "B: $(tail -1 /tmp/fb.txt)"
