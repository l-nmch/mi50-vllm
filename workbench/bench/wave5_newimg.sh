#!/bin/bash
# wave5_newimg.sh — best-known setup (defaults NCCL + taskset pinning) on the NEWEST image.
# Compares: naive quarter-pin vs node0-only pin, C1 x3 / C16@4095 / C6 / C12.
set -u
IMG=${IMG:-vllm-gfx906:0.31.0-dot4-ptqr-mc}
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt/vllm/model_executor/models
C=pin5-ctr
PORT=8871

docker rm -f $C >/dev/null 2>&1
sleep 3
docker create --name $C --device=/dev/kfd --device=/dev/dri \
  --group-add 993 --group-add video --ipc host --network host \
  -v /srv/models:/models:ro \
  -v "$WT/qwen3_dflash.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro" \
  -v "$WT/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  "$IMG" vllm serve "$MODEL" --served-model-name pin5 \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
    >/dev/null 2>&1
docker start $C >/dev/null
echo "waiting READY on :$PORT ..."
for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY"; break; }
  docker ps --format '{{.Names}}' | grep -qx $C || { echo DIED; docker logs $C 2>&1 | tail -5; exit 1; }
  sleep 5
done

pin() {  # pin <mask-list: "m0;m1;m2;m3">
  local MAPS=$1 i=0 P M
  for P in $(ps -eo pid,comm | awk '/VLLM::Worker_TP/{print $1}' | sort -n); do
    M=$(echo "$MAPS" | cut -d';' -f$((i+1)))
    sudo -n taskset -a -pc "$M" "$P" >/dev/null 2>&1 && echo "rank $i pid $P -> cores $M" || echo "rank $i pid $P -> FAILED"
    i=$((i+1))
  done
}

echo "--- pin: naive quarters (0-17/18-35/36-53/54-71) ---"
pin "0-17;18-35;36-53;54-71"
sleep 15
echo "=== C1 x3 ==="
for r in 1 2 3; do python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 1024 1 2>&1 | tail -1; done
echo "=== C16 @4095 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 4095 16 2>&1 | tail -1

echo "--- re-pin: node0 only (0-8/9-17/36-44/45-53) ---"
pin "0-8;9-17;36-44;45-53"
sleep 15
echo "=== C1 x3 ==="
for r in 1 2 3; do python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 1024 1 2>&1 | tail -1; done
echo "=== C16 @4095 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 4095 16 2>&1 | tail -1
echo "=== C6 / C12 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 1024 6  2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin5 1024 12 2>&1 | tail -1
echo "--- KV line ---"
docker logs $C 2>&1 | grep -a 'GPU KV cache size' | tail -1
