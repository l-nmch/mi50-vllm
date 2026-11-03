#!/bin/bash
# wave4_pinning.sh — boot the default TP4 engine, then pin each rank's worker process
# to its own slice of cores with taskset (the OMP-env route proved fatal; this is external).
set -u
IMG=vllm-gfx906:0.31.0-dot4-tiled-dlwin
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt/vllm/model_executor/models
C=pin-ctr
PORT=8870
NCORES=$(nproc)
echo "host cores: $NCORES"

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
  "$IMG" vllm serve "$MODEL" --served-model-name pin \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
    >/dev/null 2>&1
docker start $C >/dev/null
echo "waiting READY..."
for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY"; break; }
  docker ps --format '{{.Names}}' | grep -qx $C || { echo DIED; docker logs $C 2>&1 | tail -4; exit 1; }
  sleep 5
done

echo "--- pinning workers ---"
QUARTER=$((NCORES / 4))
for R in 0 1 2 3; do
  PID=$(docker logs $C 2>&1 | grep -aoP "Worker_TP$R pid=\K[0-9]+" | head -1)
  if [ -z "$PID" ]; then echo "rank $R: PID not found"; continue; fi
  S=$((R * QUARTER)); E=$((S + QUARTER - 1))
  taskset -a -pc "$S-$E" "$PID" && echo "rank $R pid $PID -> cores $S-$E"
done

echo "--- short settle ---"
sleep 20

echo "=== PINNED: C1 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin 1024 1 2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin 1024 1 2>&1 | tail -1
echo "=== PINNED: C16 @4095 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin 4095 16 2>&1 | tail -1
echo "=== PINNED: C6/C12 @1024 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin 1024 6  2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT pin 1024 12 2>&1 | tail -1
