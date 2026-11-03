#!/bin/bash
# acceptance_boot.sh — boot v31-dflash:1.37 BARE (no DOT4 / no SINGLE_LAYOUT) and ladder it.
# flock-guarded so a replayed/duplicated background job cannot recreate the container mid-test.
exec 9>/tmp/acc137.lock
flock -n 9 || { echo "REFUSING: another acceptance run holds /tmp/acc137.lock"; exit 9; }

docker rm -f acc137-ctr >/dev/null 2>&1
C=/srv/vllm-caches/configs/bare-137
rm -rf "$C"; mkdir -p "$C/vllm" "$C/triton" "$C/torchinductor"

docker run -d --name acc137-ctr \
  --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video \
  --ipc host --network host \
  -v /srv/models:/models:ro \
  -v "$C/vllm":/root/.cache/vllm:rw \
  -v "$C/triton":/root/.triton/cache:rw \
  -v "$C/torchinductor":/root/.cache/torchinductor:rw \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_MI50_CAR=0 \
  v31-dflash:1.37 \
  vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    --served-model-name acc137 \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 262144 \
    --max-num-seqs 16 --max-num-batched-tokens 4095 --gpu-memory-utilization 0.92 \
    --trust-remote-code --host 0.0.0.0 --port 8845 \
    --compilation-config '{"cudagraph_capture_sizes":[128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1]}' \
    --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}'

for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 http://127.0.0.1:8845/health && { echo "READY after $((i*5))s"; break; }
  docker ps --format '{{.Names}}' | grep -qx acc137-ctr || { echo "DIED"; docker logs acc137-ctr 2>&1 | tail -12; exit 1; }
  sleep 5
done

echo "===ENVVAR_WARN_COUNT"
docker logs acc137-ctr 2>&1 | grep -ac 'Unknown vLLM environment variable'
echo "===POLICY"
docker logs acc137-ctr 2>&1 | grep -aiE 'quant_path|dot4|single' | tail -5
echo "===KV"
docker logs acc137-ctr 2>&1 | grep -a 'KV cache size' | tail -1
echo "===LADDER"
python3 /tmp/bench_ladder.py --port 8845 --model acc137 --rungs 1,8,16 --reps 5 --tokens 256 2>&1 | tail -4
