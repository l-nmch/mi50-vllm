#!/bin/bash
# pp_nocache.sh — J7: prefill sweep with prefix caching EXPLICITLY disabled.
# Uses the same nonce-per-sample prompts as always, but removes the cache from the engine so the
# measurement can't depend on that argument. flock-guarded (background jobs replay on session crash).
exec 9>/tmp/pp_nocache.lock
flock -n 9 || { echo "REFUSING: another PP run holds /tmp/pp_nocache.lock"; exit 9; }

IMG=${IMG:-v31-dflash:1.37}
PORT=${PORT:-8846}
NAME=ppnc-ctr
C=/srv/vllm-caches/configs/bare-137
OUT=/srv/patch-stage/bench135/PPNOCACHE_$(date -u +%H%M%S)
mkdir -p "$OUT"

docker rm -f acc137-ctr "$NAME" >/dev/null 2>&1
# teardown lag is asynchronous: wait until every card is actually released or the boot will refuse
for i in $(seq 1 40); do
  used=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c 'import json,sys
d=json.load(sys.stdin); print(max(int(v) for c in d.values() for k,v in c.items() if "Used" in k))' 2>/dev/null)
  [ -n "$used" ] && [ "$used" -lt 1000000000 ] && { echo "GPUs idle (${used} B) after $((i*5))s"; break; }
  [ "$i" = 40 ] && { echo "GPUs still busy (${used:-?} B) — refusing"; exit 9; }
  sleep 5
done
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video \
  --ipc host --network host -v /srv/models:/models:ro \
  -v "$C/vllm":/root/.cache/vllm:rw -v "$C/triton":/root/.triton/cache:rw \
  -v "$C/torchinductor":/root/.cache/torchinductor:rw \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 -e VLLM_MI50_CAR=0 \
  "$IMG" vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    --served-model-name ppnc --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 262144 --max-num-seqs 16 \
    --max-num-batched-tokens 4095 --gpu-memory-utilization 0.92 --trust-remote-code \
    --host 0.0.0.0 --port "$PORT" \
    --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_capture_sizes":[128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1]}' \
    --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}'

for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY after $((i*5))s"; break; }
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo DIED; docker logs "$NAME" 2>&1 | tail -10; exit 1; }
  sleep 5
done
docker logs "$NAME" 2>&1 | grep -ai 'prefix' | tail -3

CTX_MODEL=ppnc python3 /srv/fresh-bench/ctx_sweep.py --port "$PORT" \
  --ctxs 2048,8192,32768,131072,262144 --out "$OUT/pp.json" 2>&1 | tail -4
echo "===DONE $OUT"
