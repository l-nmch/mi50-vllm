#!/bin/bash
# fn_pp_nocache.sh — Flash-Next prefill sweep with prefix caching EXPLICITLY DISABLED.
# Matches the 27B protocol (unique nonce per sample + cache off) so the two lanes are comparable.
exec 9>/tmp/fnppnc.lock
flock -n 9 || { echo "REFUSING: another FN PP run holds /tmp/fnppnc.lock"; exit 9; }

NAME=fnppnc-ctr
PORT=${PORT:-8851}
MODELS=${MODELS:-/srv/models}
C=${C:-/srv/vllm-caches/configs/fn-pp-nocache}
OUT=${OUT:-/srv/patch-stage/bench135/FNPPNOCACHE_$(date -u +%H%M%S)}
mkdir -p "$C/vllm" "$C/triton" "$C/torchinductor" "$OUT"

# llama-swap down + teardown, then WAIT for the driver to actually release VRAM
systemctl --user stop llama-swap.service 2>/dev/null || true
docker rm -f Qwen-27B "$NAME" >/dev/null 2>&1
for i in $(seq 1 60); do
  v=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c 'import json,sys
d=json.load(sys.stdin); print(max(int(x) for c in d.values() for k,x in c.items() if "Used" in k))' 2>/dev/null)
  [ -n "$v" ] && [ "$v" -lt 1000000000 ] && { echo "GPUs idle (${v} B) after $((i*5))s"; break; }
  [ "$i" = 60 ] && { echo "GPUs still busy (${v:-?} B) — refusing"; exit 9; }
  sleep 5
done

SPEC='{"method":"mtp","num_speculative_tokens":3}'
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc host --network host \
  -v "$MODELS/Qwen3.8-Flash-Next-W4A8-ple-int4":/model:ro \
  -v "$MODELS/ple-quant-ours":/ple:ro \
  -v "$C/vllm":/root/.cache/vllm:rw -v "$C/triton":/root/.triton/cache:rw \
  -v "$C/torchinductor":/root/.cache/torchinductor:rw \
  -e TRITON_CACHE_DIR=/root/.triton/cache -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MTP_DENSE=1 -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e PLE_OFFLOAD_ANON=0 -e NCCL_P2P_LEVEL=PIX -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_MI50_CAR=1 -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_car_flags_fn$(date +%s) \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  ${IMAGE:-v31-dflash:1.37} \
  vllm serve /model --served-model-name fnppnc \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 1600 \
    --gpu-memory-utilization 0.93 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --no-enable-prefix-caching \
    --speculative-config "$SPEC" \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}'

for i in $(seq 1 240); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY after $((i*5))s"; break; }
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo DIED; docker logs "$NAME" 2>&1 | tail -10; exit 1; }
  sleep 5
done
docker logs "$NAME" 2>&1 | grep -ai 'enable_prefix_caching' | tail -1
docker logs "$NAME" 2>&1 | grep -a 'KV cache size' | tail -1

CTX_MODEL=fnppnc python3 /srv/fresh-bench/ctx_sweep.py --port "$PORT" \
  --ctxs 2048,8192,32768,131072,262144 --out "$OUT/pp.json" 2>&1 | tail -4
echo "===DONE $OUT"
