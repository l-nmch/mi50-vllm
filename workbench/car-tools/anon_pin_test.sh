#!/bin/bash
# anon_pin_test.sh — A/B: PLE_OFFLOAD_ANON=1 + socket-0 pinning (cpuset 0-17,36-53 / mems 0)
# Measures C1/C2/C4 decode (agentic shape) and reads the PLE per-launch counter.
# Restores production afterwards.
exec 9>/tmp/anonpin.lock
flock -n 9 || { echo "REFUSING: another run holds /tmp/anonpin.lock"; exit 9; }

NAME=anonpin-ctr
PORT=8852
MODELS=/srv/models
C=/srv/vllm-caches/configs/anon-pin
OUT=/srv/patch-stage/bench135/ANONPIN_$(date -u +%H%M%S)
mkdir -p "$C/vllm" "$C/triton" "$C/torchinductor" "$OUT"

systemctl --user stop llama-swap.service 2>/dev/null || true
docker rm -f Qwen-27B "$NAME" >/dev/null 2>&1
for i in $(seq 1 60); do
  v=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c 'import json,sys
d=json.load(sys.stdin); print(max(int(x) for c in d.values() for k,x in c.items() if "Used" in k))' 2>/dev/null)
  [ -n "$v" ] && [ "$v" -lt 1000000000 ] && { echo "VRAM idle after $((i*5))s"; break; }
  [ "$i" = 60 ] && { echo "VRAM still busy — abort"; exit 9; }
  sleep 5
done

docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc host --network host \
  --cpuset-cpus=0-17,36-53 --cpuset-mems=0 \
  --cap-add=SYS_NICE \
  -v "$MODELS/Qwen3.8-Flash-Next-W4A8-ple-int4":/model:ro \
  -v "$MODELS/ple-quant-ours":/ple:ro \
  -v "$C/vllm":/root/.cache/vllm:rw -v "$C/triton":/root/.triton/cache:rw \
  -v "$C/torchinductor":/root/.cache/torchinductor:rw \
  -e TRITON_CACHE_DIR=/root/.triton/cache -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MTP_DENSE=1 -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 -e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 \
  -e PLE_OFFLOAD_ANON=1 \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e NCCL_P2P_LEVEL=PIX -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_MI50_CAR=1 -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_car_flags_anon$(date +%s) \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  v31-dflash:1.37 \
  vllm serve /model --served-model-name anonpin \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 1600 \
    --gpu-memory-utilization 0.93 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}'

for i in $(seq 1 240); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY after $((i*5))s"; break; }
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo DIED; docker logs "$NAME" 2>&1 | tail -12; exit 1; }
  sleep 5
done

echo "=== MEM POLICY"; docker exec "$NAME" sh -c 'cat /proc/self/status | grep -E "Cpus_allowed_list|Mems_allowed_list"' 2>/dev/null
echo "=== PLE (before load)"; docker logs "$NAME" 2>&1 | grep -a "PLE offload host wait" | tail -1
echo "=== LADDER C1/C2/C4 (agentic shape)"
python3 /tmp/bench_ladder.py --port "$PORT" --model anonpin --rungs 1,2,4 --reps 3 --tokens 256 2>&1 | tail -5
echo "=== PLE (after load)"; docker logs "$NAME" 2>&1 | grep -a "PLE offload host wait" | tail -2
echo "=== CLEANUP + RESTORE PROD"
docker rm -f "$NAME" >/dev/null 2>&1
sleep 10
systemctl --user start llama-swap.service
echo "prod restart requested"
echo "===DONE $OUT"
