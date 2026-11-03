#!/bin/bash
# V-Q8 KV port test: boot with rebuilt .so + edited py, greedy A/B OFF vs ON
# usage: bash vq8_test.sh <off|on> <port>
MODE=$1; PORT=$2
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
WT=/srv/patch-stage/v031-merge-recon/wt
SO=$WT/build/temp.linux-x86_64-cpython-312/_gfx906_fa_C.cpython-312-x86_64-linux-gnu.so
PYD=/usr/local/lib/python3.12/dist-packages/vllm
CTR=vq8-$MODE
docker rm -f $CTR >/dev/null 2>&1; sleep 3
FLAG=""
[ "$MODE" = "on" ] && FLAG="-e GFX906_FA_INT8_KV_V=1"
docker create --name $CTR --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video \
  --ipc host --network host \
  -v /srv/models:/models:ro \
  -v $SO:$PYD/_gfx906_fa_C.cpython-312-x86_64-linux-gnu.so:ro \
  -v $WT/vllm/gfx906_fa/gfx906_fa_paged.py:$PYD/gfx906_fa/gfx906_fa_paged.py:ro \
  -v $WT/vllm/gfx906_fa/gfx906_fa_backend.py:$PYD/gfx906_fa/gfx906_fa_backend.py:ro \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  $FLAG \
  $IMG vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    --served-model-name vq8 --tensor-parallel-size 4 --dtype float16 \
    --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port $PORT \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}' \
    >/dev/null 2>&1
docker start $CTR >/dev/null
for i in $(seq 1 240); do
  curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/health && { echo "READY $MODE"; exit 0; }
  docker ps --format '{{.Names}}' | grep -qx $CTR || { echo "DIED $MODE"; docker logs $CTR 2>&1 | grep -oE '(RuntimeError|Error|HIP error|ValueError|TORCH_CHECK)[^\]{0,140}' | sort -u | head -6; exit 1; }
  sleep 5
done
echo "TIMEOUT $MODE"; exit 1
