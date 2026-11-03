#!/bin/bash
# wave8_int8ar.sh — VLLM_GFX906_INT8_AR=1 numerics A/B on ptqr-mc.
# Divergence gate: greedy output vs the fp16 reference (/tmp/ref_pin5.txt, same prompt/flags).
set -u
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt
SP=/usr/local/lib/python3.12/dist-packages/vllm
C=i8ar-ctr
PORT=8874

docker rm -f $C >/dev/null 2>&1
sleep 3
docker create --name $C --device=/dev/kfd --device=/dev/dri \
  --group-add 993 --group-add video --ipc host --network host \
  -v /srv/models:/models:ro \
  -v "$WT/vllm/distributed/parallel_state.py:$SP/distributed/parallel_state.py:ro" \
  -v "$WT/vllm/model_executor/models/qwen3_dflash.py:$SP/model_executor/models/qwen3_dflash.py:ro" \
  -v "$WT/vllm/model_executor/models/qwen3_dflash2.py:$SP/model_executor/models/qwen3_dflash2.py:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  -e VLLM_GFX906_INT8_AR=1 \
  "$IMG" vllm serve "$MODEL" --served-model-name i8ar \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.90 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
    >/dev/null 2>&1
docker start $C >/dev/null
echo "waiting READY on :$PORT ..."
for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY"; break; }
  docker ps --format '{{.Names}}' | grep -qx $C || { echo DIED; docker logs $C 2>&1 | grep -aoE '(RuntimeError|KeyError|ImportError|AttributeError)[^\\]{0,120}' | sort -u | head -4; exit 1; }
  sleep 5
done

echo "--- greedy output vs fp16 reference ---"
curl -s --max-time 90 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"i8ar","prompt":"What is the derivative of f(x) = x^3 sin(x)? Show each step.","max_tokens":128,"temperature":0}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"][:600])' > /tmp/out_i8ar.txt
if diff -q /tmp/ref_pin5.txt /tmp/out_i8ar.txt >/dev/null 2>&1; then
  echo "GATE: BYTE-IDENTICAL"
else
  echo "GATE: DIFFERS"
  diff /tmp/ref_pin5.txt /tmp/out_i8ar.txt | head -8
fi
echo "--- full output (coherence check) ---"
cat /tmp/out_i8ar.txt

echo "=== C1 @1024 x2 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT i8ar 1024 1 2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT i8ar 1024 1 2>&1 | tail -1
echo "=== C16 @4095 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT i8ar 4095 16 2>&1 | tail -1
echo "=== C6 / C12 ==="
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT i8ar 1024 6  2>&1 | tail -1
python3 /srv/patch-stage/bench/fleet_sweep.py $PORT i8ar 1024 12 2>&1 | tail -1
echo "--- acceptance ---"
docker logs $C 2>&1 | grep -a 'Mean acceptance length' | tail -1
