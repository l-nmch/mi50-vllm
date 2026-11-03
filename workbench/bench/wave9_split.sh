#!/bin/bash
# wave9_split.sh — decompose the C16 remainder: tracer regions for draft forward,
# lm_head (logits) and sampler, alongside the existing gdn/fa/AR regions. Eager boot
# (Python must run per step); timing is production-valid at C16 since eager == graphed.
set -u
IMG=vllm-gfx906:0.31.0-dot4-tiled-dlwin
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt
SP=/usr/local/lib/python3.12/dist-packages/vllm
TR=/srv/patch-stage/bench/trace
C=split-ctr
PORT=8876

mkdir -p $TR/pristine
docker run --rm $IMG cat $SP/model_executor/layers/logits_processor.py > $TR/pristine/logits_processor.py
docker run --rm $IMG cat $SP/v1/sample/sampler.py > $TR/pristine/sampler.py
cp $WT/vllm/model_executor/models/qwen3_dflash2.py $TR/pristine/qwen3_dflash2.py
cp $WT/vllm/model_executor/models/qwen3_dflash.py $TR/pristine/qwen3_dflash.py

python3 - <<'PYEOF'
TR = "/srv/patch-stage/bench/trace"

def patch(path, block, marker):
    s = open(path).read()
    if marker in s:
        print(path, "already patched"); return
    open(path, "w").write(s + block)
    print(path, "patched")

LOGITS = '''

# --- GFX906 logits tracer (measurement build only) ---------------------------------
def _gfx906_install_logits_tracer():
    import vllm.gfx906_trace as _tr
    if not _tr.ENABLED:
        return
    _orig = LogitsProcessor.forward

    def _traced(self, *a, **kw):
        with _tr.region("lm_head"):
            return _orig(self, *a, **kw)

    LogitsProcessor.forward = _traced


try:
    _gfx906_install_logits_tracer()
except Exception as _e:
    print("[GFX906-TRACE] logits tracer not installed:", _e, flush=True)
'''

SAMPLER = '''

# --- GFX906 sampler tracer (measurement build only) --------------------------------
def _gfx906_install_sampler_tracer():
    import vllm.gfx906_trace as _tr
    if not _tr.ENABLED:
        return
    _orig = Sampler.forward

    def _traced(self, *a, **kw):
        with _tr.region("sampler"):
            return _orig(self, *a, **kw)

    Sampler.forward = _traced


try:
    _gfx906_install_sampler_tracer()
except Exception as _e:
    print("[GFX906-TRACE] sampler tracer not installed:", _e, flush=True)
'''

DRAFT = '''

# --- GFX906 draft tracer (measurement build only) ----------------------------------
def _gfx906_install_draft_tracer():
    import vllm.gfx906_trace as _tr
    if not _tr.ENABLED:
        return
    _orig = DFlash2Qwen3ForCausalLM.forward

    def _traced(self, *a, **kw):
        with _tr.region("draft"):
            return _orig(self, *a, **kw)

    DFlash2Qwen3ForCausalLM.forward = _traced


try:
    _gfx906_install_draft_tracer()
except Exception as _e:
    print("[GFX906-TRACE] draft tracer not installed:", _e, flush=True)
'''

patch(f"{TR}/pristine/logits_processor.py", LOGITS, "_gfx906_install_logits_tracer")
patch(f"{TR}/pristine/sampler.py", SAMPLER, "_gfx906_install_sampler_tracer")
patch(f"{TR}/pristine/qwen3_dflash2.py", DRAFT, "_gfx906_install_draft_tracer")
PYEOF

docker rm -f $C >/dev/null 2>&1
sleep 3
docker create --name $C --device=/dev/kfd --device=/dev/dri \
  --group-add 993 --group-add video --ipc host --network host \
  -v /srv/models:/models:ro \
  -v "$TR/qwen3_next.py:$SP/model_executor/models/qwen3_next.py:ro" \
  -v "$TR/parallel_state.py:$SP/distributed/parallel_state.py:ro" \
  -v "$TR/gfx906_trace.py:$SP/gfx906_trace.py:ro" \
  -v "$TR/pristine/logits_processor.py:$SP/model_executor/layers/logits_processor.py:ro" \
  -v "$TR/pristine/sampler.py:$SP/v1/sample/sampler.py:ro" \
  -v "$TR/pristine/qwen3_dflash2.py:$SP/model_executor/models/qwen3_dflash2.py:ro" \
  -v "$TR/pristine/qwen3_dflash.py:$SP/model_executor/models/qwen3_dflash.py:ro" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  -e VLLM_GFX906_TRACE=1 \
  "$IMG" vllm serve "$MODEL" --served-model-name split \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 32768 \
    --max-num-seqs 16 --max-num-batched-tokens 1632 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --enable-prefix-caching --per-request-spec-decode-metrics detailed \
    --enforce-eager \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}" \
    >/dev/null 2>&1
docker start $C >/dev/null
echo "waiting READY on :$PORT ..."
for i in $(seq 1 220); do
  curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" && { echo "READY"; break; }
  docker ps --format '{{.Names}}' | grep -qx $C || { echo DIED; docker logs $C 2>&1 | grep -aE 'Error|Traceback' | grep -v frames | head -8; exit 1; }
  sleep 5
done

req() { seq 1 "$1" | xargs -P "$1" -I{} sh -c "curl -s --max-time 900 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"split\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step. (\$2 r{})\",\"max_tokens\":\$3,\"temperature\":0}' >/dev/null"; }

echo "--- burn ---"
req 1 256 burn
echo "--- C16 window: 16 x 256 ---"
docker exec $C bash -lc 'rm -f /tmp/gfx906_trace_dump; touch /tmp/gfx906_trace_dump'
sleep 3
req 16 256 c16
docker exec $C bash -lc 'touch /tmp/gfx906_trace_dump'
sleep 5
echo "=== SPLIT TRACE (one rank) ==="
docker logs $C 2>&1 | grep 'GFX906-TRACE' | tail -10
