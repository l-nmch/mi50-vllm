#!/bin/bash
# kv_gate_ctl.sh — same-arm control: boot packed OFF a second time, probe, diff vs the first OFF arm.
set -u
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt
D=/usr/local/lib/python3.12/dist-packages/vllm
OUT=/srv/patch-stage/bench/results/kvgate_20261021_032657
C=kv-ctl-ctr
docker rm -f "$C" >/dev/null 2>&1
docker create --name "$C" --device=/dev/kfd --device=/dev/dri \
  --group-add 993 --group-add video --ipc host --network host \
  -v /srv/models:/models:ro \
  -v /srv/cache/vllm:/root/.cache/vllm -v /srv/cache/triton:/root/.triton \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
  -e GFX906_FA_PACKED_KV=0 \
  "$IMG" vllm serve "$MODEL" --served-model-name gate \
    --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 --max-model-len 262144 \
    --max-num-seqs 16 --max-num-batched-tokens 4095 \
    --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port 8733 \
    --enable-prefix-caching >/dev/null 2>&1
docker cp "$WT/vllm/gfx906_fa/gfx906_fa_backend.py" "$C:$D/gfx906_fa/gfx906_fa_backend.py"
docker cp "$WT/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py" "$C:$D/v1/attention/ops/triton_reshape_and_cache_flash.py"
docker cp "$WT/vllm/v1/core/kv_cache_utils.py" "$C:$D/v1/core/kv_cache_utils.py"
docker start "$C" >/dev/null
for i in $(seq 1 300); do
  curl -s "http://127.0.0.1:8733/health" >/dev/null 2>&1 && { echo "[ctl] READY after $((i*5))s"; break; }
  docker ps --format '{{.Names}}' | grep -qx "$C" || { echo "[ctl] DIED"; docker logs "$C" 2>&1 | tail -15; exit 1; }
  sleep 5
done
python3 - 8733 "$OUT/off2.json" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
prompts = [
 "What is the derivative of f(x) = x^3 sin(x)? Show each step.",
 "Explain why the sky is blue in two sentences.",
 "def fibonacci(n):  # complete the function",
 "The capital of Australia is",
 "Translate 'the quick brown fox' into French:",
 "What is 17 * 23?",
 "List the first five prime numbers:",
 "In one sentence, what causes tides?",
 "Q: What year did the Berlin Wall fall?\nA:",
 "Write a Python one-liner that reverses a string:",
]
res = []
for p in prompts:
    body = json.dumps({"model":"gate","prompt":p,"max_tokens":1,"temperature":0,
                       "logprobs":5,"seed":0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                 data=body, headers={"Content-Type":"application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    ch = d["choices"][0]
    res.append({"prompt":p,"token":ch.get("text"),"top":ch["logprobs"]["top_logprobs"][0]})
json.dump(res, open(out,"w"), indent=1)
print("probed ->", out)
PY
docker rm -f "$C" >/dev/null 2>&1
python3 - "$OUT/off.json" "$OUT/off2.json" "$OUT/on.json" <<'PY'
import json, sys
a, b, c = (json.load(open(f)) for f in sys.argv[1:4])
def diff(x, y):
    worst = 0.0; setd = 0; tokd = 0
    for p, q in zip(x, y):
        if p["token"] != q["token"]: tokd += 1
        if set(p["top"]) != set(q["top"]): setd += 1
        for t in set(p["top"]) & set(q["top"]):
            worst = max(worst, abs(p["top"][t] - q["top"][t]))
    return tokd, setd, worst
for name, pair in (("OFF1 vs OFF2 (boot noise)", (a, b)), ("OFF1 vs PACKED", (a, c))):
    t, s, w = diff(*pair)
    print(f"{name}: top1_differs={t}/10  top5_set_differs={s}/10  max|dlogprob|={w:.4f}")
PY
