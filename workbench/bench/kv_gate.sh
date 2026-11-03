#!/bin/bash
# kv_gate.sh — numerics gate for the packed KV cell.
# Boots TP4 (no spec decode) with packed OFF then ON, probes the same prompts
# with logprobs=5, and diffs the top-5 sets / logprob deltas.
set -u
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
WT=/srv/patch-stage/v031-merge-recon/wt
D=/usr/local/lib/python3.12/dist-packages/vllm
PC="$WT/vllm/gfx906_fa/gfx906_fa_backend.py:$D/gfx906_fa/gfx906_fa_backend.py \
$WT/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py:$D/v1/attention/ops/triton_reshape_and_cache_flash.py \
$WT/vllm/v1/core/kv_cache_utils.py:$D/v1/core/kv_cache_utils.py"
OUT=/srv/patch-stage/bench/results/kvgate_$(date -u +%Y%m%d_%H%M%S)
mkdir -p "$OUT"

boot() { # boot <tag> <packed01> <port>
  local tag=$1 packed=$2 port=$3 c=kv-$1-ctr
  docker rm -f "$c" >/dev/null 2>&1
  docker create --name "$c" --device=/dev/kfd --device=/dev/dri \
    --group-add 993 --group-add video --ipc host --network host \
    -v /srv/models:/models:ro \
    -v /srv/cache/vllm:/root/.cache/vllm -v /srv/cache/triton:/root/.triton \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
    -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
    -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
    -e GFX906_FA_PACKED_KV=$packed \
    "$IMG" vllm serve "$MODEL" --served-model-name gate \
      --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
      --mamba-ssm-cache-dtype float32 --max-model-len 262144 \
      --max-num-seqs 16 --max-num-batched-tokens 4095 \
      --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$port" \
      --enable-prefix-caching >/dev/null 2>&1
  for pair in $PC; do
    src=${pair%%:*}; dst=${pair#*:}
    mkdir -p "$(dirname "$dst")" 2>/dev/null
    docker cp "$src" "$c:$dst"
  done
  docker start "$c" >/dev/null
  for i in $(seq 1 300); do
    curl -s "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { echo "[$tag] READY after $((i*5))s"; break; }
    docker ps --format '{{.Names}}' | grep -qx "$c" || { echo "[$tag] DIED"; docker logs "$c" 2>&1 | tail -15; exit 1; }
    sleep 5
  done
}

probe() { # probe <port> <out.json>
  python3 - "$1" "$2" <<'PY'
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
    top = ch["logprobs"]["top_logprobs"][0] if ch.get("logprobs") else {}
    res.append({"prompt":p,"token":ch.get("text"),"top":top})
json.dump(res, open(out,"w"), indent=1)
print(f"probed {len(res)} prompts -> {out}")
PY
}

compare() { # compare <a.json> <b.json>
  python3 - "$1" "$2" <<'PY'
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
worst = 0.0; setdiff = 0; tokdiff = 0
for x, y in zip(a, b):
    if x["token"] != y["token"]: tokdiff += 1
    ta, tb = x["top"], y["top"]
    if set(ta) != set(tb): setdiff += 1
    for tok in set(ta) & set(tb):
        worst = max(worst, abs(ta[tok] - tb[tok]))
print(f"prompts={len(a)}  top1_differs={tokdiff}  top5_set_differs={setdiff}  max|dlogprob|={worst:.4f}")
PY
}

echo "== arm A: packed OFF =="; boot off 0 8731
probe 8731 "$OUT/off.json"
docker rm -f kv-off-ctr >/dev/null 2>&1
sleep 5
echo "== arm B: packed ON =="; boot on 1 8732
probe 8732 "$OUT/on.json"
docker rm -f kv-on-ctr >/dev/null 2>&1
echo "== compare =="; compare "$OUT/off.json" "$OUT/on.json" | tee "$OUT/summary.txt"
echo "OUT=$OUT"
