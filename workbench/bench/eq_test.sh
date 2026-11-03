#!/bin/bash
# eq_test.sh — GDN kernel output-equivalence test on the champ image.
# Boots the champ image twice (kernel off / kernel on) with the DRAFT DISABLED,
# runs one greedy 32-token completion with logprobs, saves both, diffs them.
set -u
IMG=${IMG:-vllm-gfx906:0.31.0-dot4-tiled-dlwin}
SP=/usr/local/lib/python3.12/dist-packages/vllm
WT=/srv/patch-stage/v031-merge-recon/wt
OUT=${OUT:-/srv/patch-stage/bench/results/eq}
mkdir -p "$OUT"
PROMPT='What is the derivative of f(x) = x^3 sin(x)? Show each step.'

run_arm() {
  local arm=$1 port=$2
  local extra_env="" post=""
  if [ "$arm" = gdn ]; then
    extra_env="-e VLLM_GFX906_MGK_GDN=1 -e VLLM_GFX906_MGK_MLP=0 -e VLLM_GFX906_MGK_LIB=/usr/local/lib/libmgk_serve.so"
    post="yes"
  fi
  docker rm -f "eq-$arm" >/dev/null 2>&1
  # shellcheck disable=SC2086
  docker create --name "eq-$arm" \
    --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video \
    --ipc host --network host \
    -v /srv/models:/models:ro \
    -v $WT/vllm/model_executor/models/qwen3_dflash.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro \
    -v $WT/vllm/model_executor/models/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
    -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
    -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 $extra_env \
    "$IMG" vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
      --served-model-name "eq-$arm" \
      --tensor-parallel-size 4 --dtype float16 --kv-cache-dtype float16 \
      --mamba-ssm-cache-dtype float32 \
      --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 4095 \
      --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port "$port" \
      --compilation-config '{"cudagraph_capture_sizes":[8,4,2,1]}' >/dev/null
  if [ "$post" = yes ]; then
    docker cp "$WT/vllm/gfx906_mgk/libmgk_serve.so" "eq-$arm:/usr/local/lib/libmgk_serve.so"
    docker cp /tmp/mgkmin "eq-$arm:$SP/gfx906_mgk"
    docker cp "$WT/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" \
      "eq-$arm:$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
  fi
  docker start "eq-$arm" >/dev/null
  echo "[$(date -u +%H:%M:%S)] $arm: waiting READY"
  for i in $(seq 1 240); do
    if curl -sf "localhost:$port/health" >/dev/null 2>&1; then echo "[$(date -u +%H:%M:%S)] $arm READY"; break; fi
    if ! docker ps --format '{{.Names}}' | grep -q "eq-$arm"; then echo "[$(date -u +%H:%M:%S)] $arm DIED"; docker logs "eq-$arm" 2>&1 | tail -20; return 1; fi
    sleep 5
  done
  python3 - "$port" "eq-$arm" "$OUT/$arm.json" "$PROMPT" << 'PY'
import json, sys, urllib.request
port, model, out, prompt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
payload = {"model": model, "prompt": prompt, "max_tokens": 32, "temperature": 0,
           "seed": 0, "logprobs": 5, "echo": False, "ignore_eos": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.loads(r.read())
json.dump(d, open(out, "w"))
print("saved", out, "text:", repr(d["choices"][0]["text"][:60]))
PY
  docker stop "eq-$arm" >/dev/null 2>&1
  docker rm -f "eq-$arm" >/dev/null 2>&1
}

run_arm base 8751 || exit 1
run_arm gdn 8752 || exit 1

python3 - "$OUT" << 'PY'
import json, sys
out = sys.argv[1]
a = json.load(open(f"{out}/base.json"))
b = json.load(open(f"{out}/gdn.json"))
ta, tb = a["choices"][0]["text"], b["choices"][0]["text"]
la = a["choices"][0]["logprobs"]["tokens"]
lb = b["choices"][0]["logprobs"]["tokens"]
print("=== EQUIVALENCE ===")
print("identical text:", ta == tb, "| len", len(ta), "vs", len(tb))
print("identical tokens(pre-32):", la[:32] == lb[:32])
n = min(len(la), len(lb))
first = next((i for i in range(n) if la[i] != lb[i]), None)
print("first differing token index:", first)
if first is not None:
    print("base token:", repr(la[first]), "gdn token:", repr(lb[first]))
    sa = a["choices"][0]["logprobs"]["top_logprobs"][first]
    sb = b["choices"][0]["logprobs"]["top_logprobs"][first]
    print("base top5:", {k: round(v, 3) for k, v in sa.items()})
    print("gdn  top5:", {k: round(v, 3) for k, v in sb.items()})
PY
echo "[$(date -u +%H:%M:%S)] EQ DONE"
