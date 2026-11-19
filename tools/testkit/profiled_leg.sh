#!/usr/bin/env bash
# profiled_leg.sh <C> [outdir] — one ladder leg at concurrency C under rocprof-sys sampling.
# CPU samples + GPU kernel tracing, no attach support required (launch-wrapped).
set -uo pipefail
C=${1:?usage: profiled_leg.sh <concurrency> [outdir]}
OUT=${2:-/tmp/prof}
MODEL=${MODEL:-/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR}
PROXY=${PROXY:-http://127.0.0.1:8500}
mkdir -p "$OUT"; cd "$OUT" || exit 1
echo "[profiled_leg] C=$C out=$OUT"
/opt/rocm/bin/rocprof-sys-run --sample --trace-gpu --trace-fork -- \
  vllm bench serve --backend openai --base-url "$PROXY" --model Qwen-27B \
    --tokenizer "$MODEL" --dataset-name random --random-input-len 2048 \
    --random-output-len 128 --num-prompts "$C" --max-concurrency "$C" \
    --num-warmups 1 --ready-check-timeout-sec 120 --disable-tqdm 2>&1 \
  | grep -E "Mean TPOT|Mean TTFT|Successful requests|Failed requests" || true
t=$(ls -t "$OUT"/*/*/perfetto-trace-*.proto 2>/dev/null | head -1)
[ -n "$t" ] && echo "[profiled_leg] trace: $t" || echo "[profiled_leg] NO TRACE PRODUCED"
