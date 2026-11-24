#!/bin/bash
# Boot warm-up: one small request through the disagg proxy so P's prefill compile and D's decode
# compile happen BEFORE any user request. Long timeout so it can never be aborted mid-transfer.
# Mounted into the container; deliberately a file so it cannot break the launcher's quoting.
set -u
PORT="${1:-8500}"
MODEL_ID="${2:-Qwen-27B}"
sleep "${WARMUP_DELAY:-5}"
curl -s -o /dev/null --max-time 900 \
  -w "[split] warmup http=%{http_code} t=%{time_total}s\n" \
  -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_ID}\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"warmup\"}]}" \
  || echo "[split] warmup failed rc=$?"
