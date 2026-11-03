#!/bin/bash
# boot_gate.sh — refuse to call a boot "good" until it passes the documented checks.
#
#   boot_gate.sh <port> <container> [options]
#     --model NAME        served model name (default: auto-detect from /v1/models)
#     --kv-min N          minimum KV tokens expected (e.g. 350000)
#     --kv-max N          maximum KV tokens expected (guards against a bad config)
#     --min-mal X         minimum mean acceptance length from the log (spec lanes)
#     --tokens N          probe length (default 64)
#     --require-capture   fail if the log shows FULL capture was refused
#     --wait S            seconds to wait for /health (default 300; 5 for a dry run)
#
# Why: today two "healthy" boots were not healthy. `w8a8_col` returned /health 200 and then died on
# the first forward; Flash-Next silently downgraded FULL -> FULL_AND_PIECEWISE. A gate that only asks
# /health reproduces that class of failure forever.
#
# Exit 0 = all checks passed. Exit 1 = at least one failed (details on stdout).
set -u
PORT=${1:?usage: boot_gate.sh <port> <container> [opts]}
CTR=${2:?usage: boot_gate.sh <port> <container> [opts]}
shift 2
MODEL=""; KV_MIN=0; KV_MAX=0; MIN_MAL=""; TOKENS=64; REQUIRE_CAPTURE=0; WAIT_S=300
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --kv-min) KV_MIN=$2; shift 2 ;;
    --kv-max) KV_MAX=$2; shift 2 ;;
    --min-mal) MIN_MAL=$2; shift 2 ;;
    --tokens) TOKENS=$2; shift 2 ;;
    --require-capture) REQUIRE_CAPTURE=1; shift ;;
    --wait) WAIT_S=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

fail=0
say(){ echo "[gate] $*"; }
bad(){ echo "[gate] FAIL: $*"; fail=1; }

# 1. health
deadline=$(( $(date +%s) + WAIT_S ))
until curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health"; do
  [ "$(date +%s)" -ge "$deadline" ] && { bad "no /health after ${WAIT_S}s"; exit 1; }
  sleep 5
done
say "health OK"

# 2. model name
if [ -z "$MODEL" ]; then
  MODEL=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null)
fi
[ -n "$MODEL" ] && say "model: $MODEL" || bad "cannot resolve served model name"

# 3. KV cache band (from the container log)
KV=$(docker logs "$CTR" 2>&1 | grep -aoE 'GPU KV cache size: [0-9,]+ tokens' | tail -1 | grep -oE '[0-9,]+' | tr -d ',')
if [ -z "$KV" ]; then
  bad "no 'GPU KV cache size' line in the log"
else
  say "KV tokens: $KV"
  [ "$KV_MIN" -gt 0 ] && [ "$KV" -lt "$KV_MIN" ] && bad "KV $KV below expected minimum $KV_MIN"
  [ "$KV_MAX" -gt 0 ] && [ "$KV" -gt "$KV_MAX" ] && bad "KV $KV above expected maximum $KV_MAX"
fi

# 4. capture mode (Flash-Next must not silently fall back)
if [ "$REQUIRE_CAPTURE" = 1 ]; then
  if docker logs "$CTR" 2>&1 | grep -qa "cannot run inside a full cudagraph"; then
    bad "FULL cudagraph refused (PLE mid-graph D2H) — engine is on FULL_AND_PIECEWISE"
  else
    say "capture: no FULL-refusal warning"
  fi
fi

# 5. a REAL completion — the check that would have caught w8a8_col
BODY=$(printf '{"model":"%s","prompt":"What is 2+2?","max_tokens":%d,"temperature":0}' "$MODEL" "$TOKENS")
OUT=$(curl -s --max-time 900 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' -d "$BODY")
echo "$OUT" | python3 -c '
import json,sys
d=json.load(sys.stdin)
u=d.get("usage",{}); n=u.get("completion_tokens",0)
txt=d.get("choices",[{}])[0].get("text","")
print(f"[gate] probe: {n} tokens, {len(txt)} chars")
sys.exit(0 if n>0 else 1)
' && say "first-token probe OK" || bad "completion probe returned nothing (engine died on first forward?)"

# 6. acceptance (spec lanes)
if [ -n "$MIN_MAL" ]; then
  MAL=$(docker logs "$CTR" 2>&1 | grep -aoE 'Mean accepted length:? *[0-9.]+' | tail -1 | grep -oE '[0-9.]+$')
  if [ -z "$MAL" ]; then
    say "MAL not present in log yet (may need traffic); not failing"
  else
    say "MAL: $MAL"
    python3 -c "import sys; sys.exit(0 if float('$MAL') >= float('$MIN_MAL') else 1)" \
      && say "MAL >= $MIN_MAL" || bad "MAL $MAL below required $MIN_MAL"
  fi
fi

[ "$fail" = 0 ] && { say "PASS"; exit 0; } || { say "FAILED — do not serve this boot"; exit 1; }
