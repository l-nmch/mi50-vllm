#!/usr/bin/env bash
# boot_gate.sh — v2 (2026-11-06). Refuse to call a boot "good" until it can actually serve.
#
# WHAT IS UPSTREAM, WHAT IS OURS
#   Upstream (vLLM, verified in our own install):
#     * `vllm bench serve --ready-check-timeout-sec` -> benchmarks/lib/ready_checker.py `wait_for_endpoint`:
#       sends a REAL request and retries until it succeeds, and RAISES "Initial test run failed" when it cannot.
#     * `--num-warmups` + `--random-input-len/--random-output-len`: the shape warm-up. A per-shape first request
#       costs a one-off compile (measured 191 s on the 27B), so each production shape must be exercised once.
#   Ours (no upstream equivalent — see the T0.3 spec §"Is our gate doing upstream work?"):
#     * two-role aggregation: P and D both answer AND the proxy answers with both roles ok;
#     * the KV band (`GPU KV cache size` within [min,max]) — the auto-sizer has silently produced bad pools;
#     * the gfx906 capture-refusal check (FULL cudagraph silently downgraded);
#     * reading the engine log from a mounted file, because our engines do not log KV size to stdout.
#
# USAGE
#   boot_gate.sh --exec CTR --model NAME --tokenizer PATH --ladder "2048,8192" \
#                [--p 8100] [--d 8101] [--proxy 8500] [--log-file /logs/prefill-*.log] \
#                [--kv-min N] [--kv-max N] [--timeout 600] [--require-capture] [--container CTR]
#
#   --exec       container that has vllm installed AND a GPU visible (the bench client imports vllm, which
#                queries the device at import time — it cannot run on a GPU-less host). Use "local" when the
#                gate runs INSIDE the engine container (prod's supervisor does exactly this).
#   --container  container whose log / docker-logs to read for the KV band (defaults to --exec).
#   --proxy      if given, the bench targets the proxy (end-to-end, P and D in the path).
#
# EXIT: 0 = gate passed (safe to start traffic). 1 = refused. 2 = usage error.
set -u
EXEC=""; CTR=""; MODEL=""; TOKENIZER=""; LADDER=""; P_PORT=""; D_PORT=""; PROXY=""
LOG_FILE=""; KV_MIN=0; KV_MAX=0; TIMEOUT=600; REQUIRE_CAPTURE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --exec) EXEC=$2; shift 2 ;;
    --container) CTR=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --tokenizer) TOKENIZER=$2; shift 2 ;;
    --ladder) LADDER=$2; shift 2 ;;
    --p) P_PORT=$2; shift 2 ;;
    --d) D_PORT=$2; shift 2 ;;
    --proxy) PROXY=$2; shift 2 ;;
    --log-file) LOG_FILE=$2; shift 2 ;;
    --kv-min) KV_MIN=$2; shift 2 ;;
    --kv-max) KV_MAX=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --require-capture) REQUIRE_CAPTURE=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "[gate] unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$EXEC" ]  || { echo "[gate] --exec is required" >&2; exit 2; }
[ -n "$MODEL" ] || { echo "[gate] --model is required" >&2; exit 2; }
[ -n "$CTR" ]   || CTR="$EXEC"

fail=0
say(){ echo "[gate] $*"; }
bad(){ echo "[gate] FAIL: $*"; fail=1; }
deadline=$(( $(date +%s) + TIMEOUT ))

# ---------------------------------------------------------------- 1. roles answer
wait_health(){ # port label
  local port=$1 label=$2 code
  while [ "$(date +%s)" -lt "$deadline" ]; do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null)
    [ "$code" = "200" ] && { say "$label /health 200 (:$port)"; return 0; }
    sleep 4
  done
  bad "$label never answered /health on :$port within ${TIMEOUT}s"; return 1
}
[ -n "$P_PORT" ] && { wait_health "$P_PORT" prefill || fail=1; }
[ -n "$D_PORT" ] && { wait_health "$D_PORT" decode  || fail=1; }
if [ -n "$PROXY" ]; then
  wait_health "$PROXY" proxy || fail=1
  body=$(curl -s --max-time 5 "http://127.0.0.1:$PROXY/health" 2>/dev/null)
  case "$body" in
    *'"ready":true'*) say "proxy ready:true" ;;
    *) bad "proxy reports not-ready: ${body:-<empty>}" ;;
  esac
  [ "$fail" != 0 ] && { say "REFUSED before the probe — a role is not answering"; exit 1; }
fi

# ---------------------------------------------------------------- 2. KV band (ours)
kv_log(){ if [ -n "$LOG_FILE" ]; then
            if [ -f "$LOG_FILE" ]; then cat "$LOG_FILE" 2>/dev/null
            elif [ "$CTR" = local ]; then cat "$LOG_FILE" 2>/dev/null
            else docker exec "$CTR" sh -c "cat $LOG_FILE" 2>/dev/null; fi
          elif [ "$CTR" = local ]; then echo ""
          else docker logs "$CTR" 2>&1; fi; }
KV=$(kv_log | grep -aoE 'GPU KV cache size: [0-9,]+ tokens' | tail -1 | grep -oE '[0-9,]+' | tr -d ',')
if [ -z "$KV" ]; then
  bad "no 'GPU KV cache size' line in the log (tried ${LOG_FILE:-docker logs $CTR})"
else
  say "KV tokens: $KV"
  [ "$KV_MIN" -gt 0 ] && [ "$KV" -lt "$KV_MIN" ] && bad "KV $KV below required minimum $KV_MIN"
  [ "$KV_MAX" -gt 0 ] && [ "$KV" -gt "$KV_MAX" ] && bad "KV $KV above required maximum $KV_MAX"
fi

# ---------------------------------------------------------------- 3. capture (gfx906 fork)
if [ "$REQUIRE_CAPTURE" = 1 ]; then
  if kv_log | grep -qa "cannot run inside a full cudagraph"; then
    bad "FULL cudagraph refused — engine silently on FULL_AND_PIECEWISE"
  else
    say "capture: no FULL-refusal warning"
  fi
fi

# ---------------------------------------------------------------- 4. upstream probe + shape warm-up
# One `vllm bench serve` per rung. Each call: waits until a real request succeeds (--ready-check-timeout-sec),
# then sends --num-warmups + --num-prompts at exactly this shape. Any rung that cannot serve refuses the boot.
TARGET=${PROXY:-$P_PORT}
[ -n "$TARGET" ] || { bad "no --proxy or --p to probe"; TARGET=0; }

bench_rung(){ # $1 = input tokens
  local r=$1 out rc ttft tpot
  local CMD="vllm bench serve --backend openai \
      --base-url http://127.0.0.1:${TARGET} --model '${MODEL}' \
      ${TOKENIZER:+--tokenizer '${TOKENIZER}'} \
      --dataset-name random --random-input-len ${r} --random-output-len 128 \
      --num-prompts 1 --num-warmups 1 --ready-check-timeout-sec 120 --disable-tqdm"
  if [ "$EXEC" = local ]; then out=$(bash -lc "$CMD" 2>&1); else out=$(docker exec "$EXEC" bash -lc "$CMD" 2>&1); fi
  rc=$?
  if [ $rc -ne 0 ] || echo "$out" | grep -q "Initial test run failed"; then
    echo "[gate] FAIL: rung ${r} — upstream probe refused:"
    echo "$out" | grep -E "Initial test run failed|Error|error" | tail -3 | sed 's/^/        /'
    return 1
  fi
  ttft=$(echo "$out" | grep -oE "Mean TTFT \(ms\): *[0-9.]+" | grep -oE "[0-9.]+$")
  tpot=$(echo "$out" | grep -oE "Mean TPOT \(ms\): *[0-9.]+" | grep -oE "[0-9.]+$")
  say "rung ${r}: served · TTFT ${ttft:-?} ms · TPOT ${tpot:-?} ms"
  return 0
}

if [ "$fail" = 0 ]; then
  if [ -n "$LADDER" ]; then
    IFS=',' read -ra RUNGS <<< "$LADDER"
    for r in "${RUNGS[@]}"; do bench_rung "$r" || { fail=1; break; }; done
  else
    bench_rung 2048 || fail=1
  fi
fi

# ---------------------------------------------------------------- verdict
if [ "$fail" = 0 ]; then say "PASS — this boot may serve traffic"; exit 0; fi
say "REFUSED — do not send traffic to this boot"; exit 1
