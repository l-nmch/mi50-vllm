#!/usr/bin/env bash
# split_supervisor.sh — PID 1 for the 27B P/D split. v2.
#
# Why this exists: both engines must live in ONE container on this box (cross-container HIP IPC
# fails — `hipIpcGetMemHandle failed` / `NCCL error ... unhandled cuda error`, re-tested
# 2026-11-07), and the previous `bash -lc '... ; exec sleep infinity'` let an engine die while
# the container still reported Up.
#
# Semantics copied from vLLM's supervisor (entrypoints/launchers/dp_supervisor.py):
#   probe each child's /health on an interval · tolerate 1 failure before ready, N consecutive
#   after ready · retry connection errors · log WHICH child failed · tear down the group cleanly.
#
# Recovery model (measured 2026-11-07): a restarted role CANNOT initialise while the other engine
# is live — 3/3 attempts died with `Engine core initialization failed` (the same PLX/RCCL
# constraint that forces one container). So there is no per-role rescue: on a dead or
# persistently unhealthy role the supervisor logs WHICH one, tears both down, and exits non-zero
# so docker's --restart=on-failure reboots the split as a unit. That is upstream's own model
# (dp_supervisor shuts down when a child goes unhealthy; the orchestrator restarts).
#
# All events are written to stdout AND /logs/supervisor-<ts>.log so the evidence survives the
# container being recreated.
set -u

PROBE_INTERVAL_S="${PROBE_INTERVAL_S:-5}"
PROBE_TIMEOUT_S="${PROBE_TIMEOUT_S:-2}"
FAIL_THRESHOLD_AFTER_READY="${FAIL_THRESHOLD_AFTER_READY:-3}"
CONN_ERR_RETRY_DELAY_S="${CONN_ERR_RETRY_DELAY_S:-5}"
CONN_ERR_THRESHOLD="${CONN_ERR_THRESHOLD:-3}"
BOOT_TIMEOUT_S="${BOOT_TIMEOUT_S:-900}"
STAGGER="${STAGGER:-60}"

TS=$(date -u +%Y%m%dT%H%M%SZ)
RUN_TS="$TS"          # one id for every artefact of this boot (gate needs the prefill log name)
PORT="${PORT:?PORT must be set}"
MODEL="${MODEL:?MODEL must be set}"
MODEL_ID="${MODEL_ID:?MODEL_ID must be set}"
SUPLOG_PERSIST="/logs/supervisor-${TS}.log"

log() {
  local line="[supervisor $(date -u +%FT%TZ)] $*"
  echo "$line"
  echo "$line" >>"$SUPLOG_PERSIST" 2>/dev/null || true
}

# SPEC_D: optional MTP on the DECODE role only, e.g.
#   SPEC_D='{"method":"mtp","num_speculative_tokens":3}'
# The target checkpoint carries its own mtp.* weights (mtp.fc + one mtp.layers.0 block), and the fork's
# Qwen3_5MultiTokenPredictor uses them when method=mtp with no draft model — so there is nothing to download.
# Prefill never speculates: it only produces KV. Empty SPEC_D = baseline (no speculative decoding).
# NOTE the %q: role_cmd() emits text that is later run by `bash -c`, so a bare "$SPEC_D" has its JSON
# quotes consumed by that second parse and argparse sees method:mtp. Pre-quoting keeps the argument intact.
SPEC_FLAG=""
[ -n "${SPEC_D:-}" ] && SPEC_FLAG=$(printf -- '--speculative-config %q' "$SPEC_D")
# SPEC_P: same, for the PREFILL role. Symmetric spec config is required for the KV transfer to align:
# the Mooncake connector compares producer vs consumer group_index, and spec decode adds a KV group on the
# side that carries it. MTP on decode alone => every request 500s with "registered group index mismatch".
SPEC_FLAG_P=""
[ -n "${SPEC_P:-}" ] && SPEC_FLAG_P=$(printf -- '--speculative-config %q' "$SPEC_P")
COMMON="--served-model-name $MODEL_ID --tensor-parallel-size 2 --dtype float16 \
--compilation-config '{\"cudagraph_capture_sizes\":[1,2,4,8,16]}' --kv-cache-dtype float16 \
--mamba-ssm-cache-dtype float32 --skip-mm-profiling --max-model-len $MAXLEN \
--trust-remote-code --host 0.0.0.0 \
--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3"

# CAR (2026-11-07): optional custom all-reduce on the DECODE role only. CAR_D=1 enables it and drops
# --disable-custom-all-reduce for that role. Custom allreduce is NOT shipped in this stack:
# no platforms/rocm.py patch is mounted and CAR_PATCH stays 0.
# Empty CAR_ENV_D / the flag variable expand inside the heredocs below, so the stock line is unchanged when off.
CAR_FLAG_D="--disable-custom-all-reduce"
CAR_ENV_D=""
if [ "${CAR_D:-0}" = "1" ]; then
  CAR_FLAG_D=""
  CAR_LIB_OVERRIDE=""
  [ -n "${CAR_LIB:-}" ] && CAR_LIB_OVERRIDE="VLLM_MI50_CAR_LIB=${CAR_LIB}"
  CAR_ENV_D="VLLM_MI50_CAR=1 ${CAR_LIB_OVERRIDE} VLLM_MI50_CAR_SHM=${CAR_SHM:-car_split_d} CAR_CAP_MODE=${CAR_CAP_MODE:-7} CAR_EAGER=${CAR_EAGER:-0} VLLM_MI50_CAR_DEBUG=${CAR_DEBUG:-1}"
fi

declare -A ROLE_PID=()
declare -A ROLE_RESTARTS=([prefill]=0 [decode]=0)
declare -A ROLE_HEALTH_PORT=([prefill]=8100 [decode]=8101)

role_cmd() {
  case "$1" in
    prefill)
      cat <<EOF
HIP_VISIBLE_DEVICES=${GPU_P:-2,3} CUDA_VISIBLE_DEVICES=${GPU_P:-2,3} \
PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TORCH_NUM_THREADS=4 \
VLLM_PORT=25001 VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 \
VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=${MOONCAKE_ABORT_TIMEOUT:-2400} \
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${EXEC_TIMEOUT:-300} \
VLLM_CACHE_ROOT=/cache_p TRITON_CACHE_DIR=/cache_p/triton TORCHINDUCTOR_CACHE_DIR=/cache_p/inductor \
taskset -c ${CPUS_P:-0-8,36-44} vllm serve "$MODEL" --port 8100 --disable-custom-all-reduce \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_buffer_size":500000000,"kv_load_failure_policy":"recompute","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_buffer_device":"cpu","kv_connector_extra_config":{"proxy_addr":"127.0.0.1","proxy_port":${PORT},"mooncake_protocol":"tcp"}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}]}}' \
  ${KV_P} --max-num-seqs ${SEQS_P} --max-num-batched-tokens ${MAXBATCH_P} \
  --long-prefill-token-threshold ${LONG_PREFILL_P} \
  ${SPEC_FLAG_P} \
  $COMMON
EOF
      ;;
    decode)
      cat <<EOF
HIP_VISIBLE_DEVICES=${GPU_D:-0,1} CUDA_VISIBLE_DEVICES=${GPU_D:-0,1} \
PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TORCH_NUM_THREADS=4 \
VLLM_PORT=25002 VLLM_MOONCAKE_BOOTSTRAP_PORT=8999 VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=2400 \
VLLM_CACHE_ROOT=/cache_d TRITON_CACHE_DIR=/cache_d/triton TORCHINDUCTOR_CACHE_DIR=/cache_d/inductor \
${CAR_ENV_D} taskset -c ${CPUS_D:-9-17,45-53} vllm serve "$MODEL" --port 8101 ${CAR_FLAG_D} \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_buffer_size":500000000,"kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_buffer_device":"cpu","kv_connector_extra_config":{"proxy_addr":"127.0.0.1","proxy_port":${PORT},"mooncake_protocol":"tcp"}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}]}}' \
  ${KV_D} --max-num-seqs ${SEQS_D} --max-num-batched-tokens ${MAXBATCH_D} \
  ${SPEC_FLAG} \
  $COMMON
EOF
      ;;
  esac
}

start_role() {
  local role=$1
  local logfile="/logs/${role}-${RUN_TS}.log"
  [ "$role" = prefill ] && PF_LOG="$logfile"      # the gate reads the KV band out of this exact file
  log "starting $role (own process group, log $logfile)"
  setsid bash -c "$(role_cmd "$role")" > >(tee "/tmp/${role:0:1}.log" "$logfile") 2>&1 &
  ROLE_PID[$role]=$!
}

kill_role() {
  local pid=${ROLE_PID[$1]:-}
  [ -z "$pid" ] && return 0
  kill -"$2" -- "-$pid" 2>/dev/null || kill -"$2" "$pid" 2>/dev/null || true
}

kill_all() { for role in prefill decode; do kill_role "$role" "${1:-TERM}"; done; }

health() {
  local port=${ROLE_HEALTH_PORT[$1]} code
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time "$PROBE_TIMEOUT_S" \
        "http://127.0.0.1:${port}/health" 2>/dev/null) || { echo "conn_err"; return; }
  [ -z "$code" ] && { echo "conn_err"; return; }
  echo "$code"
}

wait_ready() {
  local role=$1 deadline=$(( $(date +%s) + BOOT_TIMEOUT_S )) code
  log "waiting for $role (timeout ${BOOT_TIMEOUT_S}s)"
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! kill -0 "${ROLE_PID[$role]}" 2>/dev/null; then
      log "ROLE DIED DURING BOOT: $role (pgid ${ROLE_PID[$role]})"
      return 1
    fi
    code=$(health "$role")
    [ "$code" = "200" ] && { log "$role ready"; return 0; }
    sleep 5
  done
  log "TIMEOUT waiting for $role"
  return 1
}

fail_split() {   # fail_split <role> <reason>
  log "ROLE ${2}: $1 — failing the SPLIT (both engines restart together; per-role restart is not possible here)"
  return 1
}

# ---- boot ------------------------------------------------------------------------------
start_role prefill
log "staggering ${STAGGER}s before decode (PLX/NCCL init)"
sleep "$STAGGER"
start_role decode
wait_ready prefill || { kill_all; exit 1; }
wait_ready decode  || { kill_all; exit 1; }

# ---- boot gate (T0.3) -------------------------------------------------------------------
# Nothing serves until this passes. Upstream does the readiness probe + shape warm-up
# (`vllm bench serve --ready-check-timeout-sec` -> wait_for_endpoint, which raises); the local part is
# the KV band, the two-role check and reading the log from a file. Runs INSIDE the container, so
# --exec local. 2048/8192 by default: 32k/128k rungs cost ~1-3 min of prefill each at boot, so they are
# opt-in via GATE_LADDER.
log "boot gate: KV band + upstream probe (ladder ${GATE_LADDER:-2048,8192})"
if ! bash /gate.sh --exec local --container local \
      --model "$MODEL_ID" --tokenizer "$MODEL" \
      --p 8100 --d 8101 --log-file "$PF_LOG" \
      --kv-min "${GATE_KV_MIN:-350000}" --kv-max "${GATE_KV_MAX:-900000}" \
      --ladder "${GATE_LADDER:-2048,8192}" --timeout 90; then
  log "BOOT GATE REFUSED — not starting the proxy, tearing the split down"
  kill_all TERM
  sleep 3
  kill_all KILL
  exit 1
fi
log "boot gate PASSED — opening traffic"

log "both roles ready — starting disagg proxy on :$PORT"
(
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  while true; do
    taskset -c ${CPUS_PROXY:-17,53} python3 /proxy.py --host 0.0.0.0 --port "$PORT" \
      --prefill http://localhost:8100 ${P_BOOTSTRAP:-8998} --decode http://localhost:8101
    rc=$?
    log "PROXY_EXITED rc=$rc — restarting in 2s"
    sleep 2
  done
) &
PROXY_SUPERVISOR_PID=$!

# ---- end-to-end gate -------------------------------------------------------------------
# The gate before the proxy can only exercise PREFILL (the proxy does not exist yet), so a decode-side
# failure passes it: measured with MTP on decode only, where the boot gate said PASS and every real request
# then returned HTTP 500 ("registered group index mismatch ... producer=0, consumer=3"). This second pass runs
# one request THROUGH the proxy, so P -> KV transfer -> D is proven before traffic is offered.
log "end-to-end gate through the proxy (ladder ${POST_GATE_LADDER:-2048})"
for _ in $(seq 1 30); do
  curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" && break
  sleep 2
done
if ! bash /gate.sh --exec local --container local \
      --model "$MODEL_ID" --tokenizer "$MODEL" --proxy "$PORT" \
      --log-file "$PF_LOG" --ladder "${POST_GATE_LADDER:-2048}" --timeout 180; then
  log "POST-PROXY GATE FAILED — the split cannot serve end to end; tearing down"
  kill_all TERM
  kill "$PROXY_SUPERVISOR_PID" 2>/dev/null
  sleep 3
  kill_all KILL
  exit 1
fi
log "end-to-end gate PASSED — traffic is real"

( bash /warmup.sh "$PORT" "$MODEL_ID" ) &

trap 'log "SIGTERM — teardown"; kill_all TERM; kill "$PROXY_SUPERVISOR_PID" 2>/dev/null; sleep 3; kill_all KILL; exit 0' TERM INT

# ---- supervision loop ------------------------------------------------------------------
declare -A FAILS=([prefill]=0 [decode]=0)
declare -A CONN_FAILS=([prefill]=0 [decode]=0)
exit_code=0

while true; do
  for role in prefill decode; do
    pid=${ROLE_PID[$role]}

    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null; rc=$?
      log "ROLE DEAD: $role (pgid $pid exited rc=$rc)"
      exit_code=1; fail_split "$role" DEAD; break 2
      FAILS[$role]=0; CONN_FAILS[$role]=0
      continue
    fi

    code=$(health "$role")
    if [ "$code" = "conn_err" ]; then
      CONN_FAILS[$role]=$(( CONN_FAILS[$role] + 1 ))
      log "$role unreachable (${CONN_FAILS[$role]}/${CONN_ERR_THRESHOLD})"
      if [ "${CONN_FAILS[$role]}" -ge "$CONN_ERR_THRESHOLD" ]; then
        CONN_FAILS[$role]=0
        exit_code=1; fail_split "$role" UNREACHABLE; break 2
      else
        sleep "$CONN_ERR_RETRY_DELAY_S"
      fi
      continue
    fi
    CONN_FAILS[$role]=0

    if [ "$code" = "200" ]; then
      [ "${FAILS[$role]}" -ne 0 ] && log "$role recovered"
      FAILS[$role]=0
    else
      FAILS[$role]=$(( FAILS[$role] + 1 ))
      log "$role unhealthy: /health=$code (${FAILS[$role]}/${FAIL_THRESHOLD_AFTER_READY})"
      if [ "${FAILS[$role]}" -ge "$FAIL_THRESHOLD_AFTER_READY" ]; then
        FAILS[$role]=0
        exit_code=1; fail_split "$role" UNHEALTHY; break 2
      fi
    fi
  done
  sleep "$PROBE_INTERVAL_S"
done

log "supervision failed (exit $exit_code) — tearing down for docker restart"
kill_all TERM; sleep 5; kill_all KILL
kill "$PROXY_SUPERVISOR_PID" 2>/dev/null
wait 2>/dev/null
exit "$exit_code"
