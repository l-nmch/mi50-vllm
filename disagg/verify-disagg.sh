#!/usr/bin/env bash
# verify-disagg.sh -- standalone boot verification for the disaggregated split.
#
#   preflight (setup --check, p2p --deep) -> boot the split -> wait for the boot gate
#   -> :8500 health 200 -> one real completion returns text -> restore whatever was
#   serving before.
#
# Restoring the previous stack is a trap: it runs on success, failure, ^C and timeout.
# The caller's state is discovered from compose labels, not assumed, so this works
# whether the box was running the p2p-tools prod stack, some other project, or nothing.
#
# Usage:  ./verify-disagg.sh [--env-file env/w4a8.env] [--timeout 900] [--keep]
#   --keep   leave the split running (skips the restore trap) for interactive digging
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

ENV_FILE="env/w4a8.env"
TIMEOUT=900
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --env-file) ENV_FILE="$2"; shift 2 ;;
    --timeout)  TIMEOUT="$2";  shift 2 ;;
    --keep)     KEEP=1;        shift ;;
    -h|--help)  sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log()  { printf '[verify] %s\n' "$*"; }
fail() { printf '[verify] FAIL: %s\n' "$*" >&2; exit 1; }

[ -f "$ENV_FILE" ] || fail "env file not found: $ENV_FILE (copy env/w4a8.env.example)"

# ---------------------------------------------------------------- prior state --
# Discover what is serving now so the trap can put it back exactly.
PREV_PROJ=""; PREV_CFG=""; PREV_SVCS=""
for c in q27split mc-master mc-client; do
  if docker inspect "$c" >/dev/null 2>&1; then
    PREV_PROJ=$(docker inspect "$c" --format '{{index .Config.Labels "com.docker.compose.project"}}')
    PREV_CFG=$(docker inspect "$c"  --format '{{index .Config.Labels "com.docker.compose.project.config_files"}}')
    break
  fi
done
if [ -n "$PREV_PROJ" ]; then
  PREV_SVCS=$(docker ps -a --filter "label=com.docker.compose.project=$PREV_PROJ" \
              --format '{{.Label "com.docker.compose.service"}}' | sort -u | tr '\n' ' ')
  log "previous stack: project=$PREV_PROJ cfg=${PREV_CFG:-?} services=${PREV_SVCS:-?}"
else
  log "previous stack: none detected (no q27split/mc-master/mc-client container)"
fi

PROJ_THIS="disagg-verify"

# Tear a stack down.  compose.yml is env-templated, so `down` needs an env file or it
# fails to interpolate and silently removes nothing -- which then collides on the
# explicit container_name.  Known names are removed as a hard fallback.
prev_down() {
  local proj="$1" cfg="$2" f
  [ -n "$proj" ] || return 0
  for f in $(printf '%s' "$cfg" | tr ',' ' '); do
    if [ "$(cd "$(dirname "$f")" 2>/dev/null && pwd)/$(basename "$f")" = "$HERE/compose.yml" ]; then
      if [ "${STORE:-keep}" = "down" ]; then
        docker compose -p "$proj" -f "$f" --env-file "$ENV_FILE" down 2>/dev/null || true
      else
        # Engines only. mc-master/mc-client carry restart:unless-stopped, and
        # recreating the store every cycle costs a full re-registration on the
        # next boot and puts a fresh variable into every benchmark.
        docker compose -p "$proj" -f "$f" --env-file "$ENV_FILE" stop q27split 2>/dev/null || true
        docker rm -f q27split >/dev/null 2>&1 || true
      fi
    else
      docker compose -p "$proj" -f "$f" down 2>/dev/null || true
    fi
  done
  local names="q27split"
  [ "${STORE:-keep}" = "down" ] && names="q27split mc-client mc-master"
  for c in $names; do
    if docker inspect "$c" >/dev/null 2>&1; then
      log "removing leftover container: $c"
      docker rm -f "$c" >/dev/null 2>&1 || true
    fi
  done
}

restore() {
  local rc=$?
  [ "$KEEP" = "1" ] && { log "(--keep) leaving the split up"; return $rc; }
  log "restoring previous stack"
  if [ "${STORE:-keep}" = "down" ]; then
    docker compose -p "$PROJ_THIS" -f compose.yml --env-file "$ENV_FILE" down >/dev/null 2>&1 || true
  else
    docker compose -p "$PROJ_THIS" -f compose.yml --env-file "$ENV_FILE" stop q27split >/dev/null 2>&1 || true
    docker rm -f q27split >/dev/null 2>&1 || true
  fi
  prev_down "$PREV_PROJ" "$PREV_CFG"
  if [ -n "$PREV_PROJ" ] && [ -n "$PREV_CFG" ]; then
    local f
    for f in $(printf '%s' "$PREV_CFG" | tr ',' ' '); do
      [ -f "$f" ] || { log "WARNING: previous compose file missing: $f"; continue; }
      if [ "$(cd "$(dirname "$f")" 2>/dev/null && pwd)/$(basename "$f")" = "$HERE/compose.yml" ]; then
        docker compose -p "$PREV_PROJ" -f "$f" --env-file "$ENV_FILE" up -d >/dev/null 2>&1 \
          || log "WARNING: restore up failed for $f"
      else
        docker compose -p "$PREV_PROJ" -f "$f" up -d >/dev/null 2>&1 \
          || log "WARNING: restore up failed for $f"
      fi
    done
    for i in $(seq 1 90); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8500/health || true)
      [ "$code" = "200" ] && { log "previous stack health 200 after $((i*10))s"; break; }
      sleep 10
    done
    log "POST-RESTORE health: $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8500/health || echo 000)"
    # :8500 answering does NOT mean prod is restored: on 2026-11-25 prod ran for
    # hours while llama-dev reported the model "unloaded". Assert the controller.
    ld=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8443/v1/models || echo 000)
    log "POST-RESTORE llama-dev :8443/v1/models: $ld"
    [ "$ld" = "200" ] || log "WARNING: :8443 silent - prod is up but NOT under llama-dev"
  else
    log "nothing to restore"
  fi
  return $rc
}
trap restore EXIT INT TERM

# ------------------------------------------------------------------ preflight --
log "== preflight =="
if [ -x ./setup.sh ]; then
  ./setup.sh --check >/tmp/verify-setup-check.log 2>&1
  rc=$?
  [ $rc -eq 0 ] || { tail -20 /tmp/verify-setup-check.log; fail "setup.sh --check exit $rc"; }
  log "setup.sh --check: exit 0"
else
  log "WARNING: setup.sh not executable, skipping --check"
fi

p2p_out=$(./mi50-p2p-check.sh --deep 2>&1)
printf '%s' "$p2p_out" | grep -q 'DEEP-OK' || { printf '%s\n' "$p2p_out" | tail -20; fail "P2P preflight did not print DEEP-OK"; }
log "p2p --deep: DEEP-OK"

# --------------------------------------------------------------------- boot ----
log "== booting the split =="
docker ps -a --format '{{.Names}}' | grep -qE '^(q27split|mc-master|mc-client)$' && {
  log "freeing container names from the previous stack"
  prev_down "$PREV_PROJ" "$PREV_CFG"
}

docker compose -p "$PROJ_THIS" -f compose.yml --env-file "$ENV_FILE" up -d q27split \
  >/tmp/verify-compose-up.log 2>&1 || { tail -25 /tmp/verify-compose-up.log; fail "compose up failed"; }
log "compose up -d q27split: ok"

log "== waiting for the boot gate (timeout ${TIMEOUT}s) =="
gate_line=""
deadline=$(( $(date +%s) + TIMEOUT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  gate_line=$(docker logs q27split 2>&1 | grep -aE 'gate (PASSED|PASS\b)' | tail -1 || true)
  [ -n "$gate_line" ] && break
  if docker logs q27split 2>&1 | grep -aqE 'ROLE DEAD|boot gate REFUSED|Engine core initialization failed'; then
    docker logs q27split 2>&1 | grep -aE 'ROLE DEAD|REFUSED|initialization failed|OutOfMemoryError' | tail -5
    fail "boot failed before the gate"
  fi
  sleep 5
done
[ -n "$gate_line" ] || { docker logs q27split 2>&1 | tail -25; fail "gate not reached in ${TIMEOUT}s"; }
log "GATE: $gate_line"
kv_line=$(docker logs q27split 2>&1 | grep -aE 'KV tokens' | tail -1 || true)
log "KV  : ${kv_line:-<no KV line>}"
docker logs q27split 2>&1 | grep -a 'gfx906 KV sizing' | tail -2 | sed 's/^/[sizing] /'
docker logs q27split 2>&1 | grep -a 'gfx906 gather preallocated' | tail -2 | sed 's/^/[gather] /'

# -------------------------------------------------------------------- health ---
log "== health =="
ok=0
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8500/health || true)
  if [ "$code" = "200" ]; then ok=1; log ":8500/health 200 after $((i*3))s"; break; fi
  sleep 3
done
[ $ok -eq 1 ] || fail "health never returned 200"

# ---------------------------------------------------------------- completion ---
log "== real completion =="
body=$(curl -s --max-time 120 -X POST http://127.0.0.1:8500/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-27B","prompt":"The capital of France is","max_tokens":16}' || true)
text=$(printf '%s' "$body" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin)
    print((d.get("choices") or [{}])[0].get("text","").strip())
except Exception as e:
    print("")' 2>/dev/null || true)
if [ -n "$text" ]; then
  log "COMPLETION: $(printf '%s' "$text" | head -c 120)"
else
  printf '%s\n' "$body" | head -c 400
  fail "completion returned no text"
fi

log "== PASS: gate + health + completion =="
exit 0
