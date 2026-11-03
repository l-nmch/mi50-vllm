#!/bin/bash
# bench_lock.sh — source this at the top of any bench runner. Guarantees one bench at a time,
# and makes cleanup kill the WHOLE process tree (champ_ladder children survive a bare pkill).
#
#   source /tmp/bench_lock.sh
#   bench_acquire "<name>"      # exits 9 if another bench holds the lock
#   ... run the arm ...
#   bench_release               # idempotent; also called by the EXIT trap
#
# Why this exists: `pkill -f arms_135.sh` killed the wrapper but NOT its champ_ladder child, which then
# booted a second arm against the same container name and GPUs. That produced an invalid result dir and
# a misleading engine-core crash. The lock removes the whole class.

BENCH_LOCK_FILE=${BENCH_LOCK_FILE:-/tmp/gfx906-bench.lock}
BENCH_PID_FILE=${BENCH_PID_FILE:-/tmp/gfx906-bench.pid}
BENCH_MIN_FREE_GIB=${BENCH_MIN_FREE_GIB:-1}     # preflight: every card must be below this

_bench_lock_held=0

_bench_kill_tree() {
  # NOTE: use BASHPID, not $$ — inside a subshell $$ is the PARENT's pid, so `pkill -P $$` would kill
  # sibling processes (observed in the lock test: it SIGTERMed an unrelated subshell).
  local self=${BASHPID:-$$}
  pkill -TERM -P "$self" 2>/dev/null || true
  pkill -TERM -f champ_ladder.sh 2>/dev/null || true
  pkill -TERM -f ctx_sweep.py 2>/dev/null || true
  sleep 1
  pkill -KILL -P "$self" 2>/dev/null || true
  pkill -KILL -f champ_ladder.sh 2>/dev/null || true
}

_bench_cleanup() {
  local rc=$?
  if [ "$_bench_lock_held" = "1" ]; then
    _bench_kill_tree
    docker rm -f locked-ctr fnbench p-ctr edbg-ctr >/dev/null 2>&1 || true
    rm -f "$BENCH_PID_FILE"
    _bench_lock_held=0
  fi
  return $rc
}

bench_gpu_idle_check() {
  # returns 0 if every card is under BENCH_MIN_FREE_GIB, 1 otherwise (prints the reading)
  rocm-smi --showmeminfo vram --json 2>/dev/null > /tmp/bench_vram.json || return 1
  python3 - "$BENCH_MIN_FREE_GIB" <<'PY'
import json, sys
limit = float(sys.argv[1]) * 2**30
try:
    d = json.load(open("/tmp/bench_vram.json"))
    vals = [int(v) for card in d.values() for k, v in card.items() if "Used" in k]
except Exception as e:
    print(f"vram unreadable: {e}"); sys.exit(1)
mx = max(vals) if vals else 0
print(f"max VRAM in use: {mx/2**30:.2f} GiB (limit {float(sys.argv[1]):.2f})")
sys.exit(0 if mx < limit else 1)
PY
}

bench_acquire() {
  local name=${1:-bench}
  exec 9>"$BENCH_LOCK_FILE"
  if ! flock -n 9; then
    local holder=""
    [ -f "$BENCH_PID_FILE" ] && holder=$(cat "$BENCH_PID_FILE")
    echo "REFUSING to start '$name': another bench holds $BENCH_LOCK_FILE (pid ${holder:-unknown})"
    echo "  if that is stale: kill it, or rm -f $BENCH_LOCK_FILE $BENCH_PID_FILE"
    exit 9
  fi
  _bench_lock_held=1
  echo $$ > "$BENCH_PID_FILE"
  trap _bench_cleanup EXIT INT TERM
  echo "[lock] acquired by '$name' pid=$$"
  if ! bench_gpu_idle_check; then
    echo "REFUSING to start '$name': GPUs are not idle (see reading above)."
    echo "  a previous container may still be tearing down; wait, or docker rm -f it"
    exit 9
  fi
}

bench_release() {
  _bench_cleanup
}
