#!/bin/bash
# deploy.sh — flip production to a new image, with a gate that can refuse and auto-rollback.
#
#   deploy.sh <image-tag> [--kv-min N] [--kv-max N] [--min-mal X] [--port 8500]
#
# What it does:
#   1. preflight  — image exists, GPUs idle, llama-swap known state
#   2. record     — saves the current launcher as the rollback point
#   3. repoint    — rewrites the IMAGE line in the production launcher (backup kept)
#   4. restart    — systemctl --user restart llama-swap.service
#   5. gate       — boot_gate.sh: /health, served model, KV band, real completion, optional MAL
#   6. verdict    — PASS: leave it serving. FAIL: restore the backup, restart, re-gate, exit 1.
#
# Rationale: today `w8a8_col` passed /health and then died on the first forward, and Flash-Next
# silently downgraded FULL capture. A deploy is not "the container is up"; it is "the gate passed".
set -u
IMG=${1:?usage: deploy.sh <image-tag> --i-mean-it [--kv-min N] [--kv-max N] [--min-mal X] [--port N]}
# Guard: this script takes production from off to on. Require an explicit flag so no wrapper,
# loop or stray invocation can start serving by accident (this has happened).
shift || true
FORCE=0
for a in "$@"; do [ "$a" = "--i-mean-it" ] && FORCE=1; done
[ "$FORCE" = "1" ] || { echo "[deploy] REFUSING: pass --i-mean-it to actually start production"; exit 2; }
PORT=8500; GATE_ARGS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --kv-min|--kv-max|--min-mal) GATE_ARGS="$GATE_ARGS $1 $2"; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --i-mean-it) shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

LAUNCHER=/srv/src/p2p-tools/llama_swap_flashnext.sh
STATE=/srv/patch-stage/deploy-state
GATE=/srv/patch-stage/car-tools/boot_gate.sh
CTR=Qwen-27B
mkdir -p "$STATE"

say(){ echo "[deploy] $*"; }
die(){ echo "[deploy] ABORT: $*"; exit 1; }

# 1. preflight
docker image inspect "$IMG" >/dev/null 2>&1 || die "image $IMG not present"
say "image present: $IMG ($(docker image inspect --format '{{.Id}}' "$IMG" | cut -c1-19))"
idle=$(bash /srv/patch-stage/car-tools/state.sh | grep 'MAX:' | grep -oE '[0-9.]+' | head -1)
python3 -c "import sys; sys.exit(0 if float('${idle:-99}') < 1.0 else 1)" \
  || die "GPUs not idle (${idle:-?} GiB in use) — stop benches first"

# 2. record rollback point
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
cp "$LAUNCHER" "$STATE/launcher.$STAMP.bak"
PREV=$(grep -oE 'v31-dflash:[A-Za-z0-9._-]+' "$LAUNCHER" | head -1)
echo "$PREV" > "$STATE/previous_image"
say "rollback point: $PREV (backup $STATE/launcher.$STAMP.bak)"

# 3. repoint + restart
sed -i.tmp "s|$PREV|$IMG|" "$LAUNCHER" && rm -f "$LAUNCHER.tmp"
grep -q "$IMG" "$LAUNCHER" || die "failed to repoint launcher to $IMG"
say "launcher now points at $IMG"
systemctl --user restart llama-swap.service || die "llama-swap restart failed"

# 4. gate
say "gating (this is the part that decides whether we ship)…"
if bash "$GATE" "$PORT" "$CTR" $GATE_ARGS; then
  echo "$IMG" > "$STATE/deployed_image"
  say "DEPLOYED $IMG — gate PASS"
  exit 0
fi

# 5. auto-rollback
say "GATE FAILED — rolling back to $PREV"
cp "$STATE/launcher.$STAMP.bak" "$LAUNCHER"
systemctl --user restart llama-swap.service
if bash "$GATE" "$PORT" "$CTR" $GATE_ARGS; then
  say "ROLLED BACK to $PREV (gate PASS on the old image)"
else
  say "ROLLBACK ALSO FAILED — production is NOT healthy; investigate immediately"
fi
exit 1
