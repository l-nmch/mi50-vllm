#!/bin/bash
# rollback.sh — restore the previous production image and gate it.
#
#   rollback.sh [--port 8500] [gate args...]
#
# Uses deploy-state/ (written by deploy.sh): the newest launcher backup + previous_image.
# Deliberately does NOT consult git or the wiki — a rollback must work on a broken box.
set -u
PORT=8500; GATE_ARGS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=$2; shift 2 ;;
    --kv-min|--kv-max|--min-mal) GATE_ARGS="$GATE_ARGS $1 $2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

LAUNCHER=/srv/src/p2p-tools/llama_swap_flashnext.sh
STATE=/srv/patch-stage/deploy-state
GATE=/srv/patch-stage/car-tools/boot_gate.sh
CTR=Qwen-27B

say(){ echo "[rollback] $*"; }
BAK=$(ls -t "$STATE"/launcher.*.bak 2>/dev/null | head -1)
[ -n "$BAK" ] || { echo "[rollback] ABORT: no launcher backup in $STATE"; exit 1; }
PREV=$(cat "$STATE/previous_image" 2>/dev/null)

say "restoring $BAK (previous image: ${PREV:-unknown})"
cp "$BAK" "$LAUNCHER"
systemctl --user restart llama-swap.service || { echo "[rollback] restart failed"; exit 1; }

if bash "$GATE" "$PORT" "$CTR" $GATE_ARGS; then
  say "ROLLED BACK OK — serving ${PREV:-previous image}"
  exit 0
fi
say "ROLLBACK GATE FAILED — production is NOT healthy; escalate"
exit 1
