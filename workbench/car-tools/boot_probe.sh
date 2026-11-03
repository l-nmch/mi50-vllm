#!/bin/bash
# boot_probe.sh — boot-only check for one config; prints BOOT OK/FAIL and the first real error.
#   bash boot_probe.sh <tag> <image> "<extra_env>"
set -u
TAG=${1:?tag}; IMG=${2:?image}; XENV=${3:-}
CHAMP=/srv/patch-stage/bench/champ_ladder.sh
OUT=/srv/patch-stage/bench135/PROBE_${TAG}_$(date -u +%Y%m%dT%H%M%SZ)
PORT=${PORT:-8830}
mkdir -p "$OUT"
docker rm -f p-ctr >/dev/null 2>&1
echo "[probe] $TAG on $IMG  EXTRA_ENV=$XENV"
env IMAGE="$IMG" BATCH=4095 UTIL=0.92 SEQS=16 MAXLEN=262144 PORT="$PORT" OUT="$OUT" \
    MODEL_PATH=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR \
    DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR NS=7 \
    EXTRA_ENV="$XENV" POST_COPY="" PREFIX=1 GATE=1 BOOT_ONLY=1 KEEP=1 \
    "$CHAMP" p "$PORT" > "$OUT/probe.log" 2>&1
rc=$?
echo "[probe] champ rc=$rc"
tail -3 "$OUT/probe.log"
echo "--- first error (if any):"
docker logs p-ctr 2>&1 | grep -aE "(AssertionError|RuntimeError|TypeError|ValueError|KeyError|AttributeError|hipError|HSA status)" | grep -av "]     " | head -6
echo "--- gate:"
grep -a "GATE" "$OUT/probe.log" | tail -2
docker rm -f p-ctr >/dev/null 2>&1
