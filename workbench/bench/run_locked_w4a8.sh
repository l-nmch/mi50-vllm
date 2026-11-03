#!/usr/bin/env bash
# run_locked.sh — the ONLY sanctioned way to bench 27B on localhost.
# Refuses to run outside a protocol, gates on 17*23=391, stamps the result file.
#
#   ./run_locked.sh v1-prod decode
#   ./run_locked.sh v1-prod pp
#
# Protocol table lives here on purpose: one place to change, one place to audit.
set -euo pipefail

PROTO="${1:?usage: run_locked.sh <v1-prod|v1-bench> <decode|pp>}"
MODE="${2:?usage: run_locked.sh <v1-prod|v1-bench> <decode|pp>}"
IMAGE="${IMAGE:?set IMAGE to an immutable tag, e.g. 0.31-mi50-int8-ship2}"
PORT="${PORT:-8790}"
TREE="${TREE:-/srv/patch-stage/ship}"
OUTDIR="${OUTDIR:-/srv/patch-stage/bench/results}"
MODEL="${MODEL:-/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR}"
DRAFT="${DRAFT:-/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)

case "$PROTO" in
  # env override allowed for experiments (e.g. BATCH=16000 ./run_locked.sh v1-prod pp);
  # the stamp records the argv, so an override is visible in the result.
  v1-prod)  BATCH="${BATCH:-1632}"; UTIL="${UTIL:-0.90}" ;;
  v1-bench) BATCH="${BATCH:-4095}"; UTIL="${UTIL:-0.92}" ;;
  *) echo "FATAL: unknown protocol '$PROTO' (see docs/BENCH-PROTOCOL.md)"; exit 2 ;;
esac
case "$MODE" in decode|pp) ;; *) echo "FATAL: mode must be decode|pp"; exit 2 ;; esac

# ---- P2/P4.preflight: GPUs must be idle -------------------------------------
# teardown is asynchronous: a container removed a second ago still reports its VRAM.
# wait for release instead of failing on a transient reading.
for try in $(seq 1 30); do
  # JSON, not column positions: rocm-smi's text format has no stability contract,
  # and a format change used to turn a busy GPU into a "pass".
  used=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c '
import json,sys
try:
    d = json.load(sys.stdin)
    import os
    gpus = [int(x) for x in os.environ.get("GPUS", "0,1,2,3").split(",") if x.strip()]
    vals = []
    for card, kv in d.items():
        digits = "".join(c for c in card if c.isdigit())
        if digits and int(digits) in gpus:
            vals += [int(v) for k, v in kv.items() if "Used" in k]
    print(max(vals) if vals else "UNKNOWN")
except Exception:
    print("UNKNOWN")
' 2>/dev/null)
  if [ -z "$used" ] || [ "$used" = "UNKNOWN" ]; then
    echo "PREFLIGHT FAIL: cannot read VRAM (rocm-smi JSON unavailable) — refusing to measure blind"
    exit 9
  fi
  [ "$used" -lt 1000000000 ] && break
  [ "$try" = 30 ] && { echo "PREFLIGHT FAIL: GPU still busy after 150s (${used} B)"; exit 9; }
  echo "   preflight: ${used} B in use, waiting for release ($try/30)"
  sleep 5
done

# ---- identity ---------------------------------------------------------------
IMG_ID=$(docker inspect --format '{{.Id}}' "$IMAGE" | cut -c1-19)
GIT_SHA=$(git -C "$TREE" rev-parse --short HEAD 2>/dev/null || echo unknown)

if [ "${SPEC_JSON+set}" != "set" ]; then
  SPEC_JSON="{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}"
fi
# Serve flags are NOT built here any more — champ_ladder.sh owns the boot, so the
# gate, the stamp and the measurement all describe the same container. Duplicating
# the argv in two places is exactly how the gate ended up testing different code.
# Overridable knobs: MODEL/DRAFT (`MODEL_PATH`/`DRAFT`), SPEC_JSON, EXTRA_ARGS, EXTRA_ENV, NS.

# ---- boot: owned by champ_ladder so the gate and the measurement share ONE container
docker rm -f locked-ctr >/dev/null 2>&1 || true
OUT="$OUTDIR/${STAMP}_${PROTO}_${MODE}"
mkdir -p "$OUT"
CHAMP=/srv/patch-stage/bench/champ_ladder_w4a8.sh

COMMON=(IMAGE="$IMAGE" BATCH="$BATCH" UTIL="$UTIL" PORT="$PORT" OUT="$OUT"
        MODEL_PATH="$MODEL" DRAFT="$DRAFT" NS="${NS:-7}"
        EXTRA_ARGS="${EXTRA_ARGS:-}" EXTRA_ENV="${EXTRA_ENV:-}" SPEC_JSON="${SPEC_JSON:-}" TP="${TP:-4}" GPUS="${GPUS:-0,1,2,3}")

# only forward DFLASH_MOUNTS when the caller set it (empty = deliberately no worktree
# mounts, as stock v30 images must not receive gfx906 worktree files)
[ -n "${DFLASH_MOUNTS+x}" ] && COMMON+=(DFLASH_MOUNTS="$DFLASH_MOUNTS")
[ -n "${SPEC_METRICS_ARGS+x}" ] && COMMON+=(SPEC_METRICS_ARGS="$SPEC_METRICS_ARGS")
[ -n "${EXTRA_DOCKER_ARGS+x}" ] && COMMON+=(EXTRA_DOCKER_ARGS="$EXTRA_DOCKER_ARGS")

[ "$MODE" = pp ] && PREFIX=0   # no cache on a prefill benchmark
PREFIX=${PREFIX:-1}
COMMON+=(PREFIX="$PREFIX")
echo "== boot + gate (single container, gate runs on the measured config) =="
env "${COMMON[@]}" GATE=${GATE_OVERRIDE:-1} BOOT_ONLY=1 "$CHAMP" locked "$PORT" || {
  echo "FATAL: boot or gate failed — no numbers"; exit 3; }

[ -f "$OUT/stamp.env" ] || { echo "FATAL: boot produced no stamp.env"; exit 4; }
. "$OUT/stamp.env"
echo "   container=${CONTAINER_ID:0:12} argv_sha=$ARGV_SHA block=$BLOCK kv=$KV gate=$GATE"

# ---- measure ----------------------------------------------------------------
if [ "$MODE" = decode ]; then
  env "${COMMON[@]}" SKIP_BOOT=1 KEEP=0 "$CHAMP" locked "$PORT"
else
  CTX_MODEL=locked python3 /srv/fresh-bench/ctx_sweep.py --port "$PORT" \
    --ctxs 2048,8192,32768,131072,262144 --out "$OUT/pp.json"
  docker rm -f locked-ctr >/dev/null 2>&1 || true
fi

# ---- stamp ------------------------------------------------------------------
STAMP_JSON=$(printf '{"protocol":"%s","mode":"%s","image":"%s","image_id":"%s","argv_sha256":"%s","git_sha":"%s","block_size":%s,"kv_tokens":%s,"gate":"%s","container":"%s","utc":"%s"}' \
  "$PROTO" "$MODE" "$IMAGE" "$IMG_ID" "$ARGV_SHA" "$GIT_SHA" "${BLOCK:-0}" "${KV:-0}" "$GATE" "${CONTAINER_ID:0:12}" "$STAMP")
echo "$STAMP_JSON" > "$OUT/stamp.json"
echo "STAMP: $STAMP_JSON"
echo "done — results in $OUT"
