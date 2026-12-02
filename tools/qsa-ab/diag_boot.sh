#!/bin/bash
# diag_boot.sh <label> [config.json] — boot one arm with VRAM instrumentation.
#
# WHY: six failed boots all died in the W4A16 MoE repack needing 200-800 MiB with "0 bytes
# free", while PyTorch reported only ~20-25 GiB allocated on a 31.98 GiB card. The gap
# (~7-12 GiB/card) is held by something the PyTorch allocator cannot see. This wrapper
# samples per-GPU VRAM and per-PROCESS VRAM every 15 s through the whole load, so the
# question is answered by measurement instead of inference.
#
# Preconditions are the caller's job (llama-dev stopped, cards < 1 GiB, prod container gone).
# This script never starts or restarts prod.
#
#   ./diag_boot.sh stock                       # the checkpoint's OWN config (budget 2048)
#   ./diag_boot.sh fullctx config-fullctx.json # the trigger config (block_topk 16384)

set -u
LABEL=${1:?usage: diag_boot.sh <label> [config.json]}
CFGARG=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=/srv/patch-stage/qsa-test/diag-$LABEL-$STAMP
mkdir -p "$OUT"

if [ -n "$CFGARG" ]; then
  case "$CFGARG" in /*) CFG="$CFGARG" ;; *) CFG="$HERE/$CFGARG" ;; esac
else
  # the checkpoint's own config — no override, i.e. what a normal user serves
  CFG=/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4/config.json
fi

echo "label=$LABEL"
echo "cfg=$CFG"
echo "out=$OUT"

# --- sampler: per-GPU bytes and per-process bytes, 15 s cadence -----------------------
(
  while :; do
    TS=$(date -u +%H:%M:%SZ)
    GPU=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{printf "%s ", $NF}')
    echo "=== $TS gpu_used=[$GPU]" >> "$OUT/vram.txt"
    # the container's OWN view of the same device: if this disagrees with the host reading,
    # the host's KFD accounting is missing the container's mappings and every host-side
    # VRAM number in this investigation is suspect.
    INC=$(docker exec qsa-ab-qsa21 sh -c 'rocm-smi --showmeminfo vram 2>/dev/null' 2>/dev/null \
          | awk '/VRAM Total Used Memory/{printf "%s ", $NF}')
    [ -n "$INC" ] && echo "    container_view=[$INC]" >> "$OUT/vram.txt"
    rocm-smi --showpids 2>/dev/null | grep -vE "^=+$|^$" >> "$OUT/vram.txt"
    free -g | awk '/^Mem:/{print "    host: total="$2" used="$3" free="$4" avail="$7}' >> "$OUT/vram.txt"
    sleep 15
  done
) &
SAMPLER=$!
cleanup() { kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; }
trap cleanup EXIT

# --- the boot itself: the committed harness, unchanged ------------------------------
OUT="$OUT" CFG="$CFG" bash "$HERE/qsa_ab3.sh" qsa21 2>&1 | tee "$OUT/boot.log"
RC=$?

echo
echo "=== diagnostic collected: $OUT ==="
echo "boot exit: $RC"
echo "first/last VRAM samples:"
head -6 "$OUT/vram.txt" 2>/dev/null
echo "   ..."
tail -6 "$OUT/vram.txt" 2>/dev/null
exit 0
