#!/bin/bash
# pair_test.sh — 2-rank all-reduce across GPU pairs, to find the real pacing link.
IMG=vllm-gfx906:0.31.0-dot4-tiled-dlwin
BENCH=/srv/patch-stage/bench

for PAIR in 0,1 0,2 0,3 1,2 1,3 2,3; do
  echo "=== PAIR $PAIR ==="
  docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add 993 --group-add video --ipc host \
    -e HIP_VISIBLE_DEVICES="$PAIR" -e AR_WORLD=2 \
    -v "$BENCH:/bench:ro" "$IMG" \
    bash -lc 'cd /bench && python3 ar_bench2.py' 2>&1 | grep -viE 'warn|^$' | tail -6
done
