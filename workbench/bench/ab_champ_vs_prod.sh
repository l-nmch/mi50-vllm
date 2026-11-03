#!/bin/bash
# A/B: champ image vs prod image on the canonical champ ladder.
set -u
cd /srv/patch-stage/bench || exit 1
STAMP=$(date -u +%Y%m%d_%H%M%S)
export EXT=0 KEEP=0
echo "=== A: champ image (0.31.0-dot4-tiled-dlwin) ==="
IMAGE=vllm-gfx906:0.31.0-dot4-tiled-dlwin OUT=/srv/patch-stage/bench/results/${STAMP}_A_champ \
  ./champ_ladder.sh champ-ref 8729
echo "=== B: prod image (0.31.0-dot4-ptqr-mc) ==="
IMAGE=vllm-gfx906:0.31.0-dot4-ptqr-mc OUT=/srv/patch-stage/bench/results/${STAMP}_B_prodmc \
  ./champ_ladder.sh prod-mc 8729
echo "=== ALL DONE ==="
