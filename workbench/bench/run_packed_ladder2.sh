#!/bin/bash
# Exact champ ladder on the newest non-Mooncake image, our 5-file overlay, packed KV on.
set -u
cd /srv/patch-stage/bench || exit 1
WT=/srv/patch-stage/v031-merge-recon/wt
D=/usr/local/lib/python3.12/dist-packages/vllm
PC="$WT/vllm/gfx906_fa/gfx906_fa_backend.py:$D/gfx906_fa/gfx906_fa_backend.py \
$WT/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py:$D/v1/attention/ops/triton_reshape_and_cache_flash.py \
$WT/vllm/v1/core/kv_cache_utils.py:$D/v1/core/kv_cache_utils.py"
STAMP=$(date -u +%Y%m%d_%H%M%S)
export IMAGE=vllm-gfx906:0.31.0-dot4-ptqr
export POST_COPY="$PC"
export EXTRA_ENV="-e GFX906_FA_PACKED_KV=1 -e PYTHONFAULTHANDLER=1"
export EXT=0 KEEP=1
export OUT=/srv/patch-stage/bench/results/${STAMP}_packed_ptqr
echo "OUT=$OUT"
./champ_ladder.sh packed-ptqr 8729
echo "=== DONE $OUT ==="
