#!/bin/bash
# nccl_sweep.sh — 4-rank all-reduce at real TP4 decode shapes across ALGO x PROTO x channels.
# Report shape [135,5120] (1.35 MB, the C16-relevant payload) and [540,5120] (verify batch).
IMG=vllm-gfx906:0.31.0-dot4-tiled-dlwin
BENCH=/srv/patch-stage/bench

run() {  # run <label> <extra env...>
  local label=$1; shift
  echo "=== $label ==="
  docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add 993 --group-add video --ipc host \
    -e AR_WORLD=4 -v "$BENCH:/bench:ro" "$@" "$IMG" \
    bash -lc 'cd /bench && python3 ar_bench2.py' 2>&1 \
    | grep -E '^\s*\[(135|540),' | sed 's/^/  /'
}

run "baseline (NCCL defaults)"
run "Ring + Simple"        -e NCCL_ALGO=Ring -e NCCL_PROTO=Simple
run "Ring + LL"            -e NCCL_ALGO=Ring -e NCCL_PROTO=LL
run "Ring + LL128"         -e NCCL_ALGO=Ring -e NCCL_PROTO=LL128
run "Tree + Simple"        -e NCCL_ALGO=Tree -e NCCL_PROTO=Simple
run "Tree + LL"            -e NCCL_ALGO=Tree -e NCCL_PROTO=LL
run "Tree + LL128"         -e NCCL_ALGO=Tree -e NCCL_PROTO=LL128
run "vnext (LL,Simple + 16ch + PIX)" -e NCCL_PROTO=LL,Simple -e NCCL_MAX_NCHANNELS=16 -e NCCL_P2P_LEVEL=PIX
run "Simple + 16ch + PIX"  -e NCCL_PROTO=Simple -e NCCL_MAX_NCHANNELS=16 -e NCCL_P2P_LEVEL=PIX
run "Simple + 8ch"         -e NCCL_PROTO=Simple -e NCCL_MAX_NCHANNELS=8
run "Simple + 32ch"        -e NCCL_PROTO=Simple -e NCCL_MAX_NCHANNELS=32
