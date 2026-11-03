#!/bin/bash
# nccl_sweep2.sh — second wave: buffer size, threads, P2P level, fine-grain mapping, host-staging.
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

run "buffsize 1M"      -e NCCL_BUFFSIZE=1048576
run "buffsize 2M"      -e NCCL_BUFFSIZE=2097152
run "buffsize 4M"      -e NCCL_BUFFSIZE=4194304
run "buffsize 8M"      -e NCCL_BUFFSIZE=8388608
run "buffsize 16M"     -e NCCL_BUFFSIZE=16777216
run "nthreads 128"     -e NCCL_NTHREADS=128
run "nthreads 256"     -e NCCL_NTHREADS=256
run "nthreads 1024"    -e NCCL_NTHREADS=1024
run "p2p_level PHB"    -e NCCL_P2P_LEVEL=PHB
run "p2p_level SYS"    -e NCCL_P2P_LEVEL=SYS
run "fine-grain PCIe"  -e HSA_FORCE_FINE_GRAIN_PCIE=1
run "host-staged"      -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=0
run "Tree + 8M buffer" -e NCCL_ALGO=Tree -e NCCL_PROTO=Simple -e NCCL_BUFFSIZE=8388608
run "Tree + 16ch + 8M"-e NCCL_ALGO=Tree -e NCCL_PROTO=Simple -e NCCL_BUFFSIZE=8388608 -e NCCL_MAX_NCHANNELS=16
