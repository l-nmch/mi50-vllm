#!/bin/bash
# nccl_tp4_sweep.sh — the NCCL matrix, but measured in the real TP4 engine (C1/C8/C12/C16).
# One boot per config; each ladder run reports C1 x3, C8 x3, C16 x1 plus acceptance.
set -u
LADDER=/srv/patch-stage/bench/champ_ladder.sh
SWEEP=/srv/patch-stage/bench/fleet_sweep.py

boot_and_run() {  # boot_and_run <tag> <port> <extra_env-string>
  local TAG=$1 PORT=$2 ENVS=$3
  echo ""
  echo "############ CONFIG: $TAG  ($ENVS) ############"
  docker rm -f "${TAG}-ctr" >/dev/null 2>&1
  sleep 3
  EXTRA_ENV="$ENVS" SEQS=16 BATCH=1632 MAXLEN=32768 EXT=0 KEEP=1 \
    bash "$LADDER" "$TAG" "$PORT" 2>&1 | grep -E 'READY|DIED|KV cache size|C1 run|C8 rep|C16:|acc=' | tail -12
  echo "--- C6/C12 @1024 ---"
  python3 "$SWEEP" "$PORT" "$TAG" 1024 6  2>&1 | tail -1
  python3 "$SWEEP" "$PORT" "$TAG" 1024 12 2>&1 | tail -1
  docker stop "${TAG}-ctr" >/dev/null 2>&1
  docker rm -f "${TAG}-ctr" >/dev/null 2>&1
  sleep 8
}

boot_and_run nb 8851 ""
boot_and_run nt 8852 "-e NCCL_ALGO=Tree"
boot_and_run nv 8853 "-e NCCL_PROTO=LL,Simple -e NCCL_MAX_NCHANNELS=16 -e NCCL_P2P_LEVEL=PIX"
boot_and_run nl 8854 "-e NCCL_PROTO=LL"
echo ""
echo "======== TP4 NCCL SWEEP DONE ========"
