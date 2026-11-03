#!/bin/bash
# nccl_tp4_wave2.sh — measurement-driven wave: attack SKEW first (CPU pinning), then complete the matrix.
# Evidence: in-situ AR is 2.1x isolated at C1 and 1.6x at C16 — that gap is rank-arrival jitter,
# ~91 ms/step at C16 and ~17 ms/step at C1. Transport knobs are proven dead (25-config sweep).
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
    bash "$LADDER" "$TAG" "$PORT" 2>&1 | grep -E 'READY|DIED|KV cache size|C1 run|C8 rep|C16:|acc=' | tail -13
  echo "--- C16 rep2 (variance check) ---"
  python3 "$SWEEP" "$PORT" "$TAG" 4095 16 2>&1 | tail -1
  echo "--- C6/C12 @1024 ---"
  python3 "$SWEEP" "$PORT" "$TAG" 1024 6  2>&1 | tail -1
  python3 "$SWEEP" "$PORT" "$TAG" 1024 12 2>&1 | tail -1
  docker stop "${TAG}-ctr" >/dev/null 2>&1
  docker rm -f "${TAG}-ctr" >/dev/null 2>&1
  sleep 8
}

boot_and_run nb2 8860 ""
# 1. SKEW ATTACK: per-rank CPU pinning, the vnext profile's OMP block + spawn
boot_and_run np 8861 "-e OMP_NUM_THREADS=8 -e OMP_PROC_BIND=close -e OMP_PLACES=cores -e VLLM_WORKER_MULTIPROC_METHOD=spawn"
# 2. pure Simple (completes the protocol matrix in-engine)
boot_and_run ns 8862 "-e NCCL_PROTO=Simple"
# 3. channels + PIX (vnext minus LL)
boot_and_run nc 8863 "-e NCCL_MAX_NCHANNELS=16 -e NCCL_P2P_LEVEL=PIX"
echo ""
echo "======== TP4 WAVE2 DONE ========"
