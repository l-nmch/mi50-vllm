#!/bin/bash
# nccl_tp4_wave3.sh — retry the skew attack without the fatal spawn flag, plus the HSA A/B Brad asked for.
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
  echo "--- C16 rep2 ---"
  python3 "$SWEEP" "$PORT" "$TAG" 4095 16 2>&1 | tail -1
  echo "--- C6/C12 @1024 ---"
  python3 "$SWEEP" "$PORT" "$TAG" 1024 6  2>&1 | tail -1
  python3 "$SWEEP" "$PORT" "$TAG" 1024 12 2>&1 | tail -1
  docker stop "${TAG}-ctr" >/dev/null 2>&1
  docker rm -f "${TAG}-ctr" >/dev/null 2>&1
  sleep 8
}

# 1. SKEW ATTACK retry: OMP pinning WITHOUT VLLM_WORKER_MULTIPROC_METHOD=spawn
boot_and_run np2 8865 "-e OMP_NUM_THREADS=8 -e OMP_PROC_BIND=close -e OMP_PLACES=cores"
# 2. HSA A/B on the reference config (flag is NOT set in image/prod; expected: no change)
boot_and_run hsa 8866 "-e HSA_FORCE_FINE_GRAIN_PCIE=1"
echo ""
echo "======== TP4 WAVE3 DONE ========"
