#!/bin/bash
# sample_worker.sh OUT — 15 py-spy dumps of a TP worker during decode (container-namespace pid).
set -u
OUT=${1:-/tmp/samples.txt}
W=$(docker exec -u root Qwen-27B python3 -c '
import os
want = "VLLM::Worker_TP"
for pid in sorted(int(x) for x in os.listdir("/proc") if x.isdigit()):
    try:
        if open(f"/proc/{pid}/comm").read().strip() == want:
            print(pid); break
    except Exception:
        pass
')
echo "worker_container_pid=$W" > "$OUT"
for i in $(seq 1 15); do
  echo "---SAMPLE $i" >> "$OUT"
  docker exec -u root Qwen-27B py-spy dump --pid "$W" >> "$OUT" 2>&1
done
echo "done -> $OUT"
