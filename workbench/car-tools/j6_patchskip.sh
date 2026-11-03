#!/bin/bash
# j6_patchskip.sh — prove car_flashnext.sh no longer mutates a 1.34+ image at runtime.
exec 9>/tmp/j6.lock
flock -n 9 || { echo "REFUSING: j6 already running"; exit 9; }
docker rm -f ppnc-ctr j6-ctr >/dev/null 2>&1
for i in $(seq 1 30); do
  v=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -c 'import json,sys;d=json.load(sys.stdin);print(max(int(x) for c in d.values() for k,x in c.items() if "Used" in k))')
  [ -n "$v" ] && [ "$v" -lt 1000000000 ] && break
  sleep 5
done
LOG=/tmp/j6_boot.log; : > $LOG
IMAGE=v31-dflash:1.37 CAR=1 nohup bash /srv/patch-stage/car/car_flashnext.sh j6-ctr 8850 >> $LOG 2>&1 &
for i in $(seq 1 160); do
  curl -s -o /dev/null --max-time 3 http://127.0.0.1:8850/health && { echo "READY after $((i*5))s"; break; }
  sleep 5
done
echo "===CAR_LINES"; grep -a "\[car\]" $LOG | head -5
echo "===SEAM_CHECK"; docker exec j6-ctr grep -c "MI50 CAR" /usr/local/lib/python3.12/dist-packages/vllm/platforms/rocm.py 2>/dev/null
echo "===WORKERS"; docker logs j6-ctr 2>&1 | grep -ac "MI50 CAR enabled"
