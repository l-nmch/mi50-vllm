#!/bin/bash
# state.sh — one clean read of bench state: processes, container, VRAM per GPU.
echo "arms procs:   $(ps -eo cmd | grep -c '[a]rms_135.sh')"
echo "champ procs:  $(ps -eo cmd | grep -c '[c]hamp_ladder.sh')"
echo "locked-ctr:   $(docker ps --format '{{.Names}}' | grep -c '^locked-ctr$')"
rocm-smi --showmeminfo vram --json 2>/dev/null > /tmp/vram.json
python3 - <<'PY'
import json
try:
    d = json.load(open("/tmp/vram.json"))
    vals = [(card, int(v)) for card, props in d.items() for k, v in props.items() if "Used" in k]
    for card, v in vals:
        print(f"  {card}: {v/2**30:.2f} GiB used")
    print("  MAX:", max(v for _, v in vals)/2**30, "GiB")
except Exception as e:
    print("  vram read failed:", e)
PY
echo "newest dirs:"; ls -t /srv/patch-stage/bench135/ 2>/dev/null | head -3
