#!/bin/bash
# Flatten the published base into a single-layer local image, faithfully.
#
# WHY: overlay2 caps the diff chain at 128 layers. hermesbradgharrison/mi50-vllm:2.0.0
# already carries 121, and Dockerfile.kernels adds 9+ before it dies with
# "max depth exceeded" -- inside a staging stage too, because the limit applies to every
# snapshot, not just the final image. Flattening the base once removes the pressure
# permanently. Nothing is retagged: 2.0.0 and rc2 are untouched; this writes a NEW tag.
#
# Config is reconstructed from `docker inspect` (not hardcoded) and then diffed against
# the original, so a lost ENV/label/CMD is a hard failure rather than a surprise at run time.

set -euo pipefail

SRC=hermesbradgharrison/mi50-vllm:2.0.0
FLAT=mi50-vllm:2.0.0-flat
CH=/tmp/flat_changes.txt

echo "=== 0. source identity ==="
docker image inspect "$SRC" --format 'id={{.Id}}
layers={{len .RootFS.Layers}}'

echo "=== 1. derive --change args from the source config ==="
docker image inspect "$SRC" --format '{{json .Config}}' > /tmp/flat_config.json
python3 - /tmp/flat_config.json > "$CH" <<'PY'
import json, sys

c = json.load(open(sys.argv[1]))
out = []
for e in c.get("Env") or []:
    out += ["--change", "ENV " + e]
for k, v in (c.get("Labels") or {}).items():
    out += ["--change", 'LABEL %s=%s' % (json.dumps(k), json.dumps(v))]
if c.get("Entrypoint"):
    out += ["--change", "ENTRYPOINT " + json.dumps(c["Entrypoint"])]
if c.get("Cmd"):
    out += ["--change", "CMD " + json.dumps(c["Cmd"])]
wd = c.get("WorkingDir")
if wd and wd != "/":
    out += ["--change", "WORKDIR " + wd]
if c.get("User"):
    out += ["--change", "USER " + c["User"]]
print("\n".join(out))
PY
echo "changes derived: $(grep -c '^--change$' "$CH")"

echo "=== 2. export | import (single shot) ==="
CID=$(docker create "$SRC")
echo "container: $CID"
mapfile -t CHG < "$CH"
docker export "$CID" | docker import "${CHG[@]}" - "$FLAT"
docker rm -f "$CID" >/dev/null

echo "=== 4. verify config parity ==="
docker image inspect "$SRC"      --format '{{json .Config}}' > /tmp/flat_a.json
docker image inspect "$FLAT"     --format '{{json .Config}}' > /tmp/flat_b.json
python3 - <<'PY'
import json

a = json.load(open("/tmp/flat_a.json"))
b = json.load(open("/tmp/flat_b.json"))
keys = ["Env", "Labels", "Cmd", "Entrypoint", "WorkingDir", "User"]
ok = True
for k in keys:
    va, vb = a.get(k), b.get(k)
    if k == "Env":
        va = sorted(va or [])
        vb = sorted(vb or [])
    if va != vb:
        ok = False
        print("MISMATCH", k)
        print("  source:", va)
        print("  flat  :", vb)
    else:
        print("ok      ", k, "=", va if k != "Labels" else "%d labels" % len(va or {}))
print("CONFIG PARITY:", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY

echo "=== 5. flatten layer count ==="
docker image inspect "$FLAT" --format 'flat layers={{len .RootFS.Layers}}'
