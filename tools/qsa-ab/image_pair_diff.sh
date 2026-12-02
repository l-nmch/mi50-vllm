#!/bin/bash
# image_pair_diff.sh — the diff that the live A/B actually needs: 1.37 vs 2.1-qsa,
# over the whole vllm package PLUS the binaries, because boot #11 proves the memory
# delta is NOT in the 53-file Python closure I diffed first.
#
# Why binaries: boot #11's three OOM lines each read
#   31.98 total / 19.60 allocated by PyTorch / ~66 MiB reserved-unallocated
# so ~12.3 GiB per card lives OUTSIDE the PyTorch allocator, on cards 0/1/2 alike.
# That is a non-torch buffer: CAR workspace, the gfx906 FA gather prealloc, a KV-slot
# buffer, or a HIP/C++ allocation. None of those are Python, so a Python-only
# manifest cannot find it.
#
#   ./image_pair_diff.sh <imageA> <imageB>
set -u
A=${1:?usage: image_pair_diff.sh <imageA> <imageB>}
B=${2:?}
OUT=/srv/patch-stage/qsa-test/pairdiff-$(echo "$A$B" | tr '/:' '__')-$(date -u +%Y%m%dT%H%M%SZ).txt
SP=/usr/local/lib/python3.12/dist-packages

manifest() {
  local img=$1 dest=$2
  : > "$dest"
  # python package + car + every .so the runtime can load
  docker run --rm --entrypoint sh "$img" -c "
    find $SP/vllm -name '*.py' -type f -exec md5sum {} \; 2>/dev/null
    find /opt/car /usr/local/lib -maxdepth 2 -name '*.so*' -type f -exec md5sum {} \; 2>/dev/null
    find $SP -maxdepth 1 -name '*.so*' -type f -exec md5sum {} \; 2>/dev/null
    find $SP/vllm -name '*.so*' -type f -exec md5sum {} \; 2>/dev/null
  " 2>/dev/null | sed "s|$SP/||; s|^|  |" | sed 's/^  //' >> "$dest"
}

echo "A = $A"
echo "B = $B"
manifest "$A" /tmp/pair_a.txt
manifest "$B" /tmp/pair_b.txt

python3 - "$A" "$B" "$OUT" <<'PY' | tee "$OUT"
import sys, pathlib
A, B, out = sys.argv[1], sys.argv[2], sys.argv[3]

def load(p):
    d = {}
    for line in pathlib.Path(p).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            d[parts[1].strip()] = parts[0]
    return d

a, b = load("/tmp/pair_a.txt"), load("/tmp/pair_b.txt")
print(f"files: A {len(a)}  B {len(b)}")

drift = sorted(n for n in (a.keys() & b.keys()) if a[n] != b[n])
only_a = sorted(a.keys() - b.keys())
only_b = sorted(b.keys() - a.keys())

def bucket(n):
    if n.endswith((".so", ".so.1", ".so.2")) or ".so" in n:
        return "BINARY"
    for k in ("model_loader", "gpu_worker", "model_runner", "fused_moe", "qwen4_exp",
              "gfx906_fa", "ple_offload", "mtp", "envs", "arg_utils", "worker"):
        if k in n:
            return "LOADPATH"
    return "other"

for label, items in (("DRIFT (content differs)", drift),
                     (f"only in A", only_a),
                     (f"only in B", only_b)):
    print(f"\n## {label}: {len(items)}")
    for grp in ("BINARY", "LOADPATH", "other"):
        rows = [n for n in items if bucket(n) == grp]
        if not rows:
            continue
        print(f"  -- {grp} ({len(rows)})")
        for n in rows:
            if label.startswith("DRIFT"):
                print(f"     {n}\n         A {a[n][:12]}  B {b[n][:12]}")
            else:
                print(f"     {n}")
print("\n# the load-path and binary rows are the candidate set for the 12.3 GiB")
PY

echo
echo "out: $OUT"
