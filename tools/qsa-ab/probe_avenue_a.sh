#!/bin/bash
# probe_avenue_a.sh — re-prove (or refute) the `illegal memory access` premise behind
# _TOPK_KERNEL_MAX_WIDTH = 8192, on the CURRENT binaries.
#
# Corrections applied after advisor review of the first draft:
#   * ONE PROCESS PER CASE. The original method's whole point ("one process per width so a
#     sticky HIP error cannot masquerade as the next case's failure"); a loop in one process
#     defeats it.
#   * dtype = float32. ops/qsa.py builds `logits = torch.empty((rows, columns), dtype=torch.float32)`,
#     so fp16 would either trip a dtype check or read past the tensor.
#   * columns != width is tested too: the fault may depend on columns > topk (the long-context
#     kernel branch), and columns == topk alone can give a false OK.
#   * rows 1 AND 4 (MTP verify shape) — a fault that only reproduces with rows>1 would hide.
#   * correctness, not just crash-freedom: at non-faulting widths the kernel's selection is
#     compared against the reference as per-row index SETS (ties in equal logits make order
#     meaningless).
#   * both images: the ceiling is a property of the compiled `_C` + ROCm build, which may differ.
#
# Usage: ./probe_avenue_a.sh [image ...]
set -u
IMAGES=${*:-hermesbradgharrison/vllm-gfx906:1.37 mi50-vllm:2.1-qsa}
OUT=/srv/patch-stage/qsa-test/avenue-a-$(date -u +%Y%m%dT%H%M%SZ).txt

PY=$(mktemp /tmp/avena.XXXXXX.py)
cat > "$PY" <<'PYEOF'
import sys, torch
from vllm import _custom_ops as ops

width   = int(sys.argv[1])   # block_topk  (the k in top_k_per_row_decode)
columns = int(sys.argv[2])   # logits columns (compressed-token width)
rows    = int(sys.argv[3])

torch.manual_seed(0)
# Same dtype the guard passes: reference path mirrors indexer_topk's torch backend on float32.
logits = torch.randn((rows, columns), dtype=torch.float32, device="cuda")
row_ends = torch.full((rows,), columns, dtype=torch.int32, device="cuda")
blocks = torch.full((rows, width), -1, dtype=torch.int32, device="cuda")

print(f"  torch {torch.__version__} hip {torch.version.hip} dev {torch.cuda.get_device_name(0)}")

try:
    ops.top_k_per_row_decode(logits, 1, row_ends, blocks, rows,
                             logits.stride(0), logits.stride(1), width)
    torch.cuda.synchronize()
except Exception as exc:
    msg = str(exc).splitlines()[0][:180]
    print(f"  RESULT width={width} columns={columns} rows={rows} -> FAULT {type(exc).__name__}: {msg}")
    sys.exit(3)

# correctness: compare against the reference selection as per-row index sets
w = min(width, columns)
ref = torch.topk(logits, w, dim=-1).indices.to(torch.int32)
got = blocks[:, :w]
mismatch = 0
for r in range(rows):
    if set(ref[r].tolist()) != set(got[r].tolist()):
        mismatch += 1
padded_ok = bool((blocks[:, w:] == -1).all().item()) if w < width else True
print(f"  RESULT width={width} columns={columns} rows={rows} -> OK "
      f"rows_mismatched={mismatch} padding_ok={padded_ok}")
sys.exit(1 if (mismatch or not padded_ok) else 0)
PYEOF

echo "image,width,columns,rows,status" > "$OUT"
rc_any=0

for IMG in $IMAGES; do
  echo
  echo "################ IMAGE $IMG"
  for spec in "8192 8192 1" "8192 25828 1" "8192 25828 4" \
              "8193 8193 1" "8193 25828 4" \
              "12288 12288 1" "12288 25828 1" "12288 25828 4" \
              "16384 16384 1" "16384 25828 1" "16384 25828 4" "16384 65536 1"; do
    set -- $spec
    W=$1; C=$2; R=$3
    printf "width=%-6s columns=%-6s rows=%s\n" "$W" "$C" "$R"
    docker run --rm --device=/dev/kfd --device=/dev/dri \
      -v "$PY":/probe.py:ro --entrypoint python3 "$IMG" /probe.py "$W" "$C" "$R" 2>&1 \
      | grep -E "torch |RESULT"
    status=$?
    [ "$status" -ne 0 ] && rc_any=1
    echo "$IMG,$W,$C,$R,$status" >> "$OUT"
  done
done

rm -f "$PY"
echo
echo "=== summary written to $OUT ==="
cat "$OUT"
exit "$rc_any"
