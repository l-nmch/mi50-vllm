#!/bin/bash
# probe_radix_boundary.sh — the CORRECTED Avenue A closure.
#
# The trap this script exists to avoid: sampler.cu chooses the kernel instantiation by
# numColumns, not by the top-k width:
#
#   :876  numColumns <  12,288  -> topKPerRowDecode<k,false>  insertion  <<<..., topK*4>>>
#   :884  numColumns < 200,000  -> topKPerRowDecode<k,true>   radix      <<<..., topK*4>>>
#   :842  numColumns >= 200,000 -> split                                  <<<..., 2*topK*4>>>
#
# An earlier version of this probe set columns == k, so every k below 12,288 silently
# measured the INSERTION path while the engine takes RADIX (columns 25,828 at seq 103,312).
# The boundary number was right; the evidence for it was from the wrong instantiation.
# Hence: COLUMNS IS PINNED ABOVE THE THRESHOLD. Do not "simplify" it to columns == k.
#
# Also: the split path's ceiling is (65536-16656)/8 ~= 6,110, i.e. BELOW the 8192 floor.
# It is unreachable for this model (max columns = 262144/4 = 65,536) but that is why the
# ceiling is path-dependent and the comment must say so.
#
#   ./probe_radix_boundary.sh [image ...]
set -u
IMAGES=${*:-hermesbradgharrison/vllm-gfx906:1.37 mi50-vllm:2.1-qsa}
COLUMNS=${COLUMNS:-25828}     # >= 12288 so the radix instantiation is selected
KS=${KS:-"8192 8193 11264 12192 12220 12221"}
OUT=/srv/patch-stage/qsa-test/radix-boundary-$(date -u +%Y%m%dT%H%M%SZ).txt

PY=$(mktemp /tmp/radix.XXXXXX.py)
cat > "$PY" <<'PYEOF'
import sys, torch
from vllm import _custom_ops as ops
k, columns, rows = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(0)
# float32 — this is what qsa_mqa_paged allocates and what the guard passes.
logits = torch.randn((rows, columns), dtype=torch.float32, device="cuda")
ends = torch.full((rows,), columns, dtype=torch.int32, device="cuda")
blocks = torch.full((rows, k), -1, dtype=torch.int32, device="cuda")
try:
    ops.top_k_per_row_decode(logits, 1, ends, blocks, rows,
                             logits.stride(0), logits.stride(1), k)
    torch.cuda.synchronize()
except Exception as exc:
    print(f"FAULT {type(exc).__name__}: {str(exc).splitlines()[0][:120]}")
    sys.exit(3)
w = min(k, columns)
ref = torch.topk(logits, w, dim=-1).indices.to(torch.int32)
bad = sum(1 for r in range(rows) if set(ref[r].tolist()) != set(blocks[r, :w].tolist()))
print(f"OK rows_mismatched={bad}")
sys.exit(1 if bad else 0)
PYEOF

{
  echo "# kernel instantiation is chosen by numColumns (sampler.cu:876/884/842)"
  echo "# columns pinned at $COLUMNS (>= 12288 -> radix)"
  echo "image,k,columns,rows,result"
} > "$OUT"

for IMG in $IMAGES; do
  echo "## $IMG"
  for K in $KS; do
    R=$(docker run --rm --device=/dev/kfd --device=/dev/dri -v "$PY":/p.py:ro \
          --entrypoint python3 "$IMG" /p.py "$K" "$COLUMNS" 1 2>&1 | grep -E "OK |FAULT|Queue error" | head -1)
    [ -z "$R" ] && R="(no output — container died)"
    echo "  k=$K -> $R"
    echo "$IMG,$K,$COLUMNS,1,$R" >> "$OUT"
  done
done

rm -f "$PY"
echo
echo "out: $OUT"
