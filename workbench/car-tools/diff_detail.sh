#!/bin/bash
# diff_detail.sh — list the 19 changed files and show the quant-path code delta.
set -u
A=${1:-vllm-gfx906:0.31.0-dot4-tiled-dlwin}
B=${2:-v31-dflash:car}
PKG=/usr/local/lib/python3.12/dist-packages/vllm
W=/tmp/imgdiff

echo "### all 19 changed files:"
cat "$W/changed"

echo
echo "### kernel-registry delta (kernels/linear/__init__.py):"
for img in "$A" "$B"; do
  tag=$(echo "$img" | tr ':/' '__')
  docker run --rm "$img" cat "$PKG/model_executor/kernels/linear/__init__.py" > "$W/$tag.lin.py" 2>/dev/null
done
diff -u "$W/$(echo "$A" | tr ':/' '__').lin.py" "$W/$(echo "$B" | tr ':/' '__').lin.py" | head -60

echo
echo "### does A have w4a8/lanecol at all?"
docker run --rm "$A" bash -c "ls $PKG/model_executor/kernels/linear/mixed_precision/ 2>/dev/null" | head -20
echo "--- B:"
docker run --rm "$B" bash -c "ls $PKG/model_executor/kernels/linear/mixed_precision/ 2>/dev/null" | head -20
