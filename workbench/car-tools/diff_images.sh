#!/bin/bash
# diff_images.sh — objective content diff between the champion image and the current line.
# Produces: file counts, changed/added/removed lists for the vllm python tree, and the libs dir.
set -u
A=${1:-vllm-gfx906:0.31.0-dot4-tiled-dlwin}
B=${2:-v31-dflash:car}
PKG=/usr/local/lib/python3.12/dist-packages/vllm
W=/tmp/imgdiff; rm -rf $W; mkdir -p $W

for img in "$A" "$B"; do
  tag=$(echo "$img" | tr ':/' '__')
  docker run --rm "$img" bash -c "cd $PKG && find . -name '*.py' -print0 | sort -z | xargs -0 sha256sum" > "$W/$tag.py.txt" 2>/dev/null
  docker run --rm "$img" bash -c "ls -1 /usr/local/lib/*.so 2>/dev/null | xargs -r -n1 basename | sort" > "$W/$tag.libs.txt" 2>/dev/null
  docker run --rm "$img" bash -c "cat /usr/local/lib/python3.12/dist-packages/vllm/version.py 2>/dev/null | head -5; python3 -c 'import torch;print(\"torch\",torch.__version__)' 2>/dev/null" > "$W/$tag.ver.txt" 2>/dev/null
done

TA=$(echo "$A" | tr ':/' '__'); TB=$(echo "$B" | tr ':/' '__')
echo "### A=$A  files=$(wc -l < $W/$TA.py.txt)  B=$B  files=$(wc -l < $W/$TB.py.txt)"
echo
echo "### version/torch"
echo "--- A:"; cat "$W/$TA.ver.txt"
echo "--- B:"; cat "$W/$TB.ver.txt"
echo
awk '{print $1}' "$W/$TA.py.txt" | sort > "$W/a.sha"; awk '{print $2}' "$W/$TA.py.txt" | sort > "$W/a.path"
awk '{print $1}' "$W/$TB.py.txt" | sort > "$W/b.sha"; awk '{print $2}' "$W/$TB.py.txt" | sort > "$W/b.path"
echo "### files only in A (removed since): $(comm -23 $W/a.path $W/b.path | wc -l)"
comm -23 "$W/a.path" "$W/b.path" | head -25
echo
echo "### files only in B (new since): $(comm -13 $W/a.path $W/b.path | wc -l)"
comm -13 "$W/a.path" "$W/b.path" | head -40
echo
echo "### changed content (same path, different hash):"
join -j 2 <(sort -k2 "$W/$TA.py.txt") <(sort -k2 "$W/$TB.py.txt") | awk '$2!=$3 {print $1}' | sort > "$W/changed"
wc -l < "$W/changed"
echo "--- changed files in the quant/linear path:"
grep -E "quant|linear|exllama|w4a8|dot4|gptq" "$W/changed" | head -40
echo
echo "### libs A vs B"
echo "--- A:"; cat "$W/$TA.libs.txt"
echo "--- B:"; cat "$W/$TB.libs.txt"
