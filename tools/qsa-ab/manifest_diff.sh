#!/bin/bash
# manifest_diff.sh — the full drift list between an image and the repo tree for the
# QSA + PLE closure. Read-only, no GPU, no boot.
#
# Why the whole class and not three files: the session found TWO drift instances by hand
# (ple_layer.py, int_wna16.py) and both cost boots. The durable artifact is the manifest,
# and it is what a build gate should check — not a hand-picked list that grows one file
# per incident.
#
# NOTE ON THE COMPARISON: the first version of this used `join`, which silently dropped a
# real drift (ple_layer.py) because the two manifests were not sorted LC_ALL=C on the same
# field. That is the exact failure mode this tool exists to prevent, so the diff is done in
# Python with an explicit dict. Never reintroduce a shell join here.
#
#   ./manifest_diff.sh [image]        (default mi50-vllm:2.1-qsa)
set -u
IMG=${1:-mi50-vllm:2.1-qsa}
TREE=/srv/worktrees/disagg
OUT=/srv/patch-stage/qsa-test/manifest-diff-$(echo "$IMG" | tr '/:' '__')-$(date -u +%Y%m%dT%H%M%SZ).txt

# The closure that matters: the QSA ops, the PLE integration, and the MoE kernel picker.
PATHS="vllm/models/qwen4_exp vllm/v1/ple_offload vllm/model_executor/layers/ple_offload_layer.py \
vllm/model_executor/layers/fused_moe/oracle/int_wna16.py vllm/gfx906_fa"

echo "image : $IMG"
echo "tree  : $TREE"
echo "out   : $OUT"

docker run --rm --entrypoint sh "$IMG" -c "
for p in $PATHS; do
  f=/usr/local/lib/python3.12/dist-packages/\$p
  [ -e \"\$f\" ] || continue
  if [ -d \"\$f\" ]; then find \"\$f\" -name '*.py' -type f -exec md5sum {} \\;
  else md5sum \"\$f\"; fi
done | sed 's|/usr/local/lib/python3.12/dist-packages/||'
" > /tmp/img_manifest.txt 2>/dev/null

( cd "$TREE" && for p in $PATHS; do
    if [ -d "$p" ]; then find "$p" -name '*.py' -type f -exec md5sum {} \;
    elif [ -e "$p" ]; then md5sum "$p"; fi
  done ) > /tmp/tree_manifest.txt 2>/dev/null

python3 - "$IMG" "$OUT" <<'PY' | tee "$OUT"
import sys, pathlib

img_tag, out_path = sys.argv[1], sys.argv[2]

def load(path):
    d = {}
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        d[name.strip()] = digest
    return d

img, tree = load("/tmp/img_manifest.txt"), load("/tmp/tree_manifest.txt")

print(f"files: image {len(img)}  tree {len(tree)}")

drift = sorted(n for n in (img.keys() & tree.keys()) if img[n] != tree[n])
img_only = sorted(img.keys() - tree.keys())
tree_only = sorted(tree.keys() - img.keys())

print(f"\n# DRIFT — image != tree ({len(drift)} files)")
for n in drift:
    print(f"  {n}\n      image {img[n][:12]}   tree {tree[n][:12]}")

print(f"\n# image-only — present in the image, absent from the tree ({len(img_only)})")
for n in img_only:
    print(f"  {n}  ({img[n][:12]})")

print(f"\n# tree-only — in the repo, absent from the image ({len(tree_only)})")
for n in tree_only:
    print(f"  {n}  ({tree[n][:12]})")

print(f"\n# verdict: {'CLEAN' if not drift else str(len(drift)) + ' drifting file(s)'}")
PY

echo
echo "manifest: $OUT"
