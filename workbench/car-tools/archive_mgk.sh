#!/bin/bash
# archive_mgk.sh — move the megakernel rail out of the worktree/tmp into a durable archive
# with a provenance manifest. Run on localhost.
set -u
SRC=/srv/patch-stage/v031-merge-recon/wt/vllm/gfx906_mgk
DST=/srv/patch-stage/archive/mgk-rail-20261101
IMG=v31-dflash:1.35

rm -rf "$DST"; mkdir -p "$DST"
cp -r "$SRC" "$DST/gfx906_mgk"
rm -rf "$DST"/gfx906_mgk/build_obj "$DST"/gfx906_mgk/*.o 2>/dev/null || true

# the built .so as it exists in the image (the authoritative binary)
docker run --rm -v "$DST":/out "$IMG" cp /usr/local/lib/libmgk_serve.so /out/libmgk_serve.so 2>/dev/null || true

cat > "$DST/README.md" <<'EOF'
# Megakernel rail — archived 2026-11-01

Source of the 27B megakernel experiments (mlp_op / gdn_spec_op / gdn_dec_op + HIP kernels).
Copied out of `v031-merge-recon/wt/vllm/gfx906_mgk` so it does not live only in a worktree or /tmp.

STATUS: **PARKED, NOT SHIPPED.** Measured 2026-11-01 on v31-dflash:1.35: enabling the rail
(`VLLM_GFX906_MGK_MLP=1` + the five hook files) gave C1 123.0 / C8 222.3 / C16 264.6, while the
control with the SAME files and the rail OFF gave C1 129.8 / C8 225.0 / C16 262.3. The gain came
from the older model files, not from the rails. See the wiki:
projects/mi50-vllm/references/megakernel-rail.md

Build (must run inside the image; host ROCm produces an unloadable .so):
    cd gfx906_mgk && bash build_mgk_serve.sh

Hooks (the reason it is not baked active): mlp_op / gdn ops are called from five MODEL files
(qwen2_moe.py, qwen_gdn_linear_attn.py, qwen3_5.py, qwen3_next.py, base_loader.py). Those worktree
copies are Oct-17/18 and older than 1.33/1.34, so baking them silently reverts newer engine code.
To ship it properly the hooks must become registered ops at engine seams (see the production-readiness plan).
EOF

( cd "$DST" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
echo "archived to $DST"
du -sh "$DST"; echo "--- files:"; ls "$DST" | head; echo "--- manifest:"; wc -l < "$DST/MANIFEST.sha256"
