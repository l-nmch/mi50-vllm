#!/bin/bash
# probe_alloc_delta.sh — where is the ~12.3 GiB that sits outside the PyTorch allocator?
#
# Boot #11's three OOM lines are uniform: 31.98 total, 19.60 allocated by PyTorch,
# ~66 MiB reserved-unallocated, i.e. ~12.3 GiB non-torch on cards 0/1/2. Fragmentation is
# ruled out by the reserved figure. The image-pair diff names the candidates:
#   binaries   _gfx906_fa_C.so, w4a8_lanecol.so, dot4_serve.so
#   load path  gfx906_fa_backend.py, gfx906_fa_paged.py, gpu_worker.py, envs.py, arg_utils.py
# The FA backend is the only one of those that hipMallocs a gather/workspace buffer directly,
# which is precisely invisible to torch's allocator. This compares the two versions.
set -u
A=hermesbradgharrison/vllm-gfx906:1.37
B=mi50-vllm:2.1-qsa

echo "=== 1. the gather/split prealloc: size formula and env gates, in BOTH images ==="
for IMG in $A $B; do
  echo "########## $IMG"
  docker run --rm --entrypoint sh "$IMG" -c '
    f=/usr/local/lib/python3.12/dist-packages/vllm/gfx906_fa/gfx906_fa_backend.py
    echo "--- reserve/prealloc functions ---"
    grep -n "def gather_reserve_bytes\|def kv_split_reserve_bytes\|def gather_sk_pad\|gather preallocated\|GFX906_FA_GATHER\|GFX906_FA_KV_SLOT\|kv_slot" "$f" | head -24
    echo "--- what reads GFX906_FA_KV_SLOT repo-wide ---"
    grep -rn "GFX906_FA_KV_SLOT" /usr/local/lib/python3.12/dist-packages/vllm/ 2>/dev/null | head -12
  ' 2>/dev/null
  echo
done

echo "=== 2. is CAR actually on in 2.1-qsa? (libcar3 present + banner) ==="
for IMG in $A $B; do
  printf '%-38s ' "$IMG"
  docker run --rm --entrypoint sh "$IMG" -c 'ls -la /opt/car/libcar3.so 2>/dev/null | awk "{print \$5, \$9}"' 2>/dev/null || echo "MISSING"
done

echo
echo "=== 3. MmapShardedNGramEmbedding / ple_layer_madvise callers (tree + 1.37) ==="
cd /srv/worktrees/disagg || exit 1
echo "-- tree --"
grep -rn "MmapShardedNGramEmbedding\|ple_layer_madvise" vllm/ | head -10
echo "-- 1.37 image --"
docker run --rm --entrypoint sh $A -c 'grep -rn "MmapShardedNGramEmbedding\|ple_layer_madvise" /usr/local/lib/python3.12/dist-packages/vllm/ | head -10' 2>/dev/null

echo
echo "=== 4. the QSA output buffer: per-layer or shared? allocated when? ==="
grep -n "topk_indices_buffer" vllm/models/qwen4_exp/amd/qsa.py | head -6
sed -n '305,325p' vllm/models/qwen4_exp/amd/qsa.py
