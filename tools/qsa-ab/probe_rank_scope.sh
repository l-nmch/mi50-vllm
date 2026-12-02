#!/bin/bash
# probe_rank_scope.sh — free checks: torch/ROCm per image, warning_once semantics,
# and whether the QSA decode selection is rank-gated (why only TP0 logged the warning).
set -u
echo "=== torch / hip per image (torch only — no vllm import, so no GPU needed) ==="
for IMG in hermesbradgharrison/vllm-gfx906:1.37 mi50-vllm:2.1-qsa mi50-vllm:rc2; do
  printf '%-38s ' "$IMG"
  docker run --rm --entrypoint python3 "$IMG" -c 'import torch; print(torch.__version__, "hip", torch.version.hip)' 2>&1 | tail -1
done

echo
echo "=== warning_once implementation in 2.1-qsa (is it rank0-only?) ==="
docker run --rm --entrypoint sh mi50-vllm:2.1-qsa -c 'grep -n -A14 "def warning_once" /usr/local/lib/python3.12/dist-packages/vllm/logger.py | head -24'

echo
echo "=== same in 1.37 (compare) ==="
docker run --rm --entrypoint sh hermesbradgharrison/vllm-gfx906:1.37 -c 'grep -n -A14 "def warning_once" /usr/local/lib/python3.12/dist-packages/vllm/logger.py | head -24'

echo
echo "=== QSA selection call sites in the tree ==="
cd /srv/worktrees/disagg || exit 1
grep -n "qsa_select_paged_tokens\|_select_qsa_block_ranks\|qsa_select_paged_blocks\|def qsa_" vllm/models/qwen4_exp/amd/ops/qsa.py | head -16

echo
echo "=== the guarded call site (ops/qsa.py ~1005-1050) ==="
sed -n '1005,1050p' vllm/models/qwen4_exp/amd/ops/qsa.py
