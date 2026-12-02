#!/bin/bash
# probe_scope.sh — why did only TP0 log the guarded-path warning?
set -u
IMG=mi50-vllm:2.1-qsa
echo "=== LogScope + _should_log_with_scope ==="
docker run --rm --entrypoint sh "$IMG" -c 'grep -n -B2 -A18 "def _should_log_with_scope" /usr/local/lib/python3.12/dist-packages/vllm/logger.py'
echo
echo "=== LogScope definition ==="
docker run --rm --entrypoint sh "$IMG" -c 'grep -n -A12 "^class LogScope\|^LogScope" /usr/local/lib/python3.12/dist-packages/vllm/logger.py | head -20'
echo
echo "=== _print_warning_once ==="
docker run --rm --entrypoint sh "$IMG" -c 'grep -n -A16 "def _print_warning_once" /usr/local/lib/python3.12/dist-packages/vllm/logger.py'
echo
echo "=== does the model broadcast the selection between ranks? ==="
cd /srv/worktrees/disagg || exit 1
grep -n "broadcast\|all_gather\|all_reduce" vllm/models/qwen4_exp/amd/ops/qsa.py vllm/models/qwen4_exp/amd/qsa.py | head -12
echo
echo "=== who calls qsa_select_paged_tokens (python op wrapper)? ==="
grep -rn "qsa_select_paged_tokens" vllm/models/qwen4_exp/ | head -8
