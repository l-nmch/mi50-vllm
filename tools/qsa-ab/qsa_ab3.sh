#!/bin/bash
# tools/qsa-ab/qsa_ab3.sh — one arm of the QSA A/B, run with llama-dev STOPPED.
#
#   ./qsa_ab3.sh qsa21     # image mi50-vllm:2.1-qsa    on :8792
#   ./qsa_ab3.sh rc2       # image mi50-vllm:rc2        on :8791
#
# Run the qsa21 arm first and only run rc2 if qsa21 boots AND answers — the A/B assumes
# the fixed image works.
#
# PRECONDITIONS (checked by the caller, not here):
#   systemctl --user is-active llama-dev   -> inactive
#   ss -ltnp | grep :8443                  -> nothing
#   docker ps --filter name=q27split       -> absent
#   rocm-smi --showmeminfo vram            -> every card < 1 GiB, two samples 5 s apart
#
# WHY THIS EXISTS: the Flash-Next checkpoint cannot be brought up while prod owns the cards,
# and the llama-dev acquire/restore cycle cost more than it protected (a restore started
# three seconds AFTER a teardown in job-000036). So: one long window, plain docker, prod down
# throughout, nothing restarted at the end.
#
# BOOT NUMBERS: these are the runbook's (boot_flashnext.sh UTIL=0.90 / BATCH=1632), NOT the
# ones that OOMed earlier in the session (0.93 / 1600, then 0.93 / 512).
#
# The trigger config is config-fullctx.json: indexer_budget = max_position_embeddings =
# 262144, so addressable_token_topk caps token_topk at 262144/4 = 65536 and
# block_topk = 65536/4 = 16384 — above _TOPK_KERNEL_MAX_WIDTH (8192), i.e. the guarded path.
# width = min(block_topk, columns) and columns = ceil(seq_len/4), so only a sequence longer
# than 4 x 16384 = 65,536 tokens drives the reference selection at full width.

set -u

ARM=${1:-}
case "$ARM" in
  qsa21) IMG=${IMG:-mi50-vllm:2.1-qsa}; PORT=8792 ;;
  rc2)   IMG=mi50-vllm:rc2;     PORT=8791 ;;
  *)     echo "usage: $0 qsa21|rc2" >&2; exit 2 ;;
esac
NAME="qsa-ab-$ARM"

HERE=$(cd "$(dirname "$0")" && pwd)
# logs stay beside the origin of this work, not in the repo (they are evidence, not source)
OUT=${OUT:-/srv/patch-stage/qsa-test}
MODEL=/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4
PLE=/srv/models/ple-quant-ours
# override for the narrower trigger used in earlier windows; default is the full-context one
CFG=${CFG:-$HERE/config-fullctx.json}
GMU=${GMU:-0.90}
MBT=${MBT:-1632}
SEQS=${SEQS:-4}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1200}      # 20 min from `docker run`, per Brad
# MTP speculative decoding, as the runbook runs it. Overridable so a diagnostic can drop it:
#   SPEC='' ./qsa_ab3.sh qsa21
SPEC=${SPEC-'{"method":"mtp","num_speculative_tokens":3}'}
SPEC_ARGS=()
[ -n "$SPEC" ] && SPEC_ARGS=(--speculative-config "$SPEC")
export STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$OUT/$ARM-$STAMP.log
CACHE=/srv/vllm-caches/qsa-ab-$ARM

mkdir -p "$OUT" "$CACHE/vllm" "$CACHE/triton" "$CACHE/torchinductor"
say() { echo; echo "########## $* ##########"; }
say "ARM $ARM — image $IMG on :$PORT (gmu=$GMU MBT=$MBT seqs=$SEQS cfg=$(basename "$CFG"))"
echo "docker image id: $(docker image inspect "$IMG" --format '{{.Id}}')"
echo "config block_topk derivation:"
python3 - "$CFG" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["text_config"]
ratio, maxlen = t["indexer_compress_ratio"], t["max_position_embeddings"]
addr = -(-maxlen // ratio)
tok = min(t["indexer_budget"], addr)
print("   budget=%d ratio=%d addressable=%d token_topk=%d block_topk=%d  (>8192: %s)"
      % (t["indexer_budget"], ratio, addr, tok, tok // ratio, tok // ratio > 8192))
PY

# Nothing of ours may survive this script: prod is deliberately NOT restored afterwards,
# and a stray engine holding 20+ GiB/card would poison the next thing Brad starts.
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

docker rm -f "$NAME" >/dev/null 2>&1

# Deliberately NOT --rm: the container must survive an engine crash so `docker logs` can
# still read the fault. A dying container is exactly the evidence this arm exists for.
docker run -d --name "$NAME" \
  --network host \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
  --ipc=host --cap-add=SYS_NICE --cap-add=IPC_LOCK --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -v "$MODEL":/model:ro \
  -v "$CFG":/model/config.json:ro \
  -v "$PLE":/ple:ro \
  $( [ "${NO_OVERLAYS:-0}" = 1 ] || printf '%s\n' \
  "-v /srv/patch-stage/ship/transformers/configuration_utils.py:/usr/local/lib/python3.12/dist-packages/transformers/configuration_utils.py:ro" \
  "-v ${PLE_LAYER:-/srv/patch-stage/ship/vllm/models/qwen4_exp/amd/ple_layer.py}:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/ple_layer.py:ro" \
  "-v /srv/patch-stage/ki/mtp_dense.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/mtp.py:ro" \
  "-v /srv/patch-stage/ki/int_wna16_gfx906.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/oracle/int_wna16.py:ro" ) \
  $( [ -n "${QSA_SRC:-}" ] && printf '%s\n' \
  "-v $QSA_SRC/vllm/models/qwen4_exp/amd/ops/qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/ops/qsa.py:ro" \
  "-v $QSA_SRC/vllm/models/qwen4_exp/amd/qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/qsa.py:ro" \
  "-v $QSA_SRC/vllm/models/qwen4_exp/amd/indexer_qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/indexer_qsa.py:ro" ) \
  -v "$CACHE/vllm":/root/.cache/vllm:rw \
  -v "$CACHE/triton":/root/.triton/cache:rw \
  -v "$CACHE/torchinductor":/root/.cache/torchinductor:rw \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  ${ALLOC_CONF:+-e PYTORCH_CUDA_ALLOC_CONF="$ALLOC_CONF"} \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_PLE_CPU_OFFLOAD=1 \
  -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 \
  -e VLLM_PLE_IPC_PATH="ipc:///tmp/vllm-ple-offload-$ARM.sock" \
  -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 \
  -e PLE_OFFLOAD_ANON=1 \
  -e VLLM_MTP_DENSE=1 \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e NCCL_P2P_DISABLE=1 \
  -e RCCL_P2P_DISABLE=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  "$IMG" \
  vllm serve /model \
    --served-model-name q38fn \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --dtype float16 \
    --kv-cache-dtype float16 \
    --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 \
    --max-num-seqs "$SEQS" \
    --max-num-batched-tokens "$MBT" \
    --gpu-memory-utilization "$GMU" \
    ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}' \
    --skip-mm-profiling \
    --trust-remote-code \
    --host 0.0.0.0 --port "$PORT" >/dev/null 2>&1

RUN_TS=$(date +%s)
say "waiting for startup (limit ${BOOT_TIMEOUT}s from docker run; readiness from the container log, not a proxy)"

READY=0
while :; do
  ELAPSED=$(( $(date +%s) - RUN_TS ))
  if [ "$ELAPSED" -ge "$BOOT_TIMEOUT" ]; then
    echo "!! boot timeout: no startup in ${BOOT_TIMEOUT}s (elapsed ${ELAPSED}s)"
    break
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    echo "!! container exited after ${ELAPSED}s"
    break
  fi
  if docker logs "$NAME" 2>&1 | grep -q "Application startup complete"; then
    READY=1
    echo "startup complete after ${ELAPSED}s"
    break
  fi
  [ $((ELAPSED % 60)) -lt 10 ] && echo "   booting ${ELAPSED}s  $(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{printf "%.1f ", $NF/1073741824}')"
  sleep 10
done

BOOTED=0
if [ "$READY" = 1 ]; then
  CODE=$(curl -s -o /dev/null -w '%{http_code}' -m 20 "http://127.0.0.1:$PORT/v1/models")
  echo "/v1/models -> $CODE"
  [ "$CODE" = "200" ] && BOOTED=1
fi

if [ "$BOOTED" = 1 ]; then
  say "prompts"
  python3 - <<'PY'
import json
json.dump({"model": "q38fn", "prompt": "Reply with exactly the word: OK",
           "max_tokens": 64, "temperature": 0, "ignore_eos": True},
          open("/tmp/qsa_short.json", "w"))
body = "\n".join("line %d: the quick brown fox jumps over the lazy dog." % i
                 for i in range(1, 5801))
json.dump({"model": "q38fn",
           "prompt": "Here is a long log excerpt.\n\n" + body +
                     "\n\nEnd of excerpt. Reply with exactly: LONG-OK",
           "max_tokens": 64, "temperature": 0, "ignore_eos": True},
          open("/tmp/qsa_long.json", "w"))
print("   short + long payloads written (~80k tokens for 'long')")
PY
  for kind in short long; do
    OUTJ=$OUT/$ARM-$kind-$STAMP.json
    CODE=$(curl -s -o "$OUTJ" -w '%{http_code}' -m 1800 -H 'Content-Type: application/json' \
      --data @/tmp/qsa_$kind.json "http://127.0.0.1:$PORT/v1/completions")
    echo "  $kind: http=$CODE"
    python3 - "$OUTJ" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as exc:
    print("    unparseable:", exc); raise SystemExit
if "choices" in d:
    u = d.get("usage") or {}
    print("    content=%r  prompt_tokens=%s completion_tokens=%s"
          % ((d["choices"][0].get("text") or "")[:120], u.get("prompt_tokens"), u.get("completion_tokens")))
else:
    print("    ERROR:", json.dumps(d)[:400])
PY
  done
fi

docker logs "$NAME" > "$LOG" 2>&1
say "evidence — $LOG"
echo "-- guarded-path proof --"
echo "   count of 'beyond the top-k kernel's verified ceiling': $(grep -c "beyond the top-k kernel's verified ceiling" "$LOG" 2>/dev/null || true)"
grep -m 2 "QSA selection width" "$LOG" 2>/dev/null || echo "   (no guarded-path warning)"
echo "-- addressable cap --"
grep -m 2 "capping the selection width" "$LOG" 2>/dev/null || echo "   (cap not triggered: budget <= addressable)"
echo "-- KV / sizing --"
grep -E "GPU KV cache size|Available KV cache memory" "$LOG" 2>/dev/null | tail -3 || true
echo "-- failures --"
for pat in "illegal memory access" "Memory access fault" "HSA_STATUS_ERROR" "HIP error" "Aborted" "core dumped" "OutOfMemoryError" "EngineCore failed" "restart"; do
  echo "   $pat: $(grep -ci "$pat" "$LOG" 2>/dev/null || true)"
done
echo "-- PyTorch accounting at first OOM, if any --"
grep -m 1 -o "Tried to allocate[^.]*\. GPU [0-9][^.]*\." "$LOG" 2>/dev/null || echo "   (no OOM)"
echo "-- first failing frame, if the worker died --"
grep -m 1 -B6 "torch.OutOfMemoryError" "$LOG" 2>/dev/null | grep -E "File \"" | tail -3 || echo "   (none)"

say "ARM $ARM done — booted=$BOOTED  log=$LOG"
exit $([ "$BOOTED" = 1 ] && echo 0 || echo 1)
