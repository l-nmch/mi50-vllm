#!/bin/bash
# brad_working_cmd.sh — the known-good Flash-Next launch, verbatim, with /srv paths mapped.
#
# Brad's working command (2026-12-02), reproduced exactly. Only the host paths differ:
#   /srv/models                  -> /srv/models
#   /srv/models/ple-quant        -> /srv/models/ple-quant-ours
#   /srv/cache/{vllm,triton,inductor} -> /srv/vllm-caches/flashnext-working
# Everything else — image, caps, envs, flags, seqs, port — is as given.
#
# Deliberately ABSENT, because the working command has them absent:
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#     (it cleared the int_wna16 repack OOM but then PLE registration died with
#      hipErrorInvalidValue — sharing an expandable-segment storage over CUDA IPC)
#   --cap-add=SYS_PTRACE   (added while diagnosing; the working command does not need it)
#   any python file overlays (ple_layer / int_wna16 / mtp) — the image carries them
#
# Usage: ./brad_working_cmd.sh [image] [qsa_src]
#   qsa_src  optional: a repo tree whose three QSA files are mounted over the image's,
#            leaving every other byte of the working stack untouched.
set -u
IMG=${1:-hermesbradgharrison/vllm-gfx906:1.37}
QSA_SRC=${2:-}
NAME=qsa-ab-flashnext
PORT=8000
MODEL=${MODEL:-/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4}
PLE=${PLE:-/srv/models/ple-quant-ours}
# PER-IMAGE cache. A shared cache dir is a confound: vLLM reuses compiled
# artifacts and `modelinfos` across images, so an A/B "only the tag changed" is not
# actually one variable (caught by advisor review of the boot #10 vs #11 pair).
CACHE=${CACHE:-/srv/vllm-caches/flashnext}-$(echo "$IMG" | tr '/:' '__')
OUT=${OUT:-/srv/patch-stage/qsa-test}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$OUT/working-$STAMP.log
mkdir -p "$CACHE/vllm" "$CACHE/triton" "$CACHE/inductor" "$OUT"

QSA_ARGS=()
if [ -n "$QSA_SRC" ]; then
  QSA_ARGS=(
    -v "$QSA_SRC/vllm/models/qwen4_exp/amd/ops/qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/ops/qsa.py:ro"
    -v "$QSA_SRC/vllm/models/qwen4_exp/amd/qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/qsa.py:ro"
    -v "$QSA_SRC/vllm/models/qwen4_exp/amd/indexer_qsa.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd/indexer_qsa.py:ro"
  )
fi

echo "image : $IMG"
echo "model : $MODEL"
echo "qsa   : ${QSA_SRC:-<from image>}"
echo "log   : $LOG"

docker rm -f "$NAME" >/dev/null 2>&1
# no --rm: a crashed engine must keep its log
docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add 993 \
  $( [ -n "${SHM_PRIVATE:-}" ] && echo "--shm-size=32g" || echo "--ipc host" ) --network host \
  --cap-add=SYS_NICE --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  -v "$MODEL":/models/Qwen3.8-Flash-Next-W4A8-ple-int4:ro \
  ${CFG_OVERRIDE:+-v "$CFG_OVERRIDE":/models/Qwen3.8-Flash-Next-W4A8-ple-int4/config.json:ro} \
  -v "$PLE":/ple:ro \
  -v "$CACHE/vllm":/root/.cache/vllm \
  -v "$CACHE/triton":/root/.triton/cache \
  -v "$CACHE/inductor":/root/.cache/torchinductor \
  "${QSA_ARGS[@]}" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
  -e VLLM_MTP_DENSE=1 \
  $( [ "${PLE_OFFLOAD:-1}" = 1 ] && printf '%s\n' \
  "-e VLLM_PLE_CPU_OFFLOAD=1" \
  "-e VLLM_PLE_QUANT_DIR=/ple/ples_int4" \
  "-e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock" \
  "-e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600" \
  "-e PLE_OFFLOAD_ANON=1" ) \
  -e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 \
  -e VLLM_MI50_CAR=1 \
  -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \
  -e VLLM_MI50_CAR_SHM=/vllm_mi50_carflags$(date +%s) \
  -e CAR_CAP_MODE=7 -e CAR_EAGER=0 \
  -e VLLM_GFX906_BANNER=1 \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  "$IMG" \
  vllm serve /models/Qwen3.8-Flash-Next-W4A8-ple-int4 \
    --served-model-name local-flashnext \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
    --max-model-len 262144 --max-num-seqs "${SEQS:-10}" --max-num-batched-tokens "${MBT:-1600}" \
    --gpu-memory-utilization 0.93 --trust-remote-code \
    --host 0.0.0.0 --port "$PORT" \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}' \
    2>/tmp/qsa_dockerr.txt >/dev/null
if [ -s /tmp/qsa_dockerr.txt ]; then echo "docker run stderr:"; cat /tmp/qsa_dockerr.txt; fi

START=$(date +%s)
echo "waiting for Application startup complete (limit 1500s)"
for i in $(seq 1 150); do
  EL=$(( $(date +%s) - START ))
  if docker logs "$NAME" 2>&1 | grep -q "Application startup complete"; then
    echo "READY after ${EL}s"
    curl -s -o /dev/null -w "  /v1/models -> %{http_code}\n" "http://127.0.0.1:$PORT/v1/models"
    break
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != "true" ]; then
    echo "container exited after ${EL}s"
    break
  fi
  if [ $((i % 6)) -eq 0 ]; then
    GPU=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{printf "%.1f ", $NF/1073741824}')
    echo "  booting ${EL}s  $GPU"
  fi
  sleep 10
done

docker logs "$NAME" > "$LOG" 2>&1
echo "--- evidence ---"
echo "  PleOffload registered : $(grep -c 'PleOffload: registered' "$LOG")"
echo "  startup complete      : $(grep -c 'Application startup complete' "$LOG")"
echo "  guarded-path warning  : $(grep -c "beyond the top-k kernel's verified ceiling" "$LOG")"
echo "  OutOfMemoryError      : $(grep -ci 'OutOfMemoryError' "$LOG")"
echo "  hipErrorInvalidValue  : $(grep -ci 'hipErrorInvalidValue' "$LOG")"
echo "  illegal memory access : $(grep -ci 'illegal memory access' "$LOG")"
echo "  KV                    : $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' "$LOG" | tail -1)"
echo "log=$LOG"
