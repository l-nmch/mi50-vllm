#!/bin/bash
# champ_ladder.sh — THE canonical 27B serving benchmark (champ protocol, verbatim).
#
# Reproduces the recorded champ ladder exactly:
#   image   vllm-gfx906:0.31.0-dot4-tiled-dlwin (override with IMAGE=)
#   config  util 0.92 · seqs 16 · batch 4095 · 262144 · prefix ON · NS7 · metrics detailed
#   load    8 x 2000-token burn
#   rungs   C1 x3 · C8 x3 · C16 x1  (256 tokens, temp 0, wall clock, tokens/wall)
#   prompt  "What is the derivative of f(x) = x^3 sin(x)? Show each step."  (+ "(r{i})"/"(v{i})")
#
# Recorded champ numbers (2026-10-11): C1 98-100 · C8 215-218 · C16 230-231
#
# Usage:
#   champ_ladder.sh [served_name] [port]
# Env overrides:
#   IMAGE=...  UTIL=0.92  SEQS=16  BATCH=4095  MODEL_PATH=...
#   EXTRA_ENV="-e VLLM_GFX906_MGK_GDN=1 -e ..."   EXTRA_ARGS="--flag ..."
#   MOUNTS="-v host:ctr:ro"  SKIP_BOOT=1 (bench an already-running server)
set -uo pipefail

NAME_SERVED=${1:-champ-ladder}
PORT=${2:-8729}
IMAGE=${IMAGE:-vllm-gfx906:0.31.0-dot4-tiled-dlwin}
MODEL_PATH=${MODEL_PATH:-/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR}
DRAFT=${DRAFT:-/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR}
UTIL=${UTIL:-0.92}; SEQS=${SEQS:-16}; BATCH=${BATCH:-4095}; MAXLEN=${MAXLEN:-262144}
WT=${WT:-${WORK_DIR:-$HOME/gfx906}/v031-merge-recon/wt/vllm/model_executor/models}
# prod mounts these caches; without them every boot recompiles (~2 min/range) and the
# older prod image can hang in engine init after compiling. Keyed by content hash, so
# sharing across images is safe.
CACHE_MOUNTS=${CACHE_MOUNTS:-"-v ${CACHE_ROOT:-/models/.vllm-cache}:/root/.cache/vllm:rw -v ${CACHE_ROOT:-/models/.vllm-cache}/triton:/root/.triton/cache:rw -v ${CACHE_ROOT:-/models/.vllm-cache}/torchinductor:/root/.cache/torchinductor:rw"}
if [ -z "${DFLASH_MOUNTS+x}" ]; then
  DFLASH_MOUNTS="-v $WT/qwen3_dflash.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash.py:ro -v $WT/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro"
fi
CGRAPH_SIZES=${CGRAPH_SIZES:-128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1}
CGRAPH_JSON="{\"cudagraph_capture_sizes\":[$CGRAPH_SIZES]}"
if [ -z "${SPEC_JSON:-}" ]; then
  SPEC_JSON="{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":${NS:-7},\"kv_cache_dtype\":\"float16\",\"attention_backend\":\"CUSTOM\"}"
fi
# PREFIX=0 for PP sweeps: a prefill benchmark on a cache-enabled server is not a
# prefill benchmark. Decode keeps it ON (that is the prod config).
# this build has no --no-enable-prefix-caching; vLLM's default is OFF, so the
# correct way to disable is to omit the flag entirely.
if [ "${PREFIX:-1}" = "0" ]; then
  PREFIX_FLAG=""
else
  PREFIX_FLAG="--enable-prefix-caching"
fi

# multi-flag strings must be expanded UNQUOTED or they arrive as one argument
if [ -z "${SPEC_METRICS_ARGS+x}" ]; then
  SPEC_METRICS_FLAG="--per-request-spec-decode-metrics detailed"
else
  SPEC_METRICS_FLAG="$SPEC_METRICS_ARGS"
fi

C=${NAME_SERVED}-ctr
STAMP=$(date -u +%Y%m%d_%H%M%S)
OUT=${OUT:-${RESULTS_DIR:-./results}/$STAMP}
mkdir -p "$OUT"

say(){ echo "[$(date -u +%m-%d\ %H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

if [ "${SKIP_BOOT:-0}" != "1" ]; then
  docker rm -f "$C" >/dev/null 2>&1
  say "== CHAMP LADDER — image=$IMAGE util=$UTIL seqs=$SEQS batch=$BATCH =="
  # shellcheck disable=SC2086
  if [ -n "${POST_COPY:-}" ]; then DOCKERCMD="create"; else DOCKERCMD="run -d"; fi
  # CPU/memory pinning is an experiment, not a default: all four MI50s sit on
  # NUMA node 0 (verified 2026-10-21), so ${EXTRA_DOCKER_ARGS} can bind workers to
  # node 0 and stop the scheduler migrating them across UPI to node 1.
  docker $DOCKERCMD --name "$C" --device=/dev/kfd --device=/dev/dri \
    ${EXTRA_DOCKER_ARGS:-} \
    --group-add 993 --group-add video --ipc host --network host \
    -v ${MODELS_DIR:-/models}:/models:ro $DFLASH_MOUNTS ${CACHE_MOUNTS} ${MOUNTS:-} \
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
    -e HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3} -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
    -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1 \
    ${EXTRA_ENV:-} \
    "$IMAGE" vllm serve "$MODEL_PATH" --served-model-name "$NAME_SERVED" \
      --tensor-parallel-size ${TP:-4} --dtype float16 --kv-cache-dtype float16 \
      --mamba-ssm-cache-dtype ${SSM_DTYPE:-float32} \
      --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --max-num-batched-tokens "$BATCH" \
      --gpu-memory-utilization "$UTIL" --trust-remote-code --host 0.0.0.0 --port "$PORT" \
      ${PREFIX_FLAG} ${SPEC_METRICS_FLAG} \
      --compilation-config "$CGRAPH_JSON" \
      --speculative-config "$SPEC_JSON" \
      ${EXTRA_ARGS:-} >/dev/null 2>&1 || true
  if [ -n "${POST_COPY:-}" ]; then
    for pair in $POST_COPY; do
      src="${pair%%:*}"; dst="${pair#*:}"
      docker cp "$src" "$C:$dst"
    done
    docker start "$C" >/dev/null
  fi

  say "waiting READY (max 20 min) ..."
  for i in $(seq 1 240); do
    curl -s "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { say "READY (iter $i)"; break; }
    docker ps --format '{{.Names}}' | grep -qx "$C" || { say "DIED"; docker logs "$C" 2>&1 | tail -20 | tee -a "$OUT/run.log"; exit 1; }
    sleep 5
  done
  docker logs "$C" 2>&1 | grep -a "KV cache size" | tail -1 | tee -a "$OUT/run.log"
fi

# ---- identity + gate: describe and validate THIS container -------------------
# Everything below inspects the container that will actually be measured, so the
# gate and the stamp can never describe a different configuration (the old bug:
# run_locked gated an image-only boot, then champ_ladder re-booted with worktree
# mounts + spec metrics and measured that instead).
if [ "${SKIP_BOOT:-0}" != "1" ]; then
  # identity/gate/stamp only on the boot pass — the measure pass must not
  # overwrite stamp.env with GATE=skipped
  sysid=$(docker inspect "$C" --format '{{.Id}}')
  IMG_ID=$(docker inspect --format '{{.Id}}' "$IMAGE" | cut -c1-19)
  ARGV_SHA=$(docker inspect "$C" --format '{{json .Config.Cmd}}' | sha256sum | cut -c1-16)
  BLOCK=$(docker logs "$C" 2>&1 | grep -oE 'block size to [0-9]+' | tail -1 | grep -oE '[0-9]+')
  KV=$(docker logs "$C" 2>&1 | grep -oE 'KV cache size: [0-9,]+' | tail -1 | tr -dc '0-9')
  # a stamp of 0 is indistinguishable from "parse failed" — refuse rather than lie
  if [ -z "${BLOCK:-}" ] || [ -z "${KV:-}" ]; then
    say "FATAL: could not parse BLOCK='${BLOCK:-}' KV='${KV:-}' from container logs; the stamp would be a lie"
    docker logs "$C" 2>&1 | grep -aiE "block size|KV cache size" | tail -5 | tee -a "$OUT/run.log"
    exit 5
  fi

  GATE_TEXT=""
  if [ "${GATE:-0}" = "1" ]; then
    # Gate asserts the model can compute 391. The response may carry the answer
    # in `content` or, when thinking/preserve_thinking is on, in `reasoning` —
    # so the check scans the whole JSON body for the exact token 391 rather
    # than assuming which field the template filled.
    GATE_TEXT=$(curl -s -m 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"$NAME_SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":256,\"temperature\":0}" \
      | python3 -c 'import json,sys; b=sys.stdin.read(); print("391" if "391" in b else "NONE")' 2>/dev/null || echo NONE)
    if [ "$GATE_TEXT" != "391" ]; then
      say "GATE FAILED — got '$GATE_TEXT', expected exactly 391. No numbers."
      exit 3
    fi
    say "GATE OK: 391"
  fi

  printf 'CONTAINER_ID=%s\nIMG_ID=%s\nARGV_SHA=%s\nBLOCK=%s\nKV=%s\nGATE=%s\n' \
    "$sysid" "$IMG_ID" "$ARGV_SHA" "${BLOCK:-0}" "${KV:-0}" "${GATE_TEXT:-skipped}" > "$OUT/stamp.env"

  if [ "${BOOT_ONLY:-0}" = "1" ]; then
    say "BOOT_ONLY: server left running on :$PORT (container $C), stamp in $OUT/stamp.env"
    exit 0
  fi
fi


# ---- clocks: do NOT bother pinning ------------------------------------------
# Brad's A/B (auto vs forced perf level) measured ZERO benefit, and sysfs already
# reads "high" while sclk still idles at 925MHz between requests. The residual
# first-rep penalty (~0.28s at C1) is request-ramp, not clock mode, so it is
# handled statistically: two discarded warmups per rung + median of 5.

say "-- burn: 8 x 2000 tok at long-context (vnext parity: prompt-repeat 32)"
# Burn prompt: the canonical 27B protocol repeats this sentence 32x. Override with
# BURN_PROMPT="..." for models that emit EOS on it — e.g. Flash-Next echoes the
# sentence once then stops at temp 0, tripping the empty-warmup abort (2026-12-03).
# Pass BURN_PROMPT through env from the caller; the 27B default is unchanged.
BURN_PROMPT=${BURN_PROMPT:-$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog while the clock ticks steadily.']*32))")}
RP="$BURN_PROMPT"
for R in $(seq 1 8); do
  RSP=$(curl -s --max-time 3600 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "$(python3 -c "import json,sys; print(json.dumps({'model':'$NAME_SERVED','prompt':sys.argv[1],'max_tokens':2000,'temperature':0}))" "$RP")")
  # A short answer is not a dead engine: this prompt legitimately produces 20 chars
  # sometimes and 5k other times. Only invalid JSON / empty text means the server is
  # broken. Verbosity is reported, not enforced.
  read -r N FIN <<< "$(printf '%s' "$RSP" | python3 -c "
import json,sys
try:
    c = json.load(sys.stdin)['choices'][0]
    print(len(c.get('text') or ''), c.get('finish_reason') or '?')
except Exception:
    print(-1, 'INVALID')
" 2>/dev/null || echo "-1 INVALID")"
  printf %s "$RSP" > "/tmp/warmup_fail_$R.json"
  say "   failed body saved to /tmp/warmup_fail_$R.json ($(printf %s "$RSP" | wc -c) bytes)"
  if [ "${N:-"-1"}" -lt 0 ]; then say "   WARMUP FAILED on $R/8 (invalid response) — aborting"; exit 1; fi
  printf %s "$RSP" > "/tmp/warmup_fail_$R.json"
  say "   failed body saved to /tmp/warmup_fail_$R.json (empty text, finish=$FIN)"
  if [ "${N:-0}" -eq 0 ]; then say "   WARMUP FAILED on $R/8 (empty text, finish=$FIN) — aborting"; exit 1; fi
  say "   warmup $R/8 ($N chars, finish=$FIN)"
done

say "-- warmup is per-rung and adjacent to its measurement (clock decay in the gap)"
# why: CUDA graph capture is keyed on batch shape. The old burn did 8 sequential
# C1 runs, so the C8/C16 graphs captured during the first MEASURED rep -- that is
# the 159 vs 222 tok/s artefact in the 2026-10-21 C8 ladder.
warm() {
  W_C=$1; W_T=$2
  seq 1 $W_C | xargs -P $W_C -I{} sh -c "curl -s --max-time 900 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"$NAME_SERVED\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step. (w$W_T{})\",\"max_tokens\":256,\"temperature\":0}' >/dev/null 2>&1"
}
rocm-smi --showclocks > "$OUT/clocks_warm.txt" 2>&1 || true

run_rung() {
  R_C=$1; R_N=$2
  say "   warmup C$R_C x3 (discarded, AT RUNG SHAPE)"
  warm $R_C w${R_C}a
  warm $R_C w${R_C}b
  warm $R_C w${R_C}c
  rocm-smi --showclocks > "$OUT/clocks_c$R_C.txt" 2>&1 || true
  : > "$OUT/t_$R_C.txt"
  for r in $(seq 1 $R_N); do
    S=$(date +%s.%N)
    seq 1 $R_C | xargs -P $R_C -I{} sh -c "curl -s --max-time 900 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"$NAME_SERVED\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step. (r$R_C-$r-{})\",\"max_tokens\":256,\"temperature\":0}' > $OUT/c${R_C}_r${r}_{}.json"
    E=$(date +%s.%N)
    read -r TOK NSTREAM <<< "$(python3 "$(dirname "$0")/rep_tokens.py" "$OUT" "$R_C" "$r")"
    python3 -c "print(f'{($E-$S):.3f} ${TOK:-0} ${NSTREAM:-0}')" >> "$OUT/t_$R_C.txt"
  done
  if ! python3 "$(dirname "$0")/stat_rung.py" "$OUT/t_$R_C.txt" "$R_C" | tee -a "$OUT/run.log"; then
    say "RUNG C$R_C INVALID — aborting run (no numbers)"
    exit 4
  fi
}
say "-- C1 x3 (median)"
run_rung 1 5
say "-- C8 x3 (median)"
run_rung 8 5
say "-- C16 x3 (median)"
run_rung 16 5
rocm-smi --showclocks > "$OUT/clocks_end.txt" 2>&1 || true

if [ "${EXT:-1}" = "1" ]; then
say "-- extended sections (EXT=0 to skip)"
  python3 "$(dirname "$0")/bench_ext.py" "$PORT" "$NAME_SERVED" $( [ "${PROBE:-0}" = "1" ] && echo --probe ) 2>&1 | tee -a "$OUT/run.log"
fi

if [ "${KEEP:-0}" != "1" ]; then
  # cleanup must be VERIFIED — a silent rm failure leaves a 32.9 GB container that
  # blocks every later run's preflight (hit on 2026-10-21: leftover from 17:15 kept
  # the 17:40 run waiting until it timed out).
  docker rm -f "$C" >/dev/null 2>&1 || true
  if docker ps -a --format '{{.Names}}' | grep -qx "$C"; then
    say "WARN: $C survived rm -f — forcing kill"
    docker kill "$C" >/dev/null 2>&1 || true
    sleep 2
    docker rm -f "$C" >/dev/null 2>&1 || true
  fi
  if docker ps -a --format '{{.Names}}' | grep -qx "$C"; then
    say "ERROR: $C STILL PRESENT — GPU memory may stay allocated. Remove it manually."
  else
    say "cleanup: $C removed, GPUs released"
  fi
fi
say "== DONE — artifacts in $OUT =="
