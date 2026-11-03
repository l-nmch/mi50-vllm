#!/bin/bash
# arms_135.sh — full pathway sweep on v31-dflash:1.35 (27B W8A8, TP4, DFlash2 NS7).
#
# Protocol: v1-bench shape (BATCH=4095, UTIL=0.92, SEQS=16, MAXLEN=262144 — the 27B prod/champion context) — the same shape the
# historical champion figures (C1 120-123 / C8 179-217 / C16 260.5) were measured at, so the
# numbers are comparable. Only the kernel-path flags differ between arms.
#
# Arms:
#   A stock      dot4 OFF, mgk OFF            (baseline: stock exllama everywhere, Triton FA, etc.)
#   B dot4       dot4=col, single_layout=1    (champion path: dot4 GEMV <=8, GEMM >=256)
#   C dot4+mgk   B + megakernel MLP           (rail baked in 1.35; hook files applied via POST_COPY)
#   D dot4+mgkg  C + megakernel GDN           (both megakernel ops)
#
# Per arm: boot+gate -> decode ladder (C1/C8/C16, warmups per rung) -> PP sweep (2k..256k) -> teardown.
set -u
IMG=${IMG:-v31-dflash:1.35}   # override to bench a different image, e.g. IMG=v31-dflash:car
CHAMP=/srv/patch-stage/bench/champ_ladder.sh
OUTBASE=/srv/patch-stage/bench135
WT=/srv/patch-stage/v031-merge-recon/wt
SP=/usr/local/lib/python3.12/dist-packages/vllm
ARM=${1:?usage: arms_135.sh <A|B|C|D|K>}
source /tmp/bench_lock.sh
bench_acquire "arms135 $ARM"
PORT=${PORT:-8810}
MAXLEN=${MAXLEN:-262144}
UTIL=${UTIL:-0.92}
SEQS=${SEQS:-16}
BATCH=${BATCH:-4095}
OUT="$OUTBASE/${ARM}_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/arm.log"; }

# ---- per-arm flags ---------------------------------------------------------
case "$ARM" in
  A|S) EXTRA_ENV="-e VLLM_GFX906_DOT4=0 -e VLLM_GFX906_SINGLE_LAYOUT=0" ; POST_COPY="" ;;
  B|E) EXTRA_ENV="" ; POST_COPY="" ;;   # E = same dot4 path, used when benching an arbitrary IMG (e.g. car)
  K) EXTRA_ENV="-e VLLM_GFX906_MGK_MLP=0"
     POST_COPY="$WT/vllm/model_executor/models/qwen2_moe.py:$SP/model_executor/models/qwen2_moe.py \
$WT/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
$WT/vllm/model_executor/models/qwen3_5.py:$SP/model_executor/models/qwen3_5.py \
$WT/vllm/model_executor/models/qwen3_next.py:$SP/model_executor/models/qwen3_next.py \
$WT/vllm/model_executor/model_loader/base_loader.py:$SP/model_executor/model_loader/base_loader.py" ;;
  G) EXTRA_ENV="-e VLLM_GFX906_MGK_MLP=0 -e VLLM_GFX906_MGK_GDN=0"
     POST_COPY="$WT/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py" ;;
  C) EXTRA_ENV="-e VLLM_GFX906_MGK_MLP=1 -e VLLM_GFX906_MGK_LIB=/usr/local/lib/libmgk_serve.so -e VLLM_GFX906_MGK_MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
     POST_COPY="$WT/vllm/model_executor/models/qwen2_moe.py:$SP/model_executor/models/qwen2_moe.py \
$WT/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
$WT/vllm/model_executor/models/qwen3_5.py:$SP/model_executor/models/qwen3_5.py \
$WT/vllm/model_executor/models/qwen3_next.py:$SP/model_executor/models/qwen3_next.py \
$WT/vllm/model_executor/model_loader/base_loader.py:$SP/model_executor/model_loader/base_loader.py" ;;
  D) EXTRA_ENV="-e VLLM_GFX906_MGK_MLP=1 -e VLLM_GFX906_MGK_GDN=1 -e VLLM_GFX906_MGK_LIB=/usr/local/lib/libmgk_serve.so -e VLLM_GFX906_MGK_MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
     POST_COPY="$WT/vllm/model_executor/models/qwen2_moe.py:$SP/model_executor/models/qwen2_moe.py \
$WT/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py \
$WT/vllm/model_executor/models/qwen3_5.py:$SP/model_executor/models/qwen3_5.py \
$WT/vllm/model_executor/models/qwen3_next.py:$SP/model_executor/models/qwen3_next.py \
$WT/vllm/model_executor/model_loader/base_loader.py:$SP/model_executor/model_loader/base_loader.py" ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

COMMON=(IMAGE="$IMG" BATCH="$BATCH" UTIL="$UTIL" SEQS="$SEQS" MAXLEN="$MAXLEN" PORT="$PORT" OUT="$OUT"
        MODEL_PATH=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR
        DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR NS=7
        EXTRA_ENV="$EXTRA_ENV" POST_COPY="$POST_COPY" PREFIX=1)

say "ARM $ARM on $IMG  (BATCH=$BATCH UTIL=$UTIL SEQS=$SEQS MAXLEN=$MAXLEN)"
say "EXTRA_ENV: $EXTRA_ENV"
[ -n "$POST_COPY" ] && say "POST_COPY: $(echo "$POST_COPY" | grep -c ':') files"

# ---- 1. boot + gate (container kept) ---------------------------------------
if ! env "${COMMON[@]}" GATE=1 BOOT_ONLY=1 KEEP=1 "$CHAMP" locked "$PORT"; then
  say "ARM $ARM: BOOT/GATE FAILED — see $OUT/run.log"; exit 3
fi
say "boot OK"

# ---- 2. decode ladder (C1/C8/C16, warmups are per-rung inside the ladder) ---
env "${COMMON[@]}" SKIP_BOOT=1 KEEP=1 "$CHAMP" locked "$PORT"
say "decode done"

# ---- 3. PP sweep at 27B-legal contexts -------------------------------------
CTX_MODEL=locked python3 /srv/fresh-bench/ctx_sweep.py --port "$PORT" \
  --ctxs 2048,8192,32768,131072,262144 --out "$OUT/pp.json" >> "$OUT/arm.log" 2>&1
say "pp done"

# ---- 4. teardown + summary -------------------------------------------------
docker rm -f locked-ctr >/dev/null 2>&1
{
  echo "ARM $ARM  $(date -u +%FT%TZ)"
  grep -E "^C1:|^C8:|^C16:" "$OUT/run.log" 2>/dev/null | tail -6
  python3 - "$OUT/pp.json" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    rows=d if isinstance(d,list) else d.get("rows",[])
    for r in rows:
        ctx=r.get("ctx") or r.get("context") or r.get("prompt_tokens")
        pp=r.get("pp") or r.get("prefill_tok_s") or r.get("ttft")
        print(f"PP ctx={ctx} -> {pp}")
except Exception as e:
    print("pp.json unreadable:", e)
PY
} | tee -a "$OUT/summary.txt"
say "ARM $ARM COMPLETE -> $OUT"
