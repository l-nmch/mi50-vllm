#!/bin/bash
# disagg/setup.sh --check — verify this host can run the disagg stack, WITHOUT booting it.
#
# Every line is a fact about the machine, not an opinion. An agent that says "setup is
# done" can point at this output; a user can paste it into a bug report.
#
#   ./setup.sh --check                  # check the default profile (env/w4a8.env)
#   ./setup.sh --check env/w8a8.env     # check a specific profile
#
# Exit 0 = all required checks pass. Non-zero = at least one FAIL.
# WARNs are advisory: the stack runs, with a documented limitation.
set -uo pipefail

cd "$(dirname "$0")" || exit 2
ENVF=${1:-env/w4a8.env}
case "$ENVF" in --check) ENVF=env/w4a8.env ;; esac
if [ ! -f "$ENVF" ] && [ -f "$(dirname "$0")/$ENVF" ]; then ENVF="$(dirname "$0")/$ENVF"; fi

FAIL=0; WARN=0
ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; WARN=$((WARN+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAIL=$((FAIL+1)); }
sec()  { printf '\n== %s\n' "$*"; }

sec "profile"
if [ -f "$ENVF" ]; then
  ok "env file: $ENVF"
else
  # A fresh clone ships templates, not a configured profile. Everything below
  # depends on this file, so naming the one action beats five cascading FAILs.
  bad "env file not found: $ENVF"
  printf '\n  This tree ships templates, not a configured profile. One step fixes it:\n\n'
  printf '      cp "%s.example" "%s"\n' "$ENVF" "$ENVF"
  printf '      %s "%s"      # set MODELS_DIR, CACHE_DIR, LOGS_DIR for this machine\n\n' "${EDITOR:-vi}" "$ENVF"
  printf '  Checks below this point need that file, so they were skipped.\n'
  exit 1
fi
# shellcheck disable=SC1090
set -a; . "$ENVF" 2>/dev/null; set +a
ok "DISAGG_IMAGE=${DISAGG_IMAGE:-<unset>}"
ok "MODEL=${MODEL:-<unset>}"

sec "GPUs (gfx906 / MI50-MI60)"
if [ -e /dev/kfd ]; then ok "/dev/kfd present"; else bad "/dev/kfd missing (no amdgpu / ROCm driver)"; fi
NDRI=$(ls /dev/dri/renderD* 2>/dev/null | wc -l)
if [ "$NDRI" -ge 4 ]; then ok "$NDRI render nodes"; else warn "$NDRI render nodes (expected 4)"; fi
if command -v rocm-smi >/dev/null 2>&1; then
  N=$(rocm-smi --showproductname 2>/dev/null | grep -c "MI50\|MI60")
  if [ "$N" -ge 4 ]; then ok "$N MI50/MI60 cards"; elif [ "$N" -ge 1 ]; then warn "$N MI50/MI60 cards (the split wants 4)"; else bad "no MI50/MI60 cards detected"; fi
else
  warn "rocm-smi not found — cannot verify card models"
fi
if id -nG 2>/dev/null | tr ' ' '\n' | grep -qx video; then ok "user in group video"; else warn "user not in group video (add it, or set VIDEO_GID)"; fi

sec "image"
if command -v docker >/dev/null 2>&1; then ok "docker present"; else bad "docker not found"; fi
IMG=${DISAGG_IMAGE:-}
if [ -n "$IMG" ] && docker image inspect "$IMG" >/dev/null 2>&1; then
  ok "image present: $IMG"
  for b in mooncake_master mooncake_client; do
    if docker run --rm --entrypoint sh "$IMG" -c "command -v $b >/dev/null" >/dev/null 2>&1; then
      ok "  $b in image (one-image store tier)"
    else
      bad "  $b missing from image — the store tier cannot start"
    fi
  done
  for so in w4a8_lanecol dot4_serve w4a8_pg; do
    if docker run --rm --entrypoint sh "$IMG" -c "test -s /usr/local/lib/$so.so" >/dev/null 2>&1; then
      ok "  /usr/local/lib/$so.so"
    else
      bad "  /usr/local/lib/$so.so missing (build with Dockerfile.kernels)"
    fi
  done
  # The decisive question is WHICH loader the engine imports, not whether copies exist.
  # A stale copy under /opt/gfx906-overlays is dead weight unless something puts that dir
  # on sys.path; site-packages is what actually wins here (verified on a live engine).
  # Do NOT import vllm here: it queries the device at import time and cannot run in a
  # GPU-less `docker run` (the same trap boot_gate.sh documents). Ask the two questions
  # directly instead — is /opt on sys.path, and does the site-packages file carry Mact.
  LC=$(docker run --rm --entrypoint sh "$IMG" -c '
      A=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mixed_precision/w4a8_lanecol.py
      if [ ! -f "$A" ]; then echo "missing"; exit 0; fi
      ONPATH=$(python3 -c "import sys;print(int(bool([p for p in sys.path if \"gfx906-overlays\" in p])))" 2>/dev/null || echo "?")
      echo "site $(grep -c Mact "$A") optpath $ONPATH"' 2>/dev/null)
  case "$LC" in
    missing)          bad "  W4A8 loader absent from site-packages" ;;
    *"site 0"*)       bad "  site-packages loader has no Mact — pre-fix copy, writes past out[]" ;;
    *"optpath 1"*)    bad "  /opt/gfx906-overlays is ON sys.path and wins — that copy must be fixed too" ;;
    *"site "*)        ok "  site-packages loader has Mact; /opt overlay is off sys.path (${LC#site })" ;;
    *)                warn "  could not determine the W4A8 loader state" ;;
  esac
  if docker run --rm --entrypoint sh "$IMG" -c '
        A=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/kernels/linear/mixed_precision/w4a8_lanecol.py
        B=/opt/gfx906-overlays/w4a8_lanecol.py
        [ -f "$B" ] && ! cmp -s "$A" "$B"' >/dev/null 2>&1; then
    warn "  /opt/gfx906-overlays holds a DIFFERENT loader (harmless while it is off sys.path; rebuild with Dockerfile.kernels to remove it)"
  fi
else
  bad "image not present: ${IMG:-<DISAGG_IMAGE unset>}"
fi

sec "model weights"
if [ -n "${MODEL:-}" ] && [ -d "${MODELS_DIR:-/models}" ]; then
  REL=${MODEL#/models/}
  if [ -d "${MODELS_DIR:-/models}/$REL" ]; then ok "weights: ${MODELS_DIR:-/models}/$REL"; else bad "weights missing: ${MODELS_DIR:-/models}/$REL"; fi
else
  bad "MODELS_DIR missing: ${MODELS_DIR:-/models}"
fi

sec "serving layer"
for f in compose.yml split_supervisor.sh mooncake_connector_proxy.py boot_gate.sh warmup.sh mooncake_disagg.json; do
  if [ -f "$f" ]; then ok "$f"; else bad "$f missing from disagg/"; fi
done
# ---- kernel symbol gate ------------------------------------------------------
# Do not report READY for an image whose kernel cannot satisfy its loader. The loader
# getattr()s these three WITHOUT a guard, so a missing symbol kills the engine during
# warmup instead of failing here. rows8 is optional (guarded) and is not checked.
sec "Kernel symbols"
KSO="/usr/local/lib/w4a8_lanecol.so"
if docker run --rm --entrypoint sh "$IMG" -c "test -f $KSO" >/dev/null 2>&1; then
  SYMS=$(docker run --rm --entrypoint sh "$IMG" -c "nm -D --defined-only $KSO 2>/dev/null" 2>/dev/null)
  miss=""
  for sym in w4a8_perm_rowsum w4a8_act_quant_rsg w4a8_gemv_1_fq; do
    printf '%s' "$SYMS" | grep -q "$sym" || miss="$miss $sym"
  done
  if [ -n "$miss" ]; then
    bad "kernel is missing symbol(s) the loader calls without a guard:$miss (engine would die in warmup)"
  else
    ok "kernel exports the symbols the loader calls (rows8 optional, guarded)"
  fi
else
  bad "no $KSO in the image"
fi

# A DOCUMENTATION mention is fine ("this does not talk to llama-dev"); what must not exist
# is a reference in executable lines. Strip comments and heredocs before matching.
LEAK=$(cat compose.yml split_supervisor.sh boot_gate.sh warmup.sh env/*.env.example 2>/dev/null \
       | grep -vE '^[[:space:]]*#' \
       | grep -cE 'llama-?dev|llama_?swap|:8443' || true)
if [ "${LEAK:-0}" -gt 0 ]; then
  bad "$LEAK executable reference(s) to llama-dev / llama-swap / :8443 in the serving path"
else
  ok "no llama-dev dependency in the serving path (standalone; comments excluded)"
fi
if docker compose --env-file "$ENVF" -f compose.yml config -q >/dev/null 2>&1; then
  ok "compose validates with $ENVF"
else
  bad "compose does not validate with $ENVF"
fi

sec "host state"
for p in "${CACHE_DIR:-./cache}" "${LOGS_DIR:-./logs}"; do
  mkdir -p "$p" 2>/dev/null
  if [ -w "$p" ]; then ok "$p writable"; else bad "$p not writable"; fi
done
for s in p d; do mkdir -p "${CACHE_DIR:-./cache}/$s" 2>/dev/null && ok "  ${CACHE_DIR:-./cache}/$s" || bad "  cannot create ${CACHE_DIR:-./cache}/$s"; done
if [ -d "${SATA_DIR:-/mnt/lmcache_sata}" ]; then
  ok "SATA tier: ${SATA_DIR:-/mnt/lmcache_sata} ($(df -h "${SATA_DIR:-/mnt/lmcache_sata}" 2>/dev/null | awk 'NR==2{print $4" free"}'))"
else
  warn "SATA tier absent: ${SATA_DIR:-/mnt/lmcache_sata} — the L2 disk cache will be unavailable"
fi
for port in 8500 8100 8101 50051 50052 9003; do
  if ss -ltn 2>/dev/null | grep -q ":$port "; then warn "port $port already listening (is the stack already up?)"; else ok "port $port free"; fi
done
HP=$(nproc 2>/dev/null || echo 0)
if [ "$HP" -ge 16 ]; then ok "$HP host CPUs"; else warn "$HP host CPUs (this config assumes a dual-socket box for the cpusets)"; fi

sec "result"
printf '  %d FAIL · %d WARN\n' "$FAIL" "$WARN"
if [ "$FAIL" -eq 0 ]; then
  echo "  READY — next: docker compose --env-file $ENVF up -d"
  exit 0
fi
echo "  NOT READY — fix the FAILs above before booting."
exit 1
