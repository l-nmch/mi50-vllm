#!/bin/bash
# ab.sh <boot-script> <tag> [reps] -- one-command A/B arm for the Qwen-27B MI50 box.
#
# Does: teardown -> boot -> wait health -> coherence -> N reps (step/MAL/tok/s) -> TTFT probe -> c4 spot-check
#       -> writes cmd.txt, env.txt, run.log, README.md -> prints a verdict against the recorded baseline.
#
# Why this exists: every manual arm tonight cost ~7 min plus hand-typed steps, and the failure modes were all
# operational (missing `docker rm` => name collision => fake "health 000"; $RANDOM port overflow; ssh dropping on long
# foreground docker runs; a queue script killing the server it was waiting for). All of that is handled here once.
#
# Baseline for the gate: ~95 ms median step (two 8-rep runs: 92.4 and 96.5). MAL reference 2.5-3.5.
set -uo pipefail

BOOT=${1:?usage: ab.sh <boot-script> <tag> [reps]}
TAG=${2:?usage: ab.sh <boot-script> <tag> [reps]}
REPS=${3:-8}
PORT=8500
MODEL=Qwen-27B
NAME=Qwen-27B
BASE_MS=90.6
RESULTS=/srv/patch-stage/bench/results
R=$RESULTS/$(date -u +%Y%m%d_%H%M%S)_$TAG
mkdir -p "$R"

echo "== [$TAG] results dir: $R"
cp "$BOOT" "$R/cmd.txt"
env | grep -E '^VLLM|^NCCL|^RCCL|^PLE_|^HSA' | sort > "$R/env.txt"

cleanup() { docker rm -f "$NAME" flashnext >/dev/null 2>&1; }
boot() {
  cleanup; sleep 6
  PLE_MEMS=${PLE_MEMS:-0,1} setsid nohup bash "$BOOT" "$NAME" "$PORT" > "$R/boot.out" 2>&1 &
}

wait_health() {   # $1 = max seconds
  local deadline=$(( $(date +%s) + ${1:-900} ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" = "200" ] && return 0
    sleep 5
  done
  return 1
}

# --- TTFT: one 10k-token prompt, 1 output token. Prefill cost is invisible to ordinary step-time benches. ---
ttft() {
  python3 - "$PORT" "$MODEL" <<'PY'
import json, sys, time, urllib.request
port, model = sys.argv[1], sys.argv[2]
prompt = ("You are a meticulous engineer. Explain, step by step and in detail, how a modern diesel engine works: "
          "air intake, turbocharging, fuel injection, combustion, exhaust, and emissions control. ") * 220
body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    json.load(r)
print(f"TTFT {time.time()-t0:.2f}s ({len(prompt)//4} approx prompt tokens)")
PY
}

boot
if ! wait_health 1800; then
  echo "BOOT-FAIL: no health 200 in 900 s" | tee -a "$R/README.md"
  tail -20 "$R/boot.out" 2>/dev/null | cut -c1-180 | tee -a "$R/README.md"
  exit 1
fi
echo "READY"

# run.log MUST come from docker logs: the launcher redirects container output itself, so an outer redirect captures nothing.
docker logs "$NAME" > "$R/run.log" 2>&1
LINES=$(wc -l < "$R/run.log")
echo "log_lines=$LINES"
if [ "$LINES" -lt 100 ] || ! grep -q "Initializing a V1 LLM engine" "$R/run.log"; then
  echo "LOG-UNUSABLE: refusing to measure (this is the bug that produced a fake 'MTP is off' conclusion)" | tee -a "$R/README.md"
  exit 1
fi
grep -oE "speculative_config=SpeculativeConfig\(method=.[a-z]+." "$R/run.log" | head -1 | tee -a "$R/README.md"
grep -m1 "all-reduce backends" "$R/run.log" | cut -c1-160 | tee -a "$R/README.md"

# coherence at T0 -- a fast arm that cannot speak is worthless
COH=$(curl -s -m 180 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":24,\"temperature\":0}" \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"][:80].replace("\n"," "))' 2>/dev/null)
echo "coherence: ${COH:-<no response>}" | tee -a "$R/README.md"

ttft | tee -a "$R/README.md"

echo "== $REPS reps" | tee -a "$R/README.md"
python3 -u /tmp/probe.py "$TAG" --reps "$REPS" 2>&1 | tail -"$REPS" | tee -a "$R/README.md"

# c4 spot-check: protects aggregate throughput from a c1-only win
if [ -x /srv/patch-stage/bench/bench_c.py ] || [ -f /srv/patch-stage/bench/bench_c.py ]; then
  python3 -u /srv/patch-stage/bench/bench_c.py 4 1 256 2>&1 | tail -2 | tee -a "$R/README.md"
fi

grep -cE "HSA_STATUS_ERROR" "$R/run.log" | sed 's/^/faults=/' | tee -a "$R/README.md"

# --- verdict, using the adoption gate: >=2% better step AND MAL within +/-10% of 2.8 ---
python3 - "$R/README.md" "$BASE_MS" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
base = float(sys.argv[2])
steps = [float(m) for m in re.findall(r"step=([0-9.]+)ms", text)]
mals  = [float(m) for m in re.findall(r"MAL=([0-9.]+)", text)]
if not steps:
    print("VERDICT: no measurements"); raise SystemExit
steps.sort(); mals.sort()
med = steps[len(steps)//2]
med_mal = mals[len(mals)//2] if mals else 0.0
delta = 100 * (med - base) / base
ok_step = delta <= -2.0
ok_mal = 2.19 <= med_mal <= 2.67      # 2.43 +/-10%, streaming-probe scale
print(f"SUMMARY median_step={med:.1f}ms baseline={base:.1f}ms delta={delta:+.1f}% median_MAL={med_mal:.2f}")
print(f"VERDICT: {'ADOPT' if (ok_step and ok_mal) else 'REJECT'} "
      f"(step_ok={ok_step} mal_ok={ok_mal})")
PY

echo "== done: $R"
