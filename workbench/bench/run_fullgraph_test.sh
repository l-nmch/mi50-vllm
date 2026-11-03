#!/usr/bin/env bash
# run_fullgraph_test.sh -- one-shot A/B: FULL cudagraph + PLE prefetch disabled, vs the PIECEWISE baseline.
#
# Hypothesis (from claude's reply): earlier spec-off numbers were 42.5 ms FULL vs 62 ms PIECEWISE, i.e. ~20 ms of
# inter-piece overhead. Blocker was the PLE device->host sync (ids.tolist() in prefetch_rows). PLE_NO_PREFETCH=1 skips it.
#
# Counter-risk, stated up front: prefetch measured 10 us/row vs 94 us/row without it. If PLE is a large share of the
# step, FULL may lose more than it gains. So this measures, it does not assume.
#
# Exit states: READY + reps (good), or NO_HEALTH with the capture error extracted (also an answer).
set -u
R=/srv/patch-stage/bench/results/$(date -u +%Y%m%d_%H%M%S)_FULLGRAPH
mkdir -p "$R"
cp /srv/patch-stage/boot_fullgraph.sh "$R/cmd.txt"
{
  echo "mode=FULL cudagraph + PLE_NO_PREFETCH=1"
  echo "baseline_ref=90.6 ms (PIECEWISE, prefetch on)"
  echo "trade=no PLE prefetch (10 us/row with vs 94 without)"
  echo "clocks=$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null)"
} > "$R/env.txt"

docker rm -f Qwen-27B flashnext >/dev/null 2>&1
sleep 6
PLE_MEMS=0,1 setsid nohup bash /srv/patch-stage/boot_fullgraph.sh Qwen-27B 8500 > "$R/boot.out" 2>&1 &

sleep 45
H=""
for i in $(seq 1 220); do
  H=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8500/health)
  [ "$H" = "200" ] && { echo "READY-$((i*5+45))s"; break; }
  sleep 5
done
echo "health=$H" | tee -a "$R/env.txt"

# capture-mode evidence, either way
grep -iE "cudagraph|graph capture|piecewise|full" "$R/boot.out" | tail -15 > "$R/graph_mode.txt" 2>&1 || true
echo "--- graph mode lines ---"; cat "$R/graph_mode.txt"

if [ "$H" = "200" ]; then
  python3 -u /srv/patch-stage/bench/probe_stream.py FULLGRAPH --reps 8 2>&1 | tail -9 | tee "$R/README.md"
else
  echo "NO_HEALTH -- capture failed or hung. Last lines:" | tee "$R/README.md"
  tail -40 "$R/boot.out" | tee -a "$R/README.md"
fi
echo "R=$R"
