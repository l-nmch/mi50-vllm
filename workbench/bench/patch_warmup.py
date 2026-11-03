from pathlib import Path

p = Path("/srv/patch-stage/bench/champ_ladder.sh")
s = p.read_text()

start = s.index('say "-- C1 x3"')
end = s.index('say "-- extended')

NEW = r'''say "-- per-rung warmup: one DISCARDED run at each concurrency"
# why: CUDA graph capture is keyed on batch shape. The old burn did 8 sequential
# C1 runs, so the C8/C16 graphs captured during the first MEASURED rep -- that is
# the 159 vs 222 tok/s artefact in the 2026-10-21 C8 ladder.
warm() {
  W_C=$1; W_T=$2
  seq 1 $W_C | xargs -P $W_C -I{} sh -c "curl -s --max-time 900 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"$NAME_SERVED\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step. (w$W_T{})\",\"max_tokens\":256,\"temperature\":0}' >/dev/null 2>&1"
}
for C in 1 8 16; do say "   warmup C$C (discarded)"; warm $C w$C; done
rocm-smi --showclocks > "$OUT/clocks_warm.txt" 2>&1 || true

run_rung() {
  R_C=$1; R_N=$2
  : > "$OUT/t_$R_C.txt"
  for r in $(seq 1 $R_N); do
    S=$(date +%s.%N)
    seq 1 $R_C | xargs -P $R_C -I{} sh -c "curl -s --max-time 900 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"$NAME_SERVED\",\"prompt\":\"What is the derivative of f(x) = x^3 sin(x)? Show each step. (r$R_C-$r-{})\",\"max_tokens\":256,\"temperature\":0}' > $OUT/c${R_C}_r${r}_{}.json"
    E=$(date +%s.%N)
    python3 -c "print(f'{($E-$S):.3f}')" >> "$OUT/t_$R_C.txt"
  done
  python3 "$BENCH_DIR/stat_rung.py" "$OUT/t_$R_C.txt" "$R_C"
}

say "-- C1 x3 (median)"
run_rung 1 3
say "-- C8 x3 (median)"
run_rung 8 3
say "-- C16 x3 (median)"
run_rung 16 3
rocm-smi --showclocks > "$OUT/clocks_end.txt" 2>&1 || true

'''

p.write_text(s[:start] + NEW + s[end:])
print("rewrote measurement block; new length", len(p.read_text().splitlines()), "lines")
