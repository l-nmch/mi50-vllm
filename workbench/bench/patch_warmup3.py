from pathlib import Path

p = Path("/srv/patch-stage/bench/champ_ladder.sh")
s = p.read_text()

start = s.index('say "-- burn')
end = s.index('say "-- per-rung warmup')

NEW = '''say "-- burn: 8 x 2000 tok at long-context (vnext parity: prompt-repeat 32)"
RP=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog while the clock ticks steadily.']*32))")
for R in $(seq 1 8); do
  RSP=$(curl -s --max-time 3600 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \\
    -d "$(python3 -c "import json,sys; print(json.dumps({'model':'$NAME_SERVED','prompt':sys.argv[1],'max_tokens':2000,'temperature':0}))" "$RP")")
  N=$(printf '%s' "$RSP" | python3 -c "import json,sys; print(len(json.load(sys.stdin)['choices'][0]['text']))" 2>/dev/null || echo 0)
  if [ "$N" -lt 100 ]; then say "   WARMUP FAILED on $R/8 (got $N chars) — aborting"; exit 1; fi
  say "   warmup $R/8 ($N chars)"
done

'''

p.write_text(s[:start] + NEW + s[end:])
print("burn block replaced")
