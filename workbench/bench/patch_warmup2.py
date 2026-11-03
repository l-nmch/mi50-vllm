from pathlib import Path

p = Path("/srv/patch-stage/bench/champ_ladder.sh")
s = p.read_text()

target = 'say "-- extended sections (EXT=0 to skip)"'
if 'if [ "${EXT:-1}" = "1" ]; then' not in s:
    s = s.replace(target, 'if [ "${EXT:-1}" = "1" ]; then\n' + target, 1)

s = s.replace('python3 "$BENCH_DIR/stat_rung.py"',
              'python3 "$(dirname "$0")/stat_rung.py"', 1)

p.write_text(s)
print("fixed:", 'EXT guard' , 'if [ "${EXT:-1}" = "1" ]; then' in s)
