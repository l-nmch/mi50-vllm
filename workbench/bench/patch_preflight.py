from pathlib import Path

p = Path("/srv/patch-stage/bench/run_locked.sh")
s = p.read_text()

old = ('used=$(rocm-smi --showmeminfo vram 2>/dev/null | grep Used | awk \'{print $NF}\' | sort -n | tail -1)\n'
       '[ "${used:-0}" -lt 100000000 ] || { echo "PREFLIGHT FAIL: GPU busy (${used} B) — kill the container first"; exit 9; }')

new = '''# teardown is asynchronous: a container removed a second ago still reports its VRAM.
# wait for release instead of failing on a transient reading.
for try in $(seq 1 30); do
  used=$(rocm-smi --showmeminfo vram 2>/dev/null | grep Used | awk '{print $NF}' | sort -n | tail -1)
  [ "${used:-0}" -lt 100000000 ] && break
  [ "$try" = 30 ] && { echo "PREFLIGHT FAIL: GPU still busy after 150s (${used} B) — kill the container first"; exit 9; }
  echo "   preflight: ${used} B in use, waiting for release ($try/30)"
  sleep 5
done'''

assert old in s, "preflight block not found verbatim"
p.write_text(s.replace(old, new, 1))
print("preflight now waits for VRAM release")
