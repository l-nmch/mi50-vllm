"""Prefill throughput versus the number of concurrent prompts of N words each (about 3.95 tokens per word with this tokenizer).
usage: conc.py N_PROMPTS WORDS SEED_BASE"""
import json, random, sys, threading, time, urllib.request
N, W, SB = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
words = ["alpha","river","stone","cloud","engine","paper","violet","signal","market","forest","copper","harbor","lantern","orbit","pebble","quartz"]
fin = []
def one(i):
    r = random.Random(SB + i)
    text = " ".join(r.choice(words) + str(r.randint(0, 999)) for _ in range(W))
    body = {"model": "Qwen/Qwen4-35B-A3B", "prompt": text, "max_tokens": 1, "temperature": 0}
    out = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8000/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    fin.append((time.time() - t0, out["usage"]["prompt_tokens"]))
t0 = time.time()
ts = [threading.Thread(target=one, args=(i,)) for i in range(N)]
[t.start() for t in ts]; [t.join() for t in ts]
tot = sum(p for _, p in fin); el = time.time() - t0
print(f"CONC n={N} words={W}: {tot} tokens in {el:.1f}s = {tot/el:.0f} tok/s; finish times " + " ".join(f"{t:.0f}" for t, _ in sorted(fin)))
