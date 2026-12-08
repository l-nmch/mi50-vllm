"""Short-request latency behind long prefills. 4 long prompts at t=0, then a short prompt every 4 s.
usage: ttftmix.py LONG_TOKENS"""
import json, random, sys, threading, time, urllib.request
LONG = int(sys.argv[1]) if len(sys.argv) > 1 else 19700
URL = "http://localhost:8000/v1/completions"
words = ["alpha","river","stone","cloud","engine","paper","violet","signal","market","forest","copper","harbor","lantern","orbit","pebble","quartz"]
def text(n_tok, seed):
    r = random.Random(seed + int(time.time()))
    return " ".join(r.choice(words) + str(r.randint(0, 999)) for _ in range(int(n_tok / 3.95)))
res = {}
def req(name, prompt, n):
    t0 = time.time()
    body = {"model": "Qwen/Qwen4-35B-A3B", "prompt": prompt, "max_tokens": n, "temperature": 0, "stream": True, "ignore_eos": True}
    first = None
    for line in urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800):
        if line.startswith(b"data: {") and first is None: first = time.time() - t0
    res[name] = (first, time.time() - t0)
T0 = time.time()
ths = [threading.Thread(target=req, args=(f"long{i}", text(LONG, i), 1)) for i in range(4)]
[t.start() for t in ths]
shorts = []
for k in range(8):
    time.sleep(4)
    th = threading.Thread(target=req, args=(f"short{k}", text(200, 100 + k), 20)); th.start(); shorts.append(th)
[t.join() for t in ths + shorts]
sh = [res[f"short{k}"][0] for k in range(8)]
lg = [res[f"long{i}"][0] for i in range(4)]
print(f"MIX long={LONG}: short TTFT " + " ".join(f"{x:.1f}" for x in sh) + f" | median {sorted(sh)[4]:.1f}s max {max(sh):.1f}s")
print(f"MIX long TTFT " + " ".join(f"{x:.1f}" for x in lg) + f" | all done after {max(res[f'long{i}'][1] for i in range(4)):.0f}s, mean long TTFT {sum(lg)/4:.1f}s")
