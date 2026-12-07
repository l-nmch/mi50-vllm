import json, random, sys, time, threading, urllib.request, statistics
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
PW = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
URL = "http://localhost:8000/v1/completions"
words = ["alpha","river","stone","cloud","engine","paper","violet","signal","market","forest","copper","harbor","lantern","orbit","pebble","quartz"]
def post(body, stream=False):
    return urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
stamps = [[] for _ in range(NS)]
def stream(i):
    body = {"model": "Qwen/Qwen4-35B-A3B", "prompt": f"Write a very long story about number {i} and its adventures.", "max_tokens": 900, "min_tokens": 900, "temperature": 0, "stream": True}
    r = post(body)
    for line in r:
        if line.startswith(b"data: {"):
            stamps[i].append(time.time())
ths = [threading.Thread(target=stream, args=(i,)) for i in range(NS)]
t0 = time.time()
for t in ths: t.start()
time.sleep(10)
random.seed(int(time.time()))
text = " ".join(random.choice(words) + str(random.randint(0, 999)) for _ in range(PW))
ps = time.time()
r = json.load(post({"model": "Qwen/Qwen4-35B-A3B", "prompt": text, "max_tokens": 1, "temperature": 0}))
pe = time.time()
for t in ths: t.join()
ptok = r["usage"]["prompt_tokens"]
def window(a, b):
    n = 0; gaps = []
    for s in stamps:
        w = [x for x in s if a <= x <= b]
        n += len(w)
        prev = [x for x in s if x < a]
        seq = ([prev[-1]] if prev else []) + w + ([x for x in s if x > b][:1])
        gaps += [seq[k+1] - seq[k] for k in range(len(seq) - 1)]
    return n / (b - a), max(gaps), statistics.quantiles(gaps, n=100)[98] if len(gaps) > 100 else max(gaps)
base = window(ps - 8, ps - 1)
dur = window(ps, pe)
print(f"PREFILL {ptok} tok in {pe-ps:.1f}s = {ptok/(pe-ps):.0f} tok/s")
print(f"BASELINE (8 s before) {base[0]:.0f} tok/s total, max gap {base[1]*1000:.0f} ms, p99 gap {base[2]*1000:.0f} ms")
print(f"DURING PREFILL        {dur[0]:.0f} tok/s total, max gap {dur[1]*1000:.0f} ms, p99 gap {dur[2]*1000:.0f} ms")
