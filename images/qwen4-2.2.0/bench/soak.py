"""Soak test: closed-loop clients with mixed prompt sizes, shared prefixes, random output lengths.
usage: soak.py MINUTES CLIENTS"""
import json, random, statistics, sys, threading, time, urllib.request
MIN, NC = float(sys.argv[1]), int(sys.argv[2])
URL = "http://localhost:8000/v1/completions"
words = ["alpha","river","stone","cloud","engine","paper","violet","signal","market","forest","copper","harbor","lantern","orbit","pebble","quartz"]
rnd = random.Random(42)
def text(n_tok, r):  # about 3.95 tokens per word (measured on this tokenizer)
    return " ".join(r.choice(words) + str(r.randint(0, 999)) for _ in range(int(n_tok / 3.95)))
prefixes = [text(t, rnd) for t in (3000, 6000, 9000, 12000, 20000)]
sizes = [(200, .45), (2000, .25), (8000, .15), (20000, .10), (60000, .05)]
stop = time.time() + MIN * 60
lock = threading.Lock()
rows = []   # (size, ttft, total, ntok, err)
def pick(r):
    x, acc = r.random(), 0
    for s, p in sizes:
        acc += p
        if x <= acc: return s
    return sizes[0][0]
def client(cid):
    r = random.Random(1000 + cid)
    while time.time() < stop:
        size = pick(r); n = r.randint(30, 400)
        if r.random() < 0.3:
            body_text = r.choice(prefixes) + " " + text(150, r) + " Summarize."; size = -size  # shared prefix: negative tag
        else:
            body_text = text(size, r) + " Continue the story."
        body = {"model": "Qwen/Qwen4-35B-A3B", "prompt": body_text, "max_tokens": n, "temperature": 0.7, "stream": True, "ignore_eos": True}
        t0 = time.time(); ttft = None; ntok = 0; err = ""
        try:
            resp = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
            for line in resp:
                if line.startswith(b"data: {"):
                    if ttft is None: ttft = time.time() - t0
                    ntok += 1
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:60]}"
        with lock: rows.append((size, ttft, time.time() - t0, ntok, err))
ths = [threading.Thread(target=client, args=(i,)) for i in range(NC)]
t0 = time.time(); [t.start() for t in ths]; [t.join() for t in ths]
el = time.time() - t0
print(f"SOAK {MIN} min, {NC} clients: {len(rows)} requests, errors {sum(1 for r in rows if r[4])}, wall {el:.0f}s")
for key in sorted(set(r[0] for r in rows), key=lambda k: (abs(k), k)):
    sub = [r for r in rows if r[0] == key]
    tt = sorted(r[1] for r in sub if r[1] is not None)
    if not tt: print(f"  size {key:>7}: n={len(sub)} no ttft"); continue
    p = lambda q: tt[min(len(tt) - 1, int(q * len(tt)))]
    print(f"  size {key:>7}{' (shared prefix)' if key < 0 else ''}: n={len(sub):3d} ttft p50 {p(.5):6.2f}s p90 {p(.9):6.2f}s max {tt[-1]:6.2f}s, errors {sum(1 for r in sub if r[4])}")
errs = [r[4] for r in rows if r[4]]
print("  first errors:", errs[:3])
print(f"  generated tokens {sum(r[3] for r in rows)} => {sum(r[3] for r in rows)/el:.0f} tok/s average")
