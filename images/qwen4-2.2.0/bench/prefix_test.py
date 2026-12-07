import json, random, re, time, urllib.request
URL = "http://localhost:8000"
words = ["alpha","river","stone","cloud","engine","paper","violet","signal","market","forest","copper","harbor","lantern","orbit","pebble","quartz"]
def metric(name):
    t = urllib.request.urlopen(URL + "/metrics").read().decode()
    return sum(float(m.group(1)) for m in re.finditer(r"^" + re.escape(name) + r"(?:\{[^}]*\})? ([0-9.e+]+)$", t, re.M))
def req(prompt):
    body = {"model": "Qwen/Qwen4-35B-A3B", "prompt": prompt, "max_tokens": 1, "temperature": 0}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    return time.time() - t, r["usage"]["prompt_tokens"]
def text(n, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(words) + str(rnd.randint(0, 999)) for _ in range(n))
suffixes = ["Question one: summarize the text above in a single sentence.",
            "Question two: list the three most frequent words in the text above.",
            "Question three: what is the last word of the text above?"]
seed0 = int(time.time())
for nw in (750, 1500, 3000):
    prefix = text(nw, seed0 + nw)
    q0, h0 = metric("vllm:prefix_cache_queries_total"), metric("vllm:prefix_cache_hits_total")
    rows = []
    t, p = req(prefix + "\n" + suffixes[0]); rows.append(("cold  (new prefix)", t, p))
    for i, s in enumerate(suffixes):
        t, p = req(prefix + "\n" + s); rows.append((f"warm {i+1} (same prefix)", t, p))
    ctrl = text(nw, seed0 + nw + 99999)
    t, p = req(ctrl + "\n" + suffixes[0]); rows.append(("control (other prefix)", t, p))
    q1, h1 = metric("vllm:prefix_cache_queries_total"), metric("vllm:prefix_cache_hits_total")
    print(f"--- prefix ~{nw} words")
    for n, t, p in rows:
        print(f"  {n:24s} {p:6d} tokens  {t:6.2f} s  {p/t:6.0f} tok/s")
    print(f"  cache queries +{q1-q0:.0f} tokens, hits +{h1-h0:.0f} tokens ({(h1-h0)/max(q1-q0,1)*100:.0f} %)", flush=True)
