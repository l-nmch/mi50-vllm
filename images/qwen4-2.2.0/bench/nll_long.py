"""Long-context checks against the local server: NLL of natural text by position band and needle recall.
usage: nll_long.py TAG [NLL_TOKENS]  (TAG is put in the first line so that two runs do not share the prefix cache)"""
import glob, json, random, statistics, sys, time, urllib.request
URL = "http://localhost:8000/v1/completions"
TAG = sys.argv[1]
NLLTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
files = sorted(glob.glob("/usr/share/cmake-3.28/Help/manual/*.rst") + glob.glob("/usr/share/cmake-3.28/Help/command/*.rst"))
text = "\n\n".join(open(f, errors="ignore").read() for f in files)
def post(body, timeout=3600):
    req = urllib.request.Request(URL, json.dumps({"model": "Qwen/Qwen4-35B-A3B", **body}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
# --- NLL by band
chars = int(NLLTOK * 4.3)
prompt = f"Run {TAG}\n\n" + text[:chars]
t = time.time()
r = post({"prompt": prompt, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1, "return_token_ids": True})
c = r["choices"][0]
ids, pl = c["prompt_token_ids"], c["prompt_logprobs"]
lps = [None] + [pl[i][str(ids[i])]["logprob"] for i in range(1, len(ids))]
print(f"NLL tag={TAG} tokens={len(ids)} time={time.time()-t:.0f}s", flush=True)
edges = [(1, 2000), (2000, 8000), (8000, 16000), (16000, 32000), (32000, 48000), (48000, 60000)]
for a, b in edges:
    seg = lps[a:min(b, len(lps))]
    if len(seg) > 100:
        print(f"  NLL band {a:5d}-{b:5d}: mean logprob {statistics.mean(seg):.4f} over {len(seg)} tokens", flush=True)
print(f"  NLL all: {statistics.mean(lps[1:]):.4f}", flush=True)
# --- needle recall
colors = ["blue", "red", "green", "yellow", "purple", "orange", "white", "black"]
def needle(total_chars, depth, seed):
    rnd = random.Random(seed)
    code = str(rnd.randint(100000, 999999)); color = colors[seed % len(colors)]
    start = rnd.randint(0, max(0, len(text) - total_chars))
    doc = text[start:start + total_chars]
    cut = doc.rfind("\n", 0, int(len(doc) * depth))
    fact = f"\n\nNote for the logistics team: the access code for the {color} warehouse is {code}.\n\n"
    full = f"Run {TAG}\n\n" + doc[:cut] + fact + doc[cut:] + f"\n\nQuestion: What is the access code for the {color} warehouse? Answer with the number only.\nAnswer:"
    out = post({"prompt": full, "max_tokens": 12, "temperature": 0}, 3600)
    return code, out["choices"][0]["text"], out["usage"]["prompt_tokens"]
ok = tot = 0
for total_tok in (30000, 55000):
    for k, depth in enumerate((0.05, 0.25, 0.5, 0.75, 0.95)):
        code, got, n = needle(int(total_tok * 4.3), depth, 100 * total_tok // 1000 + k)
        good = code in got; ok += good; tot += 1
        print(f"  NEEDLE {n:6d} tok depth {depth:.0%}: expected {code} got {got.strip()[:20]!r} {'OK' if good else 'FAIL'}", flush=True)
print(f"NEEDLE total {ok}/{tot}", flush=True)
