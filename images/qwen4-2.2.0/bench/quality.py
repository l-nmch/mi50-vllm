"""Decode correctness: score generated text again through the prefill path and compare logprobs."""
import json
import sys
import threading
import urllib.request

URL = "http://localhost:8000/v1/completions"
PROMPTS = [
    "Explique en détail comment fonctionne un moteur à réaction :",
    "The history of the Roman Empire begins",
    "def quicksort(array):\n    \"\"\"Sort a list.\"\"\"\n",
    "En 1969, les astronautes",
]


def post(body):
    req = urllib.request.Request(URL, json.dumps({"model": "Qwen/Qwen4-35B-A3B", **body}).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def generate(i, prompt, n, out):
    r = post({"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 1, "return_token_ids": True})
    c = r["choices"][0]
    out[i] = (c["prompt_token_ids"], c["token_ids"], c["logprobs"]["token_logprobs"], c["text"])


def check(level, n=80):
    out = [None] * level
    prompts = [PROMPTS[i % len(PROMPTS)] + (f" ({i})" if i >= len(PROMPTS) else "") for i in range(level)]
    ts = [threading.Thread(target=generate, args=(i, prompts[i], n, out)) for i in range(level)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    gaps, firsts = [], 0
    for i in range(min(level, len(PROMPTS))):
        ptok, gtok, lp, _ = out[i]
        r = post({"prompt": ptok + gtok, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1,
                  "return_token_ids": True})
        scored = r["choices"][0]["prompt_logprobs"]
        for j, tok in enumerate(gtok):
            entry = scored[len(ptok) + j]
            value = entry[str(tok)]["logprob"]
            gaps.append(abs(value - lp[j]))
    gaps.sort()
    mean = sum(gaps) / len(gaps)
    bad = sum(g > 0.5 for g in gaps)
    ok = mean < 0.15 and bad <= len(gaps) * 0.03
    print(f"QUALITY c={level:3d} {'OK ' if ok else 'BAD'} decode-vs-prefill gap mean {mean:.3f} p99 {gaps[int(len(gaps) * .99)]:.2f} "
          f"max {gaps[-1]:.2f} nat, >0.5: {bad}/{len(gaps)} | {out[0][3][:90]!r}", flush=True)


for level in [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else "1,32".split(","))]:
    check(level)
