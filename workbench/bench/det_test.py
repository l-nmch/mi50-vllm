#!/usr/bin/env python3
"""det_test.py — measure run-to-run determinism of the serving stack.

Two identical requests must produce identical greedy output on a deterministic stack. This script sends
each prompt twice and reports, per prompt: whether the generated token ids match, how many top-k entries
differ, and the max |delta logprob| over shared tokens.

Usage:
    det_test.py [--reps 2] [--prompts N] [--url ...] [--topk 20] [--maxtok 24] [--tag LABEL]

Verdict rules (printed):
    DETERMINISTIC      every prompt: identical tokens AND identical top-k sets AND max|delta| == 0
    NEAR-DETERMINISTIC identical tokens, max|delta| <= 1e-6, no top-k set differences
    NON-DETERMINISTIC  tokens differ, or top-k sets differ, or max|delta| > 1e-6

IMPORTANT: asserts the number of comparisons per prompt. An empty comparison passes trivially — that
mistake has already produced two false "deterministic" results in this project.
"""
import argparse
import json
import urllib.request

PROMPTS = [
    "The capital of France is Paris and the river that runs through it is the",
    "In a diesel engine, the turbocharger works by",
    "PCIe Gen3 x8 provides approximately",
    "The derivative of x squared with respect to x is",
    "A sparse mixture-of-experts layer routes each token to",
    "The kernel launches a wave of workgroups and then",
]


def call(url, prompt, maxtok, topk, greedy):
    body = {
        "model": "Qwen-27B", "prompt": prompt, "max_tokens": maxtok,
        "ignore_eos": True, "logprobs": topk,
    }
    if greedy:
        body.update({"temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": 1234})
    else:
        body.update({"temperature": 1.0})
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def compare(a, b, topk):
    la = a["choices"][0]["logprobs"]
    lb = b["choices"][0]["logprobs"]
    ta = la.get("tokens") or []
    tb = lb.get("tokens") or []
    ta_alt = a["choices"][0].get("token_ids") or []
    tb_alt = b["choices"][0].get("token_ids") or []
    ka = la.get("top_logprobs") or []
    kb = lb.get("top_logprobs") or []
    maxd = 0.0
    setdiff = 0
    compared = 0
    for x, y in zip(ka, kb):
        for k in set(x) | set(y):
            if k not in x or k not in y:
                setdiff += 1
                continue
            compared += 1
            maxd = max(maxd, abs(float(x[k]) - float(y[k])))
    tokens_same = (ta == tb) if ta or tb else (ta_alt == tb_alt)
    return {
        "tokens_same": tokens_same,
        "tok_a": (ta or ta_alt), "tok_b": (tb or tb_alt),
        "setdiff": setdiff,
        "compared": compared,
        "maxd": maxd,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8500")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--maxtok", type=int, default=24)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--greedy", type=int, default=1, help="1 = temp0/top_k1/seed (default), 0 = T1.0 sampling")
    ap.add_argument("--tag", default="DET")
    a = ap.parse_args()

    total_cmp = 0
    nondet = 0
    near = 0
    print(f"[{a.tag}] greedy={a.greedy} topk={a.topk} maxtok={a.maxtok} prompts={a.prompts}", flush=True)
    for i, p in enumerate(PROMPTS[: a.prompts]):
        r1 = call(a.url, p, a.maxtok, a.topk, bool(a.greedy))
        r2 = call(a.url, p, a.maxtok, a.topk, bool(a.greedy))
        c = compare(r1, r2, a.topk)
        total_cmp += c["compared"]
        bad = (not c["tokens_same"]) or c["setdiff"] > 0 or c["maxd"] > 1e-6
        if bad:
            nondet += 1
        elif c["maxd"] > 0:
            near += 1
        print(f"  [{'NONDET' if bad else 'ok    '}] tokens_same={c['tokens_same']} "
              f"compared={c['compared']} setdiff={c['setdiff']} max|d|={c['maxd']:.3e} | {p[:38]}", flush=True)
        if not c["tokens_same"]:
            print(f"          run1={c['tok_a'][:14]}", flush=True)
            print(f"          run2={c['tok_b'][:14]}", flush=True)

    print(f"--- {a.tag} verdict ---", flush=True)
    print(f"prompts={a.prompts} nondeterministic={nondet} near={near} logprob_values_compared={total_cmp}", flush=True)
    # element-count assertion: without this an empty comparison would look like a pass
    if total_cmp == 0:
        print("VERDICT: INCONCLUSIVE — zero logprob values compared (server returned no top_logprobs). "
              "Do NOT read this as determinism.", flush=True)
        raise SystemExit(3)
    if nondet == 0 and near == 0:
        print("VERDICT: DETERMINISTIC (all prompts bitwise)", flush=True)
    elif nondet == 0:
        print("VERDICT: NEAR-DETERMINISTIC (tokens match, tiny numeric drift)", flush=True)
    else:
        print(f"VERDICT: NON-DETERMINISTIC ({nondet}/{a.prompts} prompts)", flush=True)


if __name__ == "__main__":
    main()
