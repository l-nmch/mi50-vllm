#!/usr/bin/env python3
"""logprob_ref.py -- numerics gate for kernel/fusion work.

A kernel that changes the math can still be faster and still produce plausible text. Comparing *text* (the canary) catches
big changes; comparing **top-k logprobs** catches small ones. Capture a reference from the current config, then require the
candidate arm to reproduce it within a tight tolerance.

Modes:
  capture <out.json> [--prompts N]   capture prompt_logprobs + sampled top-k logprobs at T0
  diff <ref.json> [--tol 1e-6]       capture now and compare; exit 1 if any logprob drifts beyond tol

Why prompt_logprobs: they expose the model's distribution at every prompt position, i.e. a dense numeric fingerprint of the
forward pass, without needing to hook tensors inside a captured graph.
"""
import argparse
import json
import sys
import urllib.request

URL = "http://127.0.0.1:8500/v1/completions"
TOPK = 20

PROMPTS = [
    "The capital of France is Paris and the river that runs through it is the",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return",
    "Explain why the sky is blue. Rayleigh scattering says that the intensity of scattered light is proportional to",
    "SELECT u.name, COUNT(o.id) FROM users u JOIN orders o ON o.user_id = u.id GROUP BY",
    "The diesel cycle differs from the Otto cycle in that ignition occurs by",
    "In a mixture-of-experts layer, the router computes logits and selects the top",
    "The gradient of the loss with respect to the weights is computed by",
    "A PCIe Gen3 x8 link provides approximately 7.88 GB/s of usable",
]


def ask(prompt: str) -> dict:
    body = json.dumps({
        "model": "Qwen-27B", "prompt": prompt, "max_tokens": 8, "temperature": 0.0,
        "ignore_eos": True, "logprobs": TOPK, "prompt_logprobs": TOPK,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def capture(path: str, n: int) -> None:
    rows = []
    for p in PROMPTS[:n]:
        d = ask(p)
        ch = d["choices"][0]
        sampled = ch.get("logprobs") or {}
        rows.append({
            "prompt": p,
            "prompt_logprobs": d.get("prompt_logprobs"),
            "sampled": sampled.get("top_logprobs"),
            "tokens": sampled.get("tokens"),
        })
        print(f"  captured {p[:40]!r}", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    print(f"[NUM] captured {len(rows)} prompts -> {path}")


def flatten(obj, prefix="", out=None):
    """Yield (path, float) for every numeric leaf, so structures can be compared positionally."""
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}/{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def diff(ref_path: str, tol: float) -> int:
    ref = json.load(open(ref_path))
    worst = 0.0
    worst_path = ""
    bad = 0
    for row in ref:
        now = ask(row["prompt"])
        ch = now["choices"][0]
        cand = {"prompt_logprobs": now.get("prompt_logprobs"),
                "sampled": (ch.get("logprobs") or {}).get("top_logprobs")}
        a = flatten({"prompt_logprobs": row["prompt_logprobs"], "sampled": row["sampled"]})
        b = flatten(cand)
        missing = set(a) - set(b)
        if missing:
            print(f"[NUM] structure changed for {row['prompt'][:34]!r}: {len(missing)} missing leaves")
            bad += 1
            continue
        for k, va in a.items():
            d = abs(va - b.get(k, va))
            if d > worst:
                worst, worst_path = d, k
            if d > tol:
                bad += 1
        print(f"  checked {row['prompt'][:34]!r} leaves={len(a)}", flush=True)
    print(f"[NUM] max |delta| = {worst:.3e} at {worst_path or '-'} (tol {tol:.1e}); violations={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "diff"])
    ap.add_argument("path")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    if a.mode == "capture":
        capture(a.path, a.prompts)
    else:
        sys.exit(diff(a.path, a.tol))
