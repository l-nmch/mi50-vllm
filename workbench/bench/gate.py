#!/usr/bin/env python3
"""gate.py — statistical acceptance gate for a stack that cannot reproduce itself bitwise.

Background: identical greedy requests on this build return different tokens (MoE K-splits are accumulated
with float atomics). A 1e-6 logprob gate is therefore unusable -- the baseline differs from itself by more
than that. This gate replaces it with statistics whose thresholds are MEASURED from the noise floor:

  capture   record a reference: per prompt, the greedy token sequence and top-k logprobs
  compare   re-run and report token-agreement rate, mean KL(ref||cand), JS divergence
  self      compare the reference against a fresh capture OF THE SAME CONFIG -> the noise floor.
            The compare thresholds must be derived from this, not guessed.

Verdict rule (compare): PASS when
    token_agreement >= 1 - (1 - self_agreement) * 3      (allow 3x the self-noise)
    and mean_kl      <=  self_kl * 3

Element counts are asserted: a comparison over zero positions is INCONCLUSIVE, never a pass.

Usage:
    gate.py capture ref.json [--prompts N]
    gate.py compare ref.json [--prompts N]
    gate.py self    ref.json [--prompts N]
"""
import argparse
import json
import math
import urllib.request

PROMPTS = [
    "The capital of France is Paris and the river that runs through it is the",
    "In a diesel engine, the turbocharger works by",
    "PCIe Gen3 x8 provides approximately",
    "The derivative of x squared with respect to x is",
    "A sparse mixture-of-experts layer routes each token to",
    "The kernel launches a wave of workgroups and then",
    "A gated delta rule updates its recurrent state using",
    "The advantage of tensor parallelism over data parallelism is",
    "Quantising weights to four bits per element reduces",
    "A PCIe switch adds latency because",
    "Floating point addition is not associative, so",
    "RoPE encodes position by rotating",
]


def query(url, prompt, maxtok, topk):
    body = json.dumps({
        "model": "Qwen-27B", "prompt": prompt, "max_tokens": maxtok,
        "ignore_eos": True, "logprobs": topk,
        "temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": 1234,
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def capture(url, n, maxtok, topk):
    out = []
    for p in PROMPTS[:n]:
        r = query(url, p, maxtok, topk)
        ch = r["choices"][0]
        lp = ch.get("logprobs") or {}
        out.append({
            "prompt": p,
            "tokens": lp.get("tokens") or [],
            "top": lp.get("top_logprobs") or [],
        })
    return out


def compare(ref, cand):
    """Token agreement rate, mean KL(ref||cand) and JS over shared top-k positions."""
    n_prompts = min(len(ref), len(cand))
    agree_tokens = 0
    total_tokens = 0
    kls, jss = [], []
    positions = 0
    for r, c in zip(ref, cand):
        ta, tb = r["tokens"], c["tokens"]
        m = min(len(ta), len(tb))
        for i in range(m):
            total_tokens += 1
            if ta[i] == tb[i]:
                agree_tokens += 1
        for da, db in zip(r["top"], c["top"]):
            common = set(da) & set(db)
            if not common:
                continue
            positions += 1
            # renormalise over the union's shared support for a fair divergence
            pa = {k: math.exp(da[k]) for k in common}
            pb = {k: math.exp(db[k]) for k in common}
            sa, sb = sum(pa.values()), sum(pb.values())
            if sa <= 0 or sb <= 0:
                continue
            pa = {k: v / sa for k, v in pa.items()}
            pb = {k: v / sb for k, v in pb.items()}
            kl = sum(pa[k] * math.log(pa[k] / pb[k]) for k in common if pa[k] > 0)
            js = 0.0
            for k in common:
                mm = 0.5 * (pa[k] + pb[k])
                if pa[k] > 0:
                    js += 0.5 * pa[k] * math.log(pa[k] / mm)
                if pb[k] > 0:
                    js += 0.5 * pb[k] * math.log(pb[k] / mm)
            kls.append(kl)
            jss.append(js)
    return {
        "prompts": n_prompts,
        "total_tokens": total_tokens,
        "token_agreement": (agree_tokens / total_tokens) if total_tokens else 0.0,
        "positions": positions,
        "mean_kl": (sum(kls) / len(kls)) if kls else float("nan"),
        "mean_js": (sum(jss) / len(jss)) if jss else float("nan"),
        "max_kl": max(kls) if kls else float("nan"),
    }


def show(tag, m):
    print(f"[{tag}] prompts={m['prompts']} tokens={m['total_tokens']} positions={m['positions']}")
    print(f"[{tag}] token_agreement={m['token_agreement']*100:.2f} %  "
          f"mean_KL={m['mean_kl']:.4e}  mean_JS={m['mean_js']:.4e}  max_KL={m['max_kl']:.4e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "compare", "self"])
    ap.add_argument("path")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--maxtok", type=int, default=24)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--url", default="http://127.0.0.1:8500")
    a = ap.parse_args()

    if a.mode == "capture":
        data = capture(a.url, a.prompts, a.maxtok, a.topk)
        json.dump(data, open(a.path, "w"), indent=1)
        print(f"captured {len(data)} prompts -> {a.path}")
        return

    ref = json.load(open(a.path))
    cand = capture(a.url, a.prompts, a.maxtok, a.topk)
    m = compare(ref, cand)
    show("self" if a.mode == "self" else "compare", m)

    if m["positions"] == 0 or m["total_tokens"] == 0:
        print("VERDICT: INCONCLUSIVE — zero comparable positions (server returned no logprobs)")
        raise SystemExit(3)

    if a.mode == "self":
        print()
        print("This is the NOISE FLOOR. Use it to set thresholds:")
        print(f"  token_agreement floor : {m['token_agreement']*100:.2f} %")
        print(f"  mean_KL floor         : {m['mean_kl']:.4e}")
        print(f"  -> a candidate must not exceed 3x these to be considered 'same behaviour'")
        return

    # thresholds derived from a 3x-noise allowance; the self run must be captured first
    nf = a.path + ".noise.json"
    try:
        n = json.load(open(nf))
        ag_floor = 1.0 - (1.0 - n["token_agreement"]) * 3
        kl_ceil = n["mean_kl"] * 3
        ok = (m["token_agreement"] >= ag_floor) and (m["mean_kl"] <= kl_ceil)
        print(f"[compare] vs noise floor: agreement >= {ag_floor*100:.2f} % and mean_KL <= {kl_ceil:.4e}")
        print("VERDICT:", "PASS (within noise)" if ok else "FAIL (behaviour changed beyond noise)")
    except FileNotFoundError:
        print(f"VERDICT: no noise floor at {nf} — run `gate.py self` first and save it there")


if __name__ == "__main__":
    main()
