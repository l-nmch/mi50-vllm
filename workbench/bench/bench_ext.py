#!/usr/bin/env python3
"""bench_ext.py — extended sections for the champ ladder (length sweep).

Answers what the fixed 256-token ladder cannot:
  * how TG scales with generation length (and where it falls over),
  * whether a kernel/optimisation's gain grows or shrinks with length,
  * acceptance drift with length,
  * prefill cost (TTFT / PP), which the ladder hides inside wall clock.

  S1  C1 streaming TG at 256 / 512 / 1024 / 2048 / 4096   (2-3 reps each)
  S2  acceptance at 1024 and 4096 (non-stream, detailed metrics)
  S3  C8 aggregate at 256 and 1024
  S4  prefill: ~8k-token prompt, 8 tok out -> TTFT (ms), PP (tok/s)

All sections use the SAME maths prompt, so content/acceptance stay comparable with the ladder.

Usage: bench_ext.py <port> <served-model-name>
"""
import json
import statistics as st
import sys
import threading
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8729
MODEL = sys.argv[2] if len(sys.argv) > 2 else "champ-base"
BASE = f"http://127.0.0.1:{PORT}/v1/completions"
MATH = "What is the derivative of f(x) = x^3 sin(x)? Show each step."
LONG_CTX = ("Consider the following worked problem on the product rule and chain rule. "
            "Let f(x) = x^3 sin(x). We differentiate term by term and simplify carefully. ") * 220

C1_LENGTHS = [256, 512, 1024, 2048, 4096]
REPS = {256: 3, 512: 2, 1024: 3, 2048: 2, 4096: 2}


def post(payload):
    stream = payload.get("stream", False)
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read()), time.time() - t0, None, None, t0
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            try:
                d = json.loads(p)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            ch = d.get("choices") or []
            if ch and (ch[0].get("text") or ""):
                now = time.time()
                if first is None:
                    first = now
                last = now
    return {"usage": usage}, time.time() - t0, first, last, t0


def tg_once(maxtok, prompt=MATH):
    d, wall, first, last, _t0 = post({"model": MODEL, "prompt": prompt, "max_tokens": maxtok,
                                 "temperature": 0, "seed": 42, "stream": True,
                                 "stream_options": {"include_usage": True}, "ignore_eos": True})
    n = (d.get("usage") or {}).get("completion_tokens") or 0
    if not (first and last and last > first and n > 1):
        return None
    return (n - 1) / (last - first)


def mal_for(L):
    """One non-stream request: returns (acceptance%, MAL) for this length."""
    d, wall, _, _, _t0 = post({"model": MODEL, "prompt": MATH, "max_tokens": L,
                               "temperature": 0, "seed": 42, "ignore_eos": True})
    m = (d.get("metrics") or {}).get("speculative_decoding") or {}
    if m.get("draft_acceptance_rate") is None:
        return None, None
    return m["draft_acceptance_rate"] * 100, m.get("mean_acceptance_length")


def section_c1_sweep():
    for L in C1_LENGTHS:
        # one discarded run at this generation length: CUDA graph capture is keyed on
        # shape, and 4096-token decoding is a shape the ladder never exercised, so the
        # first measured rep used to pay the capture (dossier bug 1.5).
        tg_once(L)
        vals = [v for v in (tg_once(L) for _ in range(REPS[L])) if v]
        if not vals:
            print(f"EXT C1@{L}: FAILED")
            continue
        acc, mal = mal_for(L)
        extra = ""
        if mal:
            extra = (f"  MAL={mal:.2f} tok/step={1+mal:.2f} ms/step={1000*(1+mal)/st.median(vals):.2f}")
            if acc is not None:
                extra += f" acc={acc:.1f}%"
        print(f"EXT C1@{L}: TG med={st.median(vals):.1f} min={min(vals):.1f} max={max(vals):.1f} tok/s (n={len(vals)})"
              + extra)


def acceptance_at(L):
    d, wall, _, _, _t0 = post({"model": MODEL, "prompt": MATH, "max_tokens": L, "temperature": 0,
                          "seed": 42, "ignore_eos": True})
    m = (d.get("metrics") or {}).get("speculative_decoding") or {}
    acc = m.get("draft_acceptance_rate")
    mal = m.get("mean_acceptance_length")
    if acc is None:
        print(f"EXT ACC@{L}: n/a (no spec metrics)")
    else:
        print(f"EXT ACC@{L}: acc={acc*100:.1f}% MAL={mal:.2f} wall={wall:.1f}s")


def one_parallel(i, maxtok, out):
    t0 = time.time()
    d, wall, _, _, _t0 = post({"model": MODEL, "prompt": f"{MATH} (e{i})", "max_tokens": maxtok,
                          "temperature": 0, "seed": 42, "ignore_eos": True})
    out[i] = ((d.get("usage") or {}).get("completion_tokens", 0), wall)


def section_c8(lengths=(256, 1024), n=8):
    for L in lengths:
        out = {}
        t0 = time.time()
        ts = [threading.Thread(target=one_parallel, args=(i, L, out)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.time() - t0
        toks = sum(v[0] for v in out.values())
        print(f"EXT C8@{L}: {toks} tok in {wall:.1f}s = {toks/wall:.1f} agg ({toks/wall/n:.1f}/stream)")


def section_prefill():
    d, wall, first, _last, t0 = post({"model": MODEL, "prompt": LONG_CTX, "max_tokens": 8,
                                      "temperature": 0, "stream": True,
                                      "stream_options": {"include_usage": True}, "ignore_eos": True})
    ptok = (d.get("usage") or {}).get("prompt_tokens") or 0
    if first:
        ttft = (first - t0) * 1000
        pp = ptok / (first - t0) if first > t0 else float("nan")
        print(f"EXT PREFILL: prompt={ptok} tok  TTFT={ttft:.0f} ms  PP={pp:.0f} tok/s")
    else:
        print(f"EXT PREFILL: prompt={ptok} tok  wall={wall:.2f}s (no stream timing)")


def one_c16(i, maxtok, out):
    t0 = time.time()
    d, wall, _, _, _t0 = post({"model": MODEL, "prompt": f"{MATH} (c{i})", "max_tokens": maxtok,
                               "temperature": 0, "seed": 42, "ignore_eos": True})
    m = (d.get("metrics") or {}).get("speculative_decoding") or {}
    out[i] = ((d.get("usage") or {}).get("completion_tokens", 0), wall,
              m.get("draft_acceptance_rate"))


def section_c16(lengths=(1024, 2048), n=16):
    for L in lengths:
        out = {}
        t0 = time.time()
        ts = [threading.Thread(target=one_c16, args=(i, L, out)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.time() - t0
        toks = sum(v[0] for v in out.values())
        accs = [v[2] for v in out.values() if v[2] is not None]
        acc = f" acc={sum(accs)/len(accs)*100:.1f}%" if accs else ""
        print(f"EXT C16@{L}: {toks} tok in {wall:.1f}s = {toks/wall:.1f} agg ({toks/wall/n:.1f}/stream){acc}")


def probe():
    """Fast iteration probe (~25-30 s): the headline C1, one long-C1 sanity point, one C8 point."""
    vals = [v for v in (tg_once(256) for _ in range(3)) if v]
    if vals:
        print(f"PROBE C1@256: TG med={st.median(vals):.1f} min={min(vals):.1f} max={max(vals):.1f} tok/s (n={len(vals)})")
    v = tg_once(1024)
    if v:
        print(f"PROBE C1@1024: TG={v:.1f} tok/s (n=1)")
    out = {}
    t0 = time.time()
    ts = [threading.Thread(target=one_parallel, args=(i, 256, out)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - t0
    toks = sum(x[0] for x in out.values())
    print(f"PROBE C8@256: {toks} tok in {wall:.1f}s = {toks/wall:.1f} agg")


if __name__ == "__main__":
    if "--probe" in sys.argv:
        print("-- PROBE (fast iteration)", flush=True)
        probe()
        sys.exit(0)
    print("-- EXTENDED SECTIONS (same maths prompt)", flush=True)
    section_c1_sweep()
    acceptance_at(1024)
    acceptance_at(4096)
    section_c8()
    section_c16()
    section_prefill()
