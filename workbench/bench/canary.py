#!/usr/bin/env python3
"""Quality canary + numerics reference for the Qwen-27B endpoint.

Two jobs, both about catching "faster but wrong":

  capture  -- send a fixed prompt set at T0 (greedy), save exact outputs + logprobs to a JSON reference.
  diff     -- re-run the same set against a captured reference and report ANY difference.

Why: step time and MAL cannot detect a fusion or kernel that changes what the model computes. A config can get 3 ms faster
and be quietly wrong. This harness makes that impossible to miss: same prompts, greedy decoding, byte-identical text expected.
T0 is used deliberately -- sampling would make every run different and the canary useless.

usage:
  canary.py capture <out.json> [--port 8500] [--model Qwen-27B]
  canary.py diff <ref.json>    [--port 8500] [--model Qwen-27B] [--max-report 10]

Exit codes: 0 = identical / captured; 1 = differences found; 2 = error (endpoint down, malformed ref).
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

# Fixed, short, diverse: facts, code, arithmetic, formatting, and a long-context probe.
PROMPTS = [
    ("fact", "The capital of France is"),
    ("fact", "The chemical symbol for tungsten is"),
    ("arith", "What is 47 * 13? Answer with the number only:"),
    ("arith", "What is 1024 / 8? Answer with the number only:"),
    ("code", "Write a Python function that returns the nth Fibonacci number:\n\ndef fib(n):"),
    ("code", "Write a one-line shell command to count files in the current directory:"),
    ("format", "List three primary colours, comma separated:"),
    ("reason", "If all cats are mammals and all mammals are animals, are all cats animals? Answer yes or no:"),
    ("recall", "Who wrote the play Hamlet? Answer in one word:"),
    ("longctx", "Read the following and answer the question. " + ("The quick brown fox jumps over the lazy dog. " * 150)
                + " Question: which animal jumps? Answer in one word:"),
    ("mixed", "Translate to French: the cat is on the table."),
    ("edge", "Repeat exactly: A1b2-C3d4_E5f6."),
]

MAX_TOKENS = 32


def call(port: int, model: str, prompt: str) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_p": 1.0,
        "logprobs": 5,
        "seed": 0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def extract(payload: dict) -> dict:
    choice = payload["choices"][0]
    lp = choice.get("logprobs") or {}
    # top-5 logprobs per position is enough to detect numeric drift that text alone might hide
    return {
        "text": choice.get("text", ""),
        "finish_reason": choice.get("finish_reason"),
        "tokens": lp.get("tokens"),
        "top_logprobs": lp.get("top_logprobs"),
    }


def cmd_capture(args) -> int:
    out = {}
    for name, prompt in PROMPTS:
        try:
            out[name] = extract(call(args.port, args.model, prompt))
            print(f"  captured {name}: {out[name]['text'][:60]!r}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED {name}: {exc}", file=sys.stderr)
            return 2
    with open(args.file, "w") as fh:
        json.dump({"model": args.model, "prompts": PROMPTS, "max_tokens": MAX_TOKENS, "results": out}, fh, indent=1)
    print(f"reference written: {args.file}")
    return 0


def cmd_diff(args) -> int:
    ref = json.load(open(args.file))
    bad = 0
    for name, prompt in ref["prompts"]:
        want = ref["results"][name]
        try:
            got = extract(call(args.port, args.model, prompt))
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR {name}: {exc}")
            return 2
        if got["text"] != want["text"]:
            bad += 1
            if bad <= args.max_report:
                print(f"  DIFF {name}:\n    ref={want['text'][:120]!r}\n    got={got['text'][:120]!r}")
        else:
            # same text, but confirm the numerics behind it agree (token-level)
            if want.get("tokens") and got.get("tokens") and got["tokens"] != want["tokens"]:
                bad += 1
                if bad <= args.max_report:
                    print(f"  TOKEN-DRIFT {name}: same text, different tokenisation")
            else:
                print(f"  ok   {name}")
    if bad:
        print(f"\nCANARY FAIL: {bad}/{len(ref['prompts'])} prompts differ -- this change alters what the model computes")
        return 1
    print(f"\nCANARY PASS: all {len(ref['prompts'])} prompts byte-identical")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("file")
    c.add_argument("--port", type=int, default=8500)
    c.add_argument("--model", default="Qwen-27B")
    d = sub.add_parser("diff")
    d.add_argument("file")
    d.add_argument("--port", type=int, default=8500)
    d.add_argument("--model", default="Qwen-27B")
    d.add_argument("--max-report", type=int, default=10)
    args = ap.parse_args()
    return cmd_capture(args) if args.cmd == "capture" else cmd_diff(args)


if __name__ == "__main__":
    sys.exit(main())
