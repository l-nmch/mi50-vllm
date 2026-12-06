"""Steady-state decode throughput at several concurrency levels (stdlib only)."""
import json
import sys
import threading
import time
import urllib.request

URL = "http://localhost:8000/v1/completions"
LEVELS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else "1,4,8,16,32".split(","))]
TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
PAD = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # extra prompt filler, in words (~1.3 tokens each)
TOPICS = ["sea", "mountain", "city", "robot", "garden", "winter", "train", "library"]


def one(i, level, n, stamps, errors):
    body = {"model": "Qwen/Qwen4-35B-A3B", "max_tokens": n, "temperature": 0, "ignore_eos": True,
            "stream": True, "return_token_ids": True,
            "prompt": (("lorem ipsum dolor sit amet " * (PAD // 5 + 1))[: PAD * 6] + f" Story {level}-{i} about a {TOPICS[i % len(TOPICS)]}. Once upon a time")}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for line in resp:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                choice = json.loads(line[6:])["choices"][0]
                k = len(choice.get("token_ids") or []) or (1 if choice.get("text") else 0)
                if k:
                    stamps[i].append((time.time(), k))
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")


def level_run(level, n):
    stamps, errors = [[] for _ in range(level)], []
    ts = [threading.Thread(target=one, args=(i, level, n, stamps, errors)) for i in range(level)]
    t0 = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errors or not all(stamps):
        print(f"BENCH c={level:3d} ERROR {errors[:2]}", flush=True)
        return
    start = max(s[0][0] for s in stamps)
    end = min(s[-1][0] for s in stamps)
    if end - start < 0.5:
        print(f"BENCH c={level:3d}  window too short (requests do not overlap enough)", flush=True)
        return
    tokens = sum(k for s in stamps for t, k in s if start < t <= end)
    rate = tokens / (end - start)
    ttft = max(s[0][0] for s in stamps) - t0
    print(f"BENCH c={level:3d}  decode {rate:8.1f} tok/s total  {rate / level:6.1f} per request  "
          f"{level / rate * 1000:6.1f} ms/step  last first token {ttft:5.2f}s", flush=True)


level_run(1, 16)
for level in LEVELS:
    level_run(level, 64)
    level_run(level, TOKENS)
