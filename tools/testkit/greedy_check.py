#!/usr/bin/env python3
"""greedy_check.py — hash 3 fixed greedy prompts (reasoning+content) for A/B acceptance.
usage: greedy_check.py [base_url]
"""
import hashlib, json, sys, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8500"
for i in (1, 2, 3):
    body = json.dumps({"model": "Qwen-27B", "temperature": 0, "max_tokens": 128,
        "messages": [{"role": "user",
            "content": f"Explain the CAP theorem in exactly four sentences. Prompt {i}."}]}).encode()
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    c = d["choices"][0]; m = c["message"]
    s = (m.get("reasoning") or "") + (m.get("content") or "")
    print(f"  p{i}: sha256={hashlib.sha256(s.encode()).hexdigest()[:16]} chars={len(s)} finish={c['finish_reason']}")
