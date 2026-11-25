#!/usr/bin/env python3
"""Sum completion_tokens for one rung rep, from the per-stream JSON files.

Why this exists: stat_rung.py assumed every rep returned exactly 256 tokens. An
EOS-shortened or truncated response inflates throughput by 256/actual and nothing
noticed (dossier bug 1.2). Tokens must be observed, not assumed.
"""
import glob
import json
import sys

out_dir, c, rep = sys.argv[1], sys.argv[2], sys.argv[3]
total = 0
files = 0
for path in glob.glob(f"{out_dir}/c{c}_r{rep}_*.json"):
    files += 1
    try:
        with open(path) as fh:
            obj = json.load(fh)
        total += int(obj["usage"]["completion_tokens"])
    except Exception:
        pass  # a dead stream contributes 0, which will fail the rung

print(f"{total} {files}")
