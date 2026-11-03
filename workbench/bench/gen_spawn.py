#!/usr/bin/env python3
"""Make a boot variant that sets VLLM_WORKER_MULTIPROC_METHOD=spawn (vs the default fork).

usage: gen_spawn.py <base_boot> <out_boot>
"""
import pathlib
import re
import sys

src = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
s = src.read_text()

assert "VLLM_WORKER_MULTIPROC_METHOD" not in s, "base already sets the worker method"
anchor = "  -e VLLM_MTP_DENSE=1 \\\n"
assert anchor in s, "anchor line not found"

s = s.replace(anchor, anchor + "  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \\\n", 1)
assert "VLLM_WORKER_MULTIPROC_METHOD=spawn" in s

blk = s[s.index("docker run"):s.index("vllm serve")]
assert not re.search(r"\\\n\s*\n", blk), "blank line inside the docker run chain"
assert "v31-dflash" in s

out.write_text(s)
print(f"wrote {out}: spawn worker method, docker chain intact")
