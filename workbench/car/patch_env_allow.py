#!/usr/bin/env python3
"""J4: stop vLLM flagging our fork's env vars as unknown."""
import pathlib
import sys

P = pathlib.Path("/usr/local/lib/python3.12/dist-packages/vllm/platforms/interface.py")
s = P.read_text()

if "_fork_prefixes" in s:
    print("already patched")
    sys.exit(0)

old = '        for env in os.environ:\n            if env.startswith("VLLM_") and env not in envs.environment_variables:\n'
new = (
    '        # gfx906 fork: these prefixes are ours, documented in the fork flag reference\n'
    '        # (wiki: projects/mi50-vllm/references/gfx906-flag-reference). They are read by the\n'
    '        # kernel/policy layer, not by vllm/envs.py, so they are absent from environment_variables.\n'
    '        _fork_prefixes = ("VLLM_MI50_", "VLLM_GFX906_", "VLLM_W4A8_", "VLLM_PLE_",\n'
    '                          "VLLM_DFLASH", "VLLM_MTP_")\n'
    '        for env in os.environ:\n'
    '            if env.startswith("VLLM_") and env not in envs.environment_variables:\n'
    '                if env.startswith(_fork_prefixes):\n'
    '                    continue\n'
)

if old not in s:
    sys.exit("anchor not found — refusing to guess")

P.write_text(s.replace(old, new, 1))
print("patched interface.py")
