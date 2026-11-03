#!/usr/bin/env python3
"""Generic boot-variant generator: append a vLLM CLI flag (and optionally -e env) to a boot script.

Exists because inline heredoc/quoting through ssh + docker chains kept corrupting the command (three separate failures
tonight). Everything is asserted: the flag must land AFTER `vllm serve`, the docker-run chain must not gain a blank line, the
image line must survive, and a duplicate flag is refused.

usage: gen_flag.py <base_boot> <out_boot> [--flag "--block-size 1024"] [--env "K=V"] ...
"""
import pathlib
import re
import sys


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    flags, envs = [], []
    rest = sys.argv[3:]
    i = 0
    while i < len(rest):
        if rest[i] == "--flag":
            flags.append(rest[i + 1])
            i += 2
        elif rest[i] == "--env":
            envs.append(rest[i + 1])
            i += 2
        else:
            i += 1

    s = src.read_text()
    for f in flags:
        key = f.split()[0]
        assert key not in s, f"base already contains {key}"
    for e in envs:
        assert e.split("=")[0] not in s, f"base already contains env {e.split('=')[0]}"

    # env vars go inside the docker option chain, before the image line
    if envs:
        lines = s.splitlines(keepends=True)
        img = next(i for i, l in enumerate(lines) if "v31-dflash" in l)
        for e in envs:
            lines.insert(img, f"  -e {e} \\\n")
        s = "".join(lines)

    # CLI flags go at the END of the container command
    if flags:
        s = s.rstrip()
        for f in flags:
            s += f" \\\n  {f}"
        assert s.index(flags[0].split()[0]) > s.index("vllm serve"), "flag must follow the subcommand"

    blk = s[s.index("docker run"):s.index("vllm serve")]
    assert not re.search(r"\\\n\s*\n", blk), "blank line inside docker run chain"
    assert "v31-dflash" in s

    out.write_text(s + "\n")
    print(f"wrote {out}: flags={flags} env={envs}")


if __name__ == "__main__":
    main()
