#!/usr/bin/env python3
"""parse_samples.py SAMPLES — histogram py-spy dump frames by thread.

py-spy dump prints, per thread:
    Thread 443 (idle): "MainThread"
        frame0 (file:line)
        frame1 ...
The frame immediately under the header is the deepest (currently executing) call, so counting it across
samples approximates where each thread spends its time.

Usage: parse_samples.py samples.txt [top_n]
"""
import collections
import re
import sys

HDR = re.compile(r'^Thread (\d+).*?"(.*?)"')
FRAME = re.compile(r"^    ([A-Za-z_<].*)$")


def main():
    path = sys.argv[1]
    topn = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    text = open(path, errors="replace").read()
    blocks = text.split("---SAMPLE ")[1:]
    per_thread = collections.Counter()
    per_frame = collections.Counter()
    total_threads = 0
    for b in blocks:
        cur = None
        seen_first = False
        for line in b.splitlines():
            m = HDR.match(line)
            if m:
                cur = m.group(2)
                seen_first = False
                continue
            if cur and not seen_first:
                fm = FRAME.match(line)
                if fm:
                    per_thread[cur] += 1
                    per_frame[(cur, fm.group(1).strip())] += 1
                    total_threads += 1
                    seen_first = True
    print(f"samples: {len(blocks)}   thread-samples: {total_threads}")
    if total_threads == 0:
        print("INCONCLUSIVE: no frames parsed (py-spy may have failed) -- do not read this as data")
        return 3
    print("\nthreads by sample share:")
    for thr, c in per_thread.most_common(8):
        print(f"  {100.0*c/total_threads:5.1f} %  {c:4d}  {thr[:44]}")
    print("\ndeepest frame (thread | frame | count | share of that thread):")
    for (thr, frame), c in per_frame.most_common(topn):
        share = 100.0 * c / per_thread[thr]
        print(f"  {c:4d}  {share:5.1f}%  {thr[:22]:22s} | {frame[:66]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
