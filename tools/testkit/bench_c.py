#!/usr/bin/env python3
"""Gate-style e2e timing with the SANCTIONED tool (`vllm bench serve`), at C1/C2/C4.

The box's boot gate has measured rung-2048 TPOT at 50.95 / 50.95 / 50.95 / 51.01 / 50.99 ms across five
boots (+-0.1 %) using exactly this tool with --num-prompts 1. My hand-rolled streaming client varied +-37 %,
so this is the instrument to use. Concurrency is the only change: --num-prompts C --max-concurrency C.

  python3 bench_c.py --label old --reps 3 --out results/benchC_old.json
"""
import argparse, json, re, subprocess, statistics

RUNG_IN, OUT_LEN = 2048, 128
BASE = "http://127.0.0.1:8500"
MODEL = "Qwen-27B"                                    # served name (--model)
MODEL_PATH = "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"   # --tokenizer, as the boot gate passes


def one(conc):
    cmd = (f"vllm bench serve --backend openai --base-url {BASE} --model '{MODEL}' "
           f"--tokenizer '{MODEL_PATH}' --dataset-name random --random-input-len {RUNG_IN} --random-output-len {OUT_LEN} "
           f"--num-prompts {conc} --max-concurrency {conc} --num-warmups 1 "
           f"--ready-check-timeout-sec 120 --disable-tqdm")
    out = subprocess.run(["docker", "exec", "q27split", "bash", "-lc", cmd],
                         capture_output=True, text=True).stdout
    if not out.strip():
        out = subprocess.run(["docker", "exec", "q27split", "bash", "-lc",
                              cmd + " 2>&1"], capture_output=True, text=True).stdout
    ttft = re.search(r"Mean TTFT \(ms\):\s*([0-9.]+)", out)
    tpot = re.search(r"Mean TPOT \(ms\):\s*([0-9.]+)", out)
    ok = bool(ttft and tpot)
    return dict(ok=ok, ttft=float(ttft.group(1)) if ttft else None,
                tpot=float(tpot.group(1)) if tpot else None,
                tail=out.strip().splitlines()[-3:] if not ok else None)


ap = argparse.ArgumentParser()
ap.add_argument("--label", default="?")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()

res = {}
print(f"== gate-style bench, label={a.label}, input {RUNG_IN} / output {OUT_LEN}, {a.reps} reps")
for C in (1, 2, 4):
    runs = [one(C) for _ in range(a.reps)]
    good = [r for r in runs if r["ok"]]
    if len(good) != len(runs):
        print(f"  C{C}: {len(runs)-len(good)} FAILED runs -> {[r['tail'] for r in runs if not r['ok']][:1]}")
    t = [r["tpot"] for r in good]; f = [r["ttft"] for r in good]
    res[str(C)] = dict(tpot=t, ttft=f,
                       med=statistics.median(t) if t else None,
                       spread=(max(t) - min(t)) if len(t) > 1 else 0.0)
    if t:
        print(f"  C{C}: TPOT {statistics.median(t):7.2f} ms  (runs {', '.join(f'{x:.2f}' for x in t)}; "
              f"spread {max(t)-min(t):.2f})   TTFT {statistics.median(f):7.1f} ms")
open(a.out, "w").write(json.dumps(res, indent=1))
print(f"  wrote {a.out}")
