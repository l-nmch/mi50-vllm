"""GSM8K (8-shot CoT, greedy) and MMLU (5-shot, letter logprob) against the local server. stdlib only."""
import csv, json, os, random, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:8000/v1/completions"
MODEL = "Qwen/Qwen4-35B-A3B"
DATA = sys.argv[1]
WHICH = sys.argv[2] if len(sys.argv) > 2 else "gsm,mmlu"
GSM_N = int(os.environ.get("GSM_N", "1319"))
MMLU_PER = int(os.environ.get("MMLU_PER", "15"))


def call(body):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=1200))
        except Exception as exc:
            err = exc
            time.sleep(2)
    return {"error": str(err)}


def gsm():
    rows = [json.loads(l) for l in open(f"{DATA}/gsm8k_test.jsonl")][:GSM_N]
    train = [json.loads(l) for l in open(f"{DATA}/gsm8k_train.jsonl")]
    shots = random.Random(7).sample(train, 8)
    prefix = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    num = lambda t: re.sub(r"[,$]", "", t).strip().rstrip(".")

    def one(row):
        out = call({"model": MODEL, "prompt": f"{prefix}Question: {row['question']}\nAnswer:", "max_tokens": 400,
                    "temperature": 0, "stop": ["\n\nQuestion:", "Question:"]})
        if "error" in out:
            return None
        text = out["choices"][0]["text"]
        m = re.search(r"####\s*(-?[\d,\.]+)", text)
        pred = num(m.group(1)) if m else None
        gold = num(row["answer"].split("####")[-1])
        try:
            return pred is not None and abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            return False

    t = time.time()
    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(one, rows))
    ok = sum(1 for r in res if r)
    err = sum(1 for r in res if r is None)
    json.dump(res, open(f"{os.environ.get('OUT', '/tmp/claude-eval')}-gsm.json", "w"))
    print(f"GSM8K 8-shot n={len(rows)} acc={ok / len(rows):.4f} ({ok}) request_errors={err} time={time.time() - t:.0f}s", flush=True)


def mmlu():
    subjects = sorted(f[:-9] for f in os.listdir(f"{DATA}/mmlu/test"))
    jobs = []
    rng = random.Random(11)
    for sub in subjects:
        test = list(csv.reader(open(f"{DATA}/mmlu/test/{sub}_test.csv")))
        dev = list(csv.reader(open(f"{DATA}/mmlu/dev/{sub}_dev.csv")))[:5]
        title = sub.replace("_", " ")
        fmt = lambda r, ans: f"{r[0]}\nA. {r[1]}\nB. {r[2]}\nC. {r[3]}\nD. {r[4]}\nAnswer:" + (f" {r[5]}\n\n" if ans else "")
        head = f"The following are multiple choice questions (with answers) about {title}.\n\n" + "".join(fmt(r, True) for r in dev)
        for r in rng.sample(test, min(MMLU_PER, len(test))):
            jobs.append((head + fmt(r, False), r[5].strip()))

    def one(job):
        prompt, gold = job
        out = call({"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 20})
        if "error" in out:
            return None
        top = out["choices"][0]["logprobs"]["top_logprobs"][0]
        best = max(((v, k.strip()) for k, v in top.items() if k.strip() in ("A", "B", "C", "D")), default=(0, None))
        return best[1] == gold

    t = time.time()
    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(one, jobs))
    ok = sum(1 for r in res if r)
    err = sum(1 for r in res if r is None)
    json.dump(res, open(f"{os.environ.get('OUT', '/tmp/claude-eval')}-mmlu.json", "w"))
    print(f"MMLU 5-shot n={len(jobs)} acc={ok / len(jobs):.4f} ({ok}) request_errors={err} time={time.time() - t:.0f}s", flush=True)


if "gsm" in WHICH:
    gsm()
if "mmlu" in WHICH:
    mmlu()
