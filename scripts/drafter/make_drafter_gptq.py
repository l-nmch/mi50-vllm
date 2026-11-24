#!/usr/bin/env python3
"""make_drafter_gptq.py -- W4A8 drafter, GPTQ (calibrated) instead of RTN.

WHY: the RTN drafter (`DFlash2-W4A8-GS128-RTN`, built with `quantize(calibration=None)`)
accepts 0 / 1792 drafted tokens in prod, while the 8-bit PTQR drafter accepts 109 / 126
(86.5 %). A spec drafter has to predict the *target's* exact next tokens, so it has far
less headroom than the target model: RTN is essentially unusable there even though it is
~fine for the target.

The old blocker -- "GPTQ needs Cholesky and this torch has no LAPACK" -- is STALE.
Measured 2026-11-20 on this box:
    torch 2.15.0+cpu : torch.linalg.cholesky(5120x5120) OK in 0.1 s
    numpy 2.4.3      : numpy.linalg.cholesky OK
so GPTQ runs on CPU with no GPU window at all.

Recipe mirrors the target's PTQR family: GPTQ, bits 4, group_size 128, sym, desc_act False,
lm_head kept dense, and the drafter-specific dense set (selector / conv1d / embed_tokens).

Usage:
  # dry run: show config + calibration, write nothing
  python3 make_drafter_gptq.py
  # real build
  python3 make_drafter_gptq.py --execute --samples 128 --seqlen 1024
"""
import argparse, json, os, sys, time

BASE = "~/nvme2/models/dflash2-ptqr-dense"
OUT = "~/nvme2/models/DFlash2-W4A8-GS128-GPTQ"
CORPUS = "~/patch-stage/quant/calib_hermes_v3_clean.jsonl"

# the drafter's non-linear / routing parts must stay dense (they are not GEMMs)
KEEP_DENSE = {
    r"-:.*selector.*": {},
    r"-:.*conv1d.*": {},
    r"-:.*embed_tokens.*": {},
}


def build_config(mse: bool):
    from gptqmodel.quantization import GPTQConfig
    kw = dict(
        bits=4, group_size=128, sym=True, desc_act=False,
        lm_head=False,
        dynamic=dict(KEEP_DENSE),
        true_sequential=True,
        offload_to_disk=False,
        device="cpu",
    )
    if mse:
        kw["mse"] = 2.0          # error-minimising refinement on top of GPTQ
    return GPTQConfig(**kw)


def sanity(base):
    c = json.load(open(os.path.join(base, "config.json")))
    t = c.get("text_config", c)
    q = c.get("quantization_config") or {}
    print(f"source : {base}")
    print(f"  arch={c.get('architectures')} layers={t.get('num_hidden_layers')} "
          f"hidden={t.get('hidden_size')} dtype={c.get('dtype') or c.get('torch_dtype')}")
    print(f"  already quantized: {q.get('quant_method') or 'none'} | dflash_config: {bool(c.get('dflash_config'))}")
    if c.get("architectures") != ["DFlash2DraftModel"]:
        sys.exit("refusing: source is not DFlash2DraftModel")
    if q:
        sys.exit("refusing: source is already quantized")
    return c


def load_calibration(path, samples):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            t = d.get("text") or d.get("content") or ""
            if len(t) > 200:
                rows.append({"text": t})
            if len(rows) >= samples:
                break
    if not rows:
        sys.exit(f"no usable calibration rows in {path}")
    return rows


def remap(out, src_cfg):
    cf = os.path.join(out, "config.json")
    c = json.load(open(cf))
    fixed = []
    if c.get("architectures") != ["DFlash2DraftModel"]:
        c["architectures"] = ["DFlash2DraftModel"]; fixed.append("arch->DFlash2DraftModel")
    if not c.get("dflash_config") and src_cfg.get("dflash_config"):
        c["dflash_config"] = src_cfg["dflash_config"]; fixed.append("dflash_config")
    if "model_type" not in c:
        c["model_type"] = src_cfg.get("model_type", "qwen3"); fixed.append("model_type")
    json.dump(c, open(cf, "w"), indent=2)
    print("  remap:", fixed or "nothing to fix")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=1024)
    ap.add_argument("--mse", action="store_true", help="add MSE refinement on top of GPTQ")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()

    src = sanity(a.base)
    cfg = build_config(a.mse)
    calib = load_calibration(a.corpus, a.samples)

    print("\nGPTQConfig:")
    for k in ("bits", "group_size", "sym", "desc_act", "lm_head", "method", "format", "device", "mse"):
        print(f"  {k}: {getattr(cfg, k, None)}")
    print("  keep-dense:", list(KEEP_DENSE))
    print(f"calibration: {len(calib)} samples from {a.corpus}  (seqlen {a.seqlen})")
    print(f"output     : {a.out}")

    if not a.execute:
        print("\n[dry-run] nothing written. Re-run with --execute.")
        return

    from datasets import Dataset
    from gptqmodel import GPTQModel

    ds = Dataset.from_list(calib)
    t0 = time.time()
    print(f"\n[{time.time()-t0:5.0f}s] loading {a.base} ...", flush=True)
    m = GPTQModel.load(a.base, quantize_config=cfg, trust_remote_code=True)
    print(f"[{time.time()-t0:5.0f}s] quantizing (GPTQ{'+mse' if a.mse else ''}) ...", flush=True)
    m.quantize(calibration=ds, batch_size=1)   # gptqmodel 7.9.0 has no seqlen arg
    print(f"[{time.time()-t0:5.0f}s] saving -> {a.out} ...", flush=True)
    m.save(a.out)
    print(f"[{time.time()-t0:5.0f}s] saved", flush=True)
    remap(a.out, src)

    c = json.load(open(os.path.join(a.out, "config.json")))
    q = c.get("quantization_config") or {}
    print("\noutput:", {k: q.get(k) for k in ("quant_method", "bits", "group_size", "sym", "desc_act", "lm_head")})
    print("arch:", c.get("architectures"), "| dflash_config:", bool(c.get("dflash_config")))
    print("files:", sorted(os.listdir(a.out))[:10])


if __name__ == "__main__":
    main()
