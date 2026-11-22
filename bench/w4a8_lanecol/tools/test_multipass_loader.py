#!/usr/bin/env python3
"""Correctness + speed gate for the multi-pass gemv<8> loader path.

Calls the PATCHED loader's _apply_body twice on identical inputs:
  VLLM_W4A8_MULTIPASS=1  -> new path (ceil(m/8) passes of gemv<8>)
  VLLM_W4A8_MULTIPASS=0  -> old path (pg_44)

The two must agree: same int8 A, same tile, same scales -> same integer math, so any
difference can only be fp16 rounding in the epilogue. If they disagree, the loader change
is wrong and must not ship.
"""
import importlib.util
import os
import sys

import torch


def load_mod(path):
    """Import the PATCHED file as the real package module so its relative import works."""
    import importlib
    pkg = "vllm.model_executor.kernels.linear.mixed_precision.w4a8_lanecol"
    m = importlib.import_module(pkg)
    if os.path.realpath(m.__file__) != os.path.realpath(path):
        print(f"WARNING: imported {m.__file__}, expected the mount {path}")
    src = open(m.__file__).read()
    if "VLLM_W4A8_MULTIPASS" not in src:
        sys.exit(f"FAIL: {m.__file__} is NOT the patched loader")
    return m


def anchors(dev):
    a = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    b = torch.randn_like(a)
    for _ in range(3):
        torch.mm(a, b)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(10):
        torch.mm(a, b)
    e1.record()
    torch.cuda.synchronize()
    tf = 10 * 2 * 4096**3 / (e0.elapsed_time(e1) / 1e3) / 1e12
    n = 1 << 27
    s = torch.empty(n, dtype=torch.float16, device=dev)
    d = torch.empty_like(s)
    for _ in range(2):
        d.copy_(s)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(10):
        d.copy_(s)
    e1.record()
    torch.cuda.synchronize()
    gbs = 10 * 2 * n * 2 / (e0.elapsed_time(e1) / 1e3) / 1e9
    del a, b, s, d
    torch.cuda.empty_cache()
    return tf, gbs


def main():
    dev = "cuda"
    path = sys.argv[1] if len(sys.argv) > 1 else "/work/w4a8_lanecol.py"
    tf, gbs = anchors(dev)
    print(f"anchors: {tf:.2f} TFLOPS, {gbs:.0f} GB/s  {'OK' if tf >= 10 and gbs >= 700 else 'FAIL'}")
    if tf < 10 or gbs < 700:
        sys.exit("ANCHOR FAIL")

    mod = load_mod(path)
    print(f"loaded {path}\n  multipass max = {mod.W4A8_GEMV_MULTIPASS_MAX}\n")

    K, N = 5120, 4096
    ng = K // 128
    shapes = [(m, K, N) for m in (16, 32, 48, 64, 96, 128)] + \
             [(m, 5120, 17408) for m in (32, 64, 96, 128)]
    worst = 0.0
    for m, K, N in shapes:
        ng = K // 128
        x = torch.randn(m, K, dtype=torch.float16, device=dev)
        b = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
        bs1 = torch.ones(N, dtype=torch.float16, device=dev)
        ws = torch.ones(ng, N, dtype=torch.float16, device=dev)
        dummy = torch.empty(0, dtype=torch.float16, device=dev)

        outs = {}
        for label, flag in (("multipass", "1"), ("pg44", "0")):
            os.environ["VLLM_W4A8_MULTIPASS"] = flag
            o = torch.empty(m, N, dtype=torch.float16, device=dev)
            mod._apply_body(x, b, bs1, ws, dummy, dummy, dummy, None, o)
            torch.cuda.synchronize()
            outs[label] = o.clone()
            # time it
            for _ in range(5):
                mod._apply_body(x, b, bs1, ws, dummy, dummy, dummy, None, o)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(20):
                mod._apply_body(x, b, bs1, ws, dummy, dummy, dummy, None, o)
            e1.record()
            torch.cuda.synchronize()
            outs[label + "_us"] = e0.elapsed_time(e1) / 20 * 1e3

        d = (outs["multipass"].float() - outs["pg44"].float()).abs()
        rel = (d.max() / outs["pg44"].float().abs().max().clamp_min(1e-6)).item()
        ok = torch.allclose(outs["multipass"], outs["pg44"], rtol=2e-3, atol=2e-3)
        worst = max(worst, rel)
        print(f"m={m:<3} K={K} N={N}")
        print(f"  multipass {outs['multipass_us']:8.1f} us   pg_44 {outs['pg44_us']:8.1f} us"
              f"   -> {outs['pg44_us']/outs['multipass_us']:.2f}x")
        print(f"  max|diff| {d.max().item():.6f}  rel {rel:.2e}  allclose(rtol=2e-3) = {ok}")
        del x, b, bs1, ws, outs
        torch.cuda.empty_cache()

    print(f"\nworst relative deviation: {worst:.2e}")
    print("VERDICT:", "PASS - the two paths agree" if worst < 2e-2 else "FAIL - do not ship")


if __name__ == "__main__":
    main()
