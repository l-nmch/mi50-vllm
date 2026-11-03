#!/usr/bin/env python3
"""probe_moe_atomics.py — does the gfx906 W4A16 MoE GEMM store its output or atomic-add into it?

Why it matters: the MoE path calls `w1_out.zero_()` / `output.zero_()` before each GEMM, which is only
necessary if the kernel ATOMIC-ADDS partial K-splits. Float atomic accumulation order is not
deterministic, and this stack measurably is not run-to-run deterministic (see bench/det_test.py).

The test is unambiguous with ZERO weights:
  * expected output with zero weights = 0
  * pre-fill the output with a sentinel (e.g. 7.0)
  * call the kernel ONCE
      -> output == 0.0     => the kernel STORES   (no atomics; zeroing would be unnecessary)
      -> output ~= 7.0     => the kernel ADDS     (atomic accumulation; zeroing is load-bearing and
                                                   accumulation order is a plausible non-determinism source)

Run inside the serving image with /dev/kfd and /dev/dri.
"""
import torch

from vllm import _custom_ops as OPS   # the module the MoE forward actually calls (not torch.ops._rocm_C)
K, N, E, GS = 256, 128, 1, 128          # K must be a multiple of 8 (packed words) and of GS for scales
M, TOPK, BLOCK_M = 1, 1, 1
SENTINEL = 7.0


def build(block_m):
    dev = "cuda"
    # packed int4 weights, all zero (zero point 8 => nibble 0x8 means dequant 0*scale = 0).
    # 0x88888888 = 2290649224 overflows int32, so use the signed equivalent (0x88888888 - 2^32).
    ZERO_WORD = -2004318072
    w = torch.full((E, K // 8, N), ZERO_WORD, dtype=torch.int32, device=dev)
    # one scale plane per GS block, uniformly 1.0
    sc = torch.ones((E, K // GS, N), dtype=torch.float16, device=dev)
    x = torch.zeros((M, K), dtype=torch.float16, device=dev)
    # real decode geometry: em = M*TOPK slots, padded up to a multiple of block_m, one expert block per tile
    em = M * TOPK
    padded = ((em + block_m - 1) // block_m) * block_m
    sorted_ids = torch.full((padded,), em, dtype=torch.int32, device=dev)
    sorted_ids[:em] = torch.arange(em, dtype=torch.int32, device=dev) % M
    expert_ids = torch.zeros((padded // block_m,), dtype=torch.int32, device=dev)
    n_post = torch.tensor([padded], dtype=torch.int32, device=dev)
    out = torch.full((padded, N), SENTINEL, dtype=torch.float16, device=dev)
    topk_w = torch.empty(0, dtype=torch.float32, device=dev)
    return dict(w=w, sc=sc, x=x, sorted_ids=sorted_ids, expert_ids=expert_ids,
                n_post=n_post, out=out, topw=topk_w, em=em)


def call(t, block_m):
    OPS.moe_gptq_gemm_gfx906(
        t["x"], t["out"], t["w"], t["sc"], None, t["topw"],
        t["sorted_ids"], t["expert_ids"], t["n_post"],
        TOPK, block_m, False, 0, 0,
    )
    torch.cuda.synchronize()


def main():
    for block_m in (1, 2, 4):
        t = build(block_m)
        before = t["out"].clone()
        try:
            call(t, block_m)
        except Exception as ex:
            print(f"block_m={block_m}: CALL FAILED {type(ex).__name__}: {ex}")
            continue
        after = t["out"]
        row = after[0]
        zero_rows = int((row == 0).all().item()) if row.numel() else 0
        uniq = torch.unique(after).flatten()[:5].tolist()
        verdict = ("STORES (output replaced; no atomics at this shape)"
                   if torch.allclose(row.float(), torch.zeros_like(row.float()), atol=1e-3)
                   else "ADDS (sentinel survived => atomic accumulation)")
        print(f"block_m={block_m}: before={SENTINEL} first_row_after={row[:4].tolist()} "
              f"distinct_values={uniq} -> {verdict}")
        del before
    print("\nNOTE: zero weights mean the arithmetic result is 0, so any non-zero output can only come "
          "from accumulation into the pre-filled buffer.")


if __name__ == "__main__":
    main()
