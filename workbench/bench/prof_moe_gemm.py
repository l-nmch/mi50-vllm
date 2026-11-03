#!/usr/bin/env python3
"""prof_moe_gemm.py — time the gfx906 W4A16 MoE GEMM at PRODUCTION decode geometry, in isolation.

Why: the MoE bucket is 43-45 % of the step and the expert GEMM is 200-600 us/call in the in-code sweep.
Before proposing a rewrite we need (a) the actual cost at OUR geometry and (b) how far it is from a
bandwidth roofline. If it is near roofline, a rewrite cannot help and the win must come from elsewhere.

Production geometry (from config.json + the launcher):
    hidden K = 2560, moe_intermediate = 640, top-10 of 512 experts, EP4 -> 128 local experts
    decode batch M = 4 (spec k=3 verify)  =>  em = M*topk = 40 slots
    gemm1 (w13): [K=2560] -> [N=2*640=1280]      per expert
    gemm2 (w2) : [K=640]  -> [N=2560]            per expert

Roofline model: at decode only the experts that actually receive tokens are read. With em=40 slots the
number of DISTINCT experts touched is min(40, em) here (worst case 40). Bytes per expert (4-bit, gs128):

    w13: K*N/2 = 2560*1280/2 = 1.64 MB   + scales K/128*N*2 = 20*1280*2 = 51 KB
    w2 : K*N/2 =  640*2560/2 = 0.82 MB   + scales  5*2560*2 = 26 KB

So gemm1 routed traffic ~= distinct_experts * 1.69 MB, gemm2 ~= distinct_experts * 0.85 MB.
MI50 32 GB HBM: ~1 TB/s peak, ~750-850 GB/s realistically achievable.

Run inside the serving image with /dev/kfd and /dev/dri.
"""
import torch
import time

from vllm import _custom_ops as ops

K1, N1 = 2560, 1280      # gemm1: hidden -> 2*moe_inter
K2, N2 = 640, 2560       # gemm2: moe_inter -> hidden
E = 128                  # local experts (EP4 of 512)
GS = 128
M, TOPK = 4, 10
EM = M * TOPK
REPS = 30
HBM_GBPS = 800.0         # conservative effective bandwidth for the roofline


def make(K, N, block_m):
    dev = "cuda"
    w = torch.randint(-2**31, 2**31 - 1, (E, K // 8, N), dtype=torch.int32, device=dev)
    sc = torch.rand((E, K // GS, N), dtype=torch.float16, device=dev) + 0.5
    padded = ((EM + block_m - 1) // block_m) * block_m
    sorted_ids = torch.full((padded,), EM, dtype=torch.int32, device=dev)
    sorted_ids[:EM] = torch.arange(EM, dtype=torch.int32, device=dev) % M
    expert_ids = torch.arange(padded // block_m, dtype=torch.int32, device=dev) % E
    n_post = torch.tensor([padded], dtype=torch.int32, device=dev)
    x = torch.randn((M, K), dtype=torch.float16, device=dev)
    out = torch.zeros((padded, N), dtype=torch.float16, device=dev)
    topw = torch.empty(0, dtype=torch.float32, device=dev)
    return dict(w=w, sc=sc, x=x, out=out, s=sorted_ids, e=expert_ids, n=n_post, tw=topw, padded=padded)


def timeit(t, block_m, reps=REPS):
    def call():
        ops.moe_gptq_gemm_gfx906(
            t["x"], t["out"], t["w"], t["sc"], None, t["tw"],
            t["s"], t["e"], t["n"], TOPK, block_m, False, 0, 0,
        )
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e6


def per_expert_bytes(K, N):
    return K * N / 2 + (K // GS) * N * 2


def main():
    print(f"geometry: E={E} K/N=({K1},{N1}) and ({K2},{N2}) em={EM} topk={TOPK} M={M} reps={REPS}")
    print(f"roofline assumed HBM = {HBM_GBPS:.0f} GB/s effective\n")
    for label, (K, N) in (("gemm1 w13", (K1, N1)), ("gemm2 w2 ", (K2, N2))):
        be = per_expert_bytes(K, N)
        for block_m in (1, 2, 4):
            t = make(K, N, block_m)
            try:
                us = timeit(t, block_m)
            except Exception as ex:
                print(f"{label} block_m={block_m}: FAILED {type(ex).__name__}: {ex}")
                continue
            routed_mb = EM * be / 1e6
            eff_roof_us = routed_mb * 1e6 / (HBM_GBPS * 1e3)   # MB / (GB/s) -> us
            print(f"{label} block_m={block_m}: {us:8.1f} us   routed={routed_mb:6.1f} MB   "
                  f"roofline={eff_roof_us:6.1f} us   ratio={us/eff_roof_us:5.2f}x   "
                  f"eff_bw={routed_mb/1e3/(us/1e6):6.0f} GB/s")
            del t
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
