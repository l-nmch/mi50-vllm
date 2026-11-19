#!/usr/bin/env python3
"""Boot-style gate for the DEPLOYED library (/usr/local/lib/dot4_serve.so inside the image).

Compares the image's own `dot4_gemv` against the pre-change dispatch (`bench_gemv_lc` from a bench .so),
6 production shapes x M=1..8, torch.equal on the full output buffer. Also asserts the dispatch table by
calling the image's `dot4_gemv_template_id`, so a stale .so with an old dispatch fails closed.

  python3 gate_prodlib.py <prod_so> <bench_so_with_old_dispatch>
Exit 0 only if every cell is bit-exact AND the dispatch map matches.
"""
import ctypes, sys
import torch

PROD = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/lib/dot4_serve.so"
REF = sys.argv[2] if len(sys.argv) > 2 else "/w/build_v12/final.so"
SHAPES = [("qkv", 5120, 4096), ("o_proj", 3072, 5120), ("gate_up", 5120, 17408),
          ("down", 8704, 5120), ("gdn_in", 5120, 8192), ("gdn_out", 3072, 5120)]
vp = ctypes.c_void_p
NAME = {0: "<1,8>", 1: "<2,8>", 2: "IL<4,8>", 3: "<8,8>", 4: "<1,16>", 5: "<2,16>", 6: "<4,16>", 7: "<8,16>", 8: "<4,8>"}

prod = ctypes.CDLL(PROD)
ref = ctypes.CDLL(REF)
sig = [vp] * 5 + [ctypes.c_int] * 3 + [vp]
prod.dot4_gemv.argtypes = sig
ref.bench_gemv_lc.argtypes = [vp] * 5 + [ctypes.c_int] * 4 + [vp]
prod.dot4_gemv_template_id.argtypes = [ctypes.c_int, ctypes.c_int]
prod.dot4_gemv_template_id.restype = ctypes.c_int
stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

# --- dispatch table assertion
bad = []
for M in range(1, 9):
    for _, _, N in SHAPES:
        e = 0 if M <= 1 else 1 if M <= 2 else (2 if N >= 4096 else 8) if M <= 4 else 3
        g = prod.dot4_gemv_template_id(M, N)
        if g != e:
            bad.append((M, N, NAME.get(g, g), NAME[e]))
print("dispatch table:", "OK (32/32)" if not bad else f"WRONG {bad}")
print("  map @N=4096:", {M: NAME[prod.dot4_gemv_template_id(M, 4096)] for M in range(1, 9)})
print("  map @N=2048:", {M: NAME[prod.dot4_gemv_template_id(M, 2048)] for M in range(1, 9)}, "(TP4 qkv: slab <4,8>)")

# --- bit-exactness
fails = []
for op, K, N in SHAPES:
    for M in range(1, 9):
        A = torch.randint(-128, 127, (M, K), dtype=torch.int8, device="cuda")
        As = torch.rand(M, device="cuda", dtype=torch.float16) + 0.5
        B = torch.randint(-128, 127, (K, N), dtype=torch.int8, device="cuda")
        # canonical tiled layout [K/16][N][16B]
        Bt = B.view(K // 16, 16, N).permute(0, 2, 1).contiguous()
        Bs = torch.rand(N, device="cuda", dtype=torch.float16) + 0.5
        C1 = torch.empty((M, N), dtype=torch.float16, device="cuda")
        C2 = torch.empty((M, N), dtype=torch.float16, device="cuda")
        prod.dot4_gemv(A.data_ptr(), Bt.data_ptr(), As.data_ptr(), Bs.data_ptr(), C1.data_ptr(), M, N, K, stream)
        ref.bench_gemv_lc(A.data_ptr(), Bt.data_ptr(), As.data_ptr(), Bs.data_ptr(), C2.data_ptr(), M, N, K, 8, 1, stream)
        torch.cuda.synchronize()
        if not torch.equal(C1, C2):
            fails.append((op, M))
    print(f"  {op:9s} M=1..8 {'exact' if not [f for f in fails if f[0]==op] else 'MISMATCH'}", flush=True)

print(f"\nGATE: {len(SHAPES)*8} cells, {len(fails)} failures, dispatch {'OK' if not bad else 'WRONG'}"
      + (f" -> {fails}" if fails else " -> PASS"))
sys.exit(0 if (not fails and not bad) else 1)
