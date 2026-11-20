"""Head-to-head on the REAL shape: CUR vs V1 (launch_bounds+acc-late+tied asm) vs V2 (packed sB)
vs the W8A8 REFERENCE measured for the first time with its correct 5-pointer signature."""
import ctypes, os, time
import torch

CUR   = os.environ.get("CUR_SO", "./w4a8_pg.so")
VAR   = os.environ.get("VAR_SO", "./w4a8_pg_variants.so")
REF   = os.environ.get("REF_SO", "./dot4_serve.so")
dev = "cuda"
torch.manual_seed(5)

cur = ctypes.CDLL(CUR); var = ctypes.CDLL(VAR); ref = ctypes.CDLL(REF)
for suf in ("44", "84", "48", "88"):
    getattr(cur, f"w4a8_gemm_pg_{suf}").argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*3 + [ctypes.c_void_p]
for pre in ("pg_v1_", "pg_v2_"):
    for suf in ("44", "84", "88"):
        getattr(var, f"{pre}{suf}").argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*3 + [ctypes.c_void_p]
# REFERENCE: 5 pointers only (A,B,As,Bs,C) — this is what the earlier bench got wrong
for suf in ("44", "84", "88"):
    getattr(ref, f"dot4_pg_{suf}").argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_pvoid if False else ctypes.c_void_p]

s = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def timeit(fn, iters=5):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3

for (M, K, N) in [(2048, 5120, 8704), (512, 5120, 17408)]:
    G = K // 128
    aqp  = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
    tile = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
    tile8= torch.randint(-127, 127, (K // 16, N, 16), dtype=torch.int8, device=dev)
    asc  = torch.ones(M, dtype=torch.float16, device=dev) * 0.01
    bs   = torch.ones(N, dtype=torch.float16, device=dev)
    ws   = torch.ones(G, N, dtype=torch.float16, device=dev) * 0.01
    rsg  = torch.zeros(M, G, dtype=torch.int32, device=dev)
    C    = torch.empty(M, N, dtype=torch.float16, device=dev)
    tmac = M * K * N / 1e6
    rows = []
    for name, lib, pre, suf, nptr in (
        ("CUR 88 (shipped)", cur, "w4a8_gemm_pg_", "88", 7),
        ("V1  44", var, "pg_v1_", "44", 7), ("V1  84", var, "pg_v1_", "84", 7), ("V1  88", var, "pg_v1_", "88", 7),
        ("V2  44 (packed)", var, "pg_v2_", "44", 7), ("V2  84 (packed)", var, "pg_v2_", "84", 7),
        ("V2  88 (packed)", var, "pg_v2_", "88", 7),
        ("REF 44 (W8A8)", ref, "dot4_pg_", "44", 5), ("REF 84 (W8A8)", ref, "dot4_pg_", "84", 5),
        ("REF 88 (W8A8)", ref, "dot4_pg_", "88", 5),
    ):
        fn = getattr(lib, pre + suf)
        t = tile8 if nptr == 5 else tile
        try:
            # NOTE the reference's 4th pointer is the PER-GROUP scale [K/128][N] (= our Ws),
            # not a per-column scale -- passing an [N] array runs 40x*N out of bounds.
            args = ([aqp.data_ptr(), t.data_ptr(), asc.data_ptr(), ws.data_ptr(), C.data_ptr(), M, N, K, s]
                    if nptr == 5 else
                    [aqp.data_ptr(), t.data_ptr(), asc.data_ptr(), bs.data_ptr(), ws.data_ptr(),
                     rsg.data_ptr(), C.data_ptr(), M, N, K, s])
            ms = timeit(lambda: fn(*args))
            rows.append((ms, f"{name:18s} {ms:8.2f} ms  {tmac/ms/1000:6.2f} TMAC/s"))
        except Exception as e:
            rows.append((9e9, f"{name:18s} FAILED {e}"))
        torch.cuda.synchronize()
    print(f"\n=== M={M} K={K} N={N}")
    for _, line in sorted(rows):
        print("   " + line)
