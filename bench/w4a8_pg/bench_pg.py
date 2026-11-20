"""Head-to-head: dot4_w4a8_pg (mine) vs dot4_gemm_pg (shipped W8A8) on a real prefill shape."""
import ctypes, os, time
import torch

PG    = os.environ.get("PG_SO", "./w4a8_pg.so")
SERVE = os.environ.get("SERVE_SO", "./w4a8_lanecol.so")     # w4a8 act_quant_rsg
W8    = os.environ.get("W8_SO", "./dot4_serve.so")          # W8A8 gemm_pg + act_quant
dev = "cuda"

pg = ctypes.CDLL(PG)
for suf in ("44", "84", "48", "88"):
    getattr(pg, f"w4a8_gemm_pg_{suf}").argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
serve = ctypes.CDLL(SERVE)
serve.w4a8_act_quant_rsg.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
w8 = ctypes.CDLL(W8)
for suf in ("44", "84", "48", "88", "168"):
    getattr(w8, f"dot4_pg_{suf}").argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
w8.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

s = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
torch.manual_seed(3)

def timeit(fn, iters=5):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0     # ms

for (M, K, N) in [(2048, 5120, 8704), (3872, 5120, 8704), (512, 5120, 17408)]:
    G = K // 128
    tmac = M * K * N / 1e6                                  # million MACs
    # ---- W4A8 (mine)
    tile = torch.randint(0, 255, (K // 32, N, 16), dtype=torch.uint8, device=dev)
    asc = torch.ones(M, dtype=torch.float16, device=dev) * 0.01
    bs1 = torch.ones(N, dtype=torch.float16, device=dev)
    ws  = torch.ones(G, N, dtype=torch.float16, device=dev) * 0.01
    rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)
    aqp = torch.randint(-127, 127, (M, K), dtype=torch.int8, device=dev)
    out4 = torch.empty(M, N, dtype=torch.float16, device=dev)
    res = []
    for suf in ("44", "84", "48", "88"):
        o = torch.empty(M, N, dtype=torch.float16, device=dev)
        ms = timeit(lambda suf=suf, o=o: getattr(pg, f"w4a8_gemm_pg_{suf}")(
            aqp.data_ptr(), tile.data_ptr(), asc.data_ptr(), bs1.data_ptr(),
            ws.data_ptr(), rsg.data_ptr(), o.data_ptr(), M, N, K, s))
        res.append((suf, ms))
        del o
    print(f"M={M:5d} K={K} N={N}: " + "  ".join(f"<{a[0]},{a[1]}>={b:7.2f}ms" for a, b in
          [((sf[0], sf[1]), ms) for sf, ms in res]) + f"  best={min(res, key=lambda x: x[1])[1]:.2f}ms", flush=True)
    ms4 = min(res, key=lambda x: x[1])[1]
    print(f"      best {tmac/ms4/1000:6.2f} TMAC/s (25.4 TOPS ref would be {tmac/25.4e3:6.2f} ms)", flush=True)
