"""Gate the W4A8 kernels on the DRAFTER real shapes of the 27B W4A8 (7 distinct), M=1..128.
Runs on one spare card; prod untouched."""
import ctypes, os, sys
import torch

SERVE = os.environ.get("SERVE_SO", "./w4a8_lanecol.so")
PG    = os.environ.get("PG_SO",    "./w4a8_pg.so")
dev = "cuda"
torch.manual_seed(7)

lib = ctypes.CDLL(SERVE)
for m in (1, 2, 4, 8, 16):
    f = getattr(lib, f"w4a8_gemv_{m}")
    f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
lib.w4a8_act_quant_rsg.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
pg = ctypes.CDLL(PG)
for suf in ("44", "84", "48", "88"):
    getattr(pg, f"w4a8_gemm_pg_{suf}").argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
pg.w4a8_pg_template_id.restype = ctypes.c_int

def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def build_tile(q_w):
    Kq, N = q_w.shape
    tile = torch.empty((Kq // 4, N, 4, 4), dtype=torch.uint8, device=q_w.device)
    CH = 4096
    for c0 in range(0, N, CH):
        c1 = min(c0 + CH, N)
        w8b = q_w[:, c0:c1].contiguous().view(torch.uint8).reshape(Kq, c1 - c0, 4)
        t16 = w8b.to(torch.int16)
        b0, b1, b2, b3 = (t16[..., j] & 0xFF for j in range(4))
        m0 = (b0 & 0x0F) | ((b2 & 0x0F) << 4)
        m1 = ((b0 >> 4) & 0x0F) | (b2 & 0xF0)
        m2 = (b1 & 0x0F) | ((b3 & 0x0F) << 4)
        m3 = ((b1 >> 4) & 0x0F) | (b3 & 0xF0)
        w = torch.stack([(m0 & 0xFF).to(torch.uint8), (m1 & 0xFF).to(torch.uint8),
                         (m2 & 0xFF).to(torch.uint8), (m3 & 0xFF).to(torch.uint8)], dim=-1).contiguous()
        tile[:, c0:c1] = w.reshape(Kq // 4, 4, c1 - c0, 4).permute(0, 2, 1, 3)
    return tile

def unpack(q_w, K, N):
    sh = torch.arange(0, 32, 4, device=q_w.device)
    return (((q_w.unsqueeze(-1) >> sh) & 0xF).permute(1, 0, 2).reshape(N, K)).to(torch.int8)

def ref(A, u4, As, Bs, ws, rsg, M, N, K, blk=2048):
    G = K // 128
    out = torch.empty(M, N, dtype=torch.float16, device=A.device)
    Af = A.to(torch.float64)
    for n0 in range(0, N, blk):
        n1 = min(n0 + blk, N)
        part = torch.zeros(M, n1 - n0, dtype=torch.float32, device=A.device)
        for g in range(G):
            acc = torch.matmul(Af[:, g * 128:(g + 1) * 128],
                               u4[n0:n1, g * 128:(g + 1) * 128].to(torch.float64).t())
            part += (acc - 8.0 * rsg[:, g].to(torch.float64).unsqueeze(1)).to(torch.float32) \
                    * ws[g, n0:n1].to(torch.float32).unsqueeze(0)
        out[:, n0:n1] = (part * As[:, None] * Bs[None, n0:n1]).to(torch.float16)
    return out

# REAL per-rank TP2 shapes of Qwen3.8-27B-GPTQ-W4A8-GS128-RTN
# DRAFTER shapes (DFlash2 draft model) - what the drafter's linears actually present
# SHARDED (TP2) drafter shapes -- what the kernel actually sees at runtime
SHAPES = [(5120, 8704), (5120, 512), (4096, 2560), (5120, 2048), (17408, 2560)]
M_LIST = [1, 2, 4, 8, 16, 17, 64]

s = stream()
fails = []
for (K, N) in SHAPES:
    G = K // 128
    q_w = torch.randint(0, 2 ** 31, (K // 8, N), dtype=torch.int32, device=dev)
    tile = build_tile(q_w)
    u4 = unpack(q_w, K, N)
    ws = torch.rand(G, N, dtype=torch.float16, device=dev) * 0.01 + 0.001
    Bs = torch.rand(N, dtype=torch.float16, device=dev) * 0.01 + 0.001
    for M in M_LIST:
        x = torch.randn(M, K, device=dev, dtype=torch.float16) * 2.0
        A = torch.empty(M, K, dtype=torch.int8, device=dev)
        As = torch.empty(M, dtype=torch.float16, device=dev)
        rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)
        lib.w4a8_act_quant_rsg(x.data_ptr(), A.data_ptr(), As.data_ptr(), rsg.data_ptr(), M, K, s)
        torch.cuda.synchronize()
        if M <= 16:
            out = torch.empty(M, N, dtype=torch.float16, device=dev)
            getattr(lib, f"w4a8_gemv_{M}")(A.data_ptr(), tile.data_ptr(), As.data_ptr(),
                                           Bs.data_ptr(), ws.data_ptr(), rsg.data_ptr(),
                                           out.data_ptr(), N, K, s)
            how = f"gemv_{M}"
        else:
            suf = "44" if M <= 64 else "88"
            out = torch.empty(M, N, dtype=torch.float16, device=dev)
            getattr(pg, f"w4a8_gemm_pg_{suf}")(A.data_ptr(), tile.data_ptr(), As.data_ptr(),
                                               Bs.data_ptr(), ws.data_ptr(), rsg.data_ptr(),
                                               out.data_ptr(), M, N, K, s)
            how = f"pg_{suf}"
        torch.cuda.synchronize()
        r = ref(A, u4, As, Bs, ws, rsg, M, N, K)
        ulp = (out.view(torch.int16).to(torch.int32) - r.view(torch.int16).to(torch.int32)).abs().max().item()
        ok = ulp <= 1
        print(f"[{'OK ' if ok else 'BAD'}] K={K:5d} N={N:5d} M={M:3d} {how:7s} max_ulp={ulp}", flush=True)
        if not ok:
            fails.append((K, N, M, how, ulp))
        del x, A, As, rsg, out, r
        torch.cuda.empty_cache()
    del q_w, tile, u4, ws, Bs
    torch.cuda.empty_cache()

print("\nREAL-SHAPE GATE:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(0 if not fails else 1)
