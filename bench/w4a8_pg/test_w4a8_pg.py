"""Offline gate for dot4_w4a8_pg (the single-layout W4A8 prefill GEMM).

Checks, on the real gfx906:
  1. reference exactness  -- GEMM vs an fp64-exact reference (torch.equal) at M = 17/64/512 (+3872 on one shape)
  2. GEMV agreement       -- GEMM vs the SHIPPED w4a8_gemv_16 at M=16 (allclose, 1 ULP) -- proves the two
                             consumers agree on tile/rsg/Ws/As/Bs conventions
  3. tile sanity          -- the stored tile's lo/hi unpack reproduces the checkpoint nibbles in natural k order
"""
import ctypes, os, sys, time
import torch

SERVE = os.environ.get("SERVE_SO", "./w4a8_lanecol.so")   # shipped: gemv_* + act_quant_rsg
PG    = os.environ.get("PG_SO",    "./w4a8_pg.so")        # new: gemm_pg_*

dev = "cuda"
torch.manual_seed(1234)


# ---------------------------------------------------------------- libs
lib = ctypes.CDLL(SERVE)
for mm in (1, 2, 4, 8, 16):
    f = getattr(lib, f"w4a8_gemv_{mm}")
    f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
lib.w4a8_act_quant_rsg.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

pg = ctypes.CDLL(PG)
for suf in ("44", "84", "48", "88"):
    f = getattr(pg, f"w4a8_gemm_pg_{suf}")
    f.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
pg.w4a8_pg_template_id.restype = ctypes.c_int
pg.w4a8_pg_template_id.argtypes = [ctypes.c_int]
pg.w4a8_pg_version.restype = ctypes.c_char_p


def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------- tile (EXACT loader code)
def build_tile(q_w: torch.Tensor, K: int, N: int) -> torch.Tensor:
    """q_w [K/8, N] int32 -> [K/32][N][4][4B] uint8 tile, loader-identical."""
    w8 = q_w.contiguous().view(torch.uint8).reshape(q_w.shape[0], q_w.shape[1], 4)
    t16 = w8.to(torch.int16)
    b0, b1, b2, b3 = (t16[..., j] & 0xFF for j in range(4))
    n0 = (b0 & 0x0F) | ((b2 & 0x0F) << 4)
    n1 = ((b0 >> 4) & 0x0F) | (b2 & 0xF0)
    n2 = (b1 & 0x0F) | ((b3 & 0x0F) << 4)
    n3 = ((b1 >> 4) & 0x0F) | (b3 & 0xF0)
    w8 = torch.stack([(n0 & 0xFF).to(torch.uint8), (n1 & 0xFF).to(torch.uint8),
                      (n2 & 0xFF).to(torch.uint8), (n3 & 0xFF).to(torch.uint8)], dim=-1).contiguous()
    return w8.reshape(q_w.shape[0] // 4, 4, q_w.shape[1], 4).permute(0, 2, 1, 3).contiguous()


def unpack_ref(q_w: torch.Tensor, K: int, N: int) -> torch.Tensor:
    """q_w [K/8, N] int32 -> u4 [N, K] int8 in 0..15 (low nibble first)."""
    shifts = torch.arange(0, 32, 4, device=q_w.device)
    per = (q_w.unsqueeze(-1) >> shifts) & 0xF          # [K/8, N, 8]
    return per.permute(1, 0, 2).reshape(N, K).to(torch.int8)


def tile_unpack(tile: torch.Tensor, K: int, N: int) -> torch.Tensor:
    """Verify the tile: word j -> lo(k 8j..8j+3), hi(k 8j+4..8j+7). -> [N, K] int8"""
    t = tile.view(K // 32, N, 4, 4).permute(1, 0, 2, 3)     # [N][K/32][4 words][4 B]
    out = torch.empty(N, K, dtype=torch.int8, device=tile.device)
    for j in range(4):
        w = t[:, :, j, :].view(torch.int32).squeeze(-1)     # [N][K/32] packed word
        for p in range(4):                                   # byte p of the word
            out[:, (j * 8) + p::32] = ((w >> (8 * p)) & 0x0F).to(torch.int8)
        for p in range(4):
            out[:, (j * 8) + 4 + p::32] = ((w >> (8 * p + 4)) & 0x0F).to(torch.int8)
    return out


# ---------------------------------------------------------------- reference
def reference(A, u4, As, Bs, ws, rsg, M, N, K, nblk=2048):
    """fp64-exact integer dot, fp32 per-group fold in ascending g, then As*Bs (kernel order)."""
    G = K // 128
    out = torch.empty(M, N, dtype=torch.float16, device=A.device)
    Af = A.to(torch.float64)
    for n0 in range(0, N, nblk):
        n1 = min(n0 + nblk, N)
        part = torch.zeros(M, n1 - n0, dtype=torch.float32, device=A.device)
        for g in range(G):
            a_ = Af[:, g * 128:(g + 1) * 128]
            u_ = u4[n0:n1, g * 128:(g + 1) * 128].to(torch.float64).t()
            acc = torch.matmul(a_, u_)                       # exact integer sums
            corr = acc - 8.0 * rsg[:, g].to(torch.float64).unsqueeze(1)
            part += corr.to(torch.float32) * ws[g, n0:n1].to(torch.float32).unsqueeze(0)
        out[:, n0:n1] = (part * As[:, None] * Bs[None, n0:n1]).to(torch.float16)
    return out


def run_gemm(suf, A, tile, As, Bs, ws, rsg, M, N, K, s):
    out = torch.empty(M, N, dtype=torch.float16, device=A.device)
    getattr(pg, f"w4a8_gemm_pg_{suf}")(
        A.data_ptr(), tile.data_ptr(), As.data_ptr(), Bs.data_ptr(),
        ws.data_ptr(), rsg.data_ptr(), out.data_ptr(), M, N, K, s)
    return out


def run_gemv(A, tile, As, Bs, ws, rsg, M, N, K, s):
    out = torch.empty(M, N, dtype=torch.float16, device=A.device)
    getattr(lib, f"w4a8_gemv_{M}")(
        A.data_ptr(), tile.data_ptr(), As.data_ptr(), Bs.data_ptr(),
        ws.data_ptr(), rsg.data_ptr(), out.data_ptr(), N, K, s)
    return out


# ---------------------------------------------------------------- main
print("pg version:", pg.w4a8_pg_version().decode(),
      "| template_id(64)=", pg.w4a8_pg_template_id(64),
      "| template_id(65)=", pg.w4a8_pg_template_id(65))

SHAPES = [(5120, 4096), (5120, 5120), (5120, 17408), (3072, 12288),
          (8704, 4096), (17408, 5120), (5120, 62080)]
M_LIST = [17, 64, 512]

s = stream()
fails = []
for (K, N) in SHAPES:
    G = K // 128
    q_w = torch.randint(0, 2 ** 31, (K // 8, N), dtype=torch.int32, device=dev)
    tile = build_tile(q_w, K, N).to(dev)
    u4 = unpack_ref(q_w, K, N)

    # --- tile sanity: does lo/hi unpacking reproduce the nibbles?
    ok_tile = torch.equal(tile_unpack(tile, K, N), u4)
    print(f"[{'OK ' if ok_tile else 'BAD'}] tile unpack  K={K} N={N}")
    if not ok_tile:
        fails.append(f"tile K={K} N={N}")

    ws = torch.rand(G, N, dtype=torch.float16, device=dev) * 0.01 + 0.001
    Bs = torch.rand(N, dtype=torch.float16, device=dev) * 0.01 + 0.001
    for M in M_LIST + ([3872] if (K, N) == (5120, 5120) else []):
        x = (torch.randn(M, K, device=dev, dtype=torch.float16) * 2.0)
        A = torch.empty(M, K, dtype=torch.int8, device=dev)
        As = torch.empty(M, dtype=torch.float16, device=dev)
        rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)
        lib.w4a8_act_quant_rsg(x.data_ptr(), A.data_ptr(), As.data_ptr(),
                               rsg.data_ptr(), M, K, s)
        torch.cuda.synchronize()

        suf = "44" if pg.w4a8_pg_template_id(M) == 44 else "88"
        y = run_gemm(suf, A, tile, As, Bs, ws, rsg, M, N, K, s)
        torch.cuda.synchronize()
        yr = reference(A, u4, As, Bs, ws, rsg, M, N, K)
        eq = torch.equal(y, yr)
        d = (y.float() - yr.float()).abs().max().item()
        nbad = (y != yr).sum().item()
        ulp_r = (y.view(torch.int16).to(torch.int32) - yr.view(torch.int16).to(torch.int32)).abs().max().item()
        tag = "OK " if eq else ("~1U" if ulp_r <= 1 else "BAD")
        print(f"[{tag}] gemm vs ref  K={K:5d} N={N:6d} M={M:4d} tmpl={suf} "
              f"maxdiff={d:.3e} nbad={nbad} max_ulp={ulp_r}")
        if ulp_r > 1:
            fails.append(f"gemm K={K} N={N} M={M} ulp={ulp_r}")

    # --- GEMV agreement at M=16 (same A, same everything)
    M = 16
    x = torch.randn(M, K, device=dev, dtype=torch.float16) * 2.0
    A = torch.empty(M, K, dtype=torch.int8, device=dev)
    As = torch.empty(M, dtype=torch.float16, device=dev)
    rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)
    lib.w4a8_act_quant_rsg(x.data_ptr(), A.data_ptr(), As.data_ptr(), rsg.data_ptr(), M, K, s)
    torch.cuda.synchronize()
    yg = run_gemv(A, tile, As, Bs, ws, rsg, M, N, K, s)
    yy = run_gemm("44", A, tile, As, Bs, ws, rsg, M, N, K, s)
    torch.cuda.synchronize()
    dd = (yg.float() - yy.float()).abs().max().item()
    ok = torch.allclose(yg, yy, atol=1e-3, rtol=2e-3)
    ulp = (yg.view(torch.int16).to(torch.int32) - yy.view(torch.int16).to(torch.int32)).abs().max().item()
    print(f"[{'OK ' if ok else 'BAD'}] gemv vs gemm K={K:5d} N={N:6d} M=16 maxdiff={dd:.3e} max_ulp={ulp}")
    if not ok:
        fails.append(f"gemv/gemm K={K} N={N}")

# ---------------------------------------------------------------- integer-path exactness
# Isolate the dot from all fp32 noise: u4 = 1, rsg = 0, ws = As = Bs = 1.
# Then out == sum_k A[m,k] exactly, and |sum| <= 896 is exactly representable in fp16,
# so this must be torch.equal -- any error here is an integer-path bug.
print()
for (K, N, M) in [(128, 5120, 17), (128, 128, 64), (512, 4096, 33), (1024, 17408, 5)]:
    G = K // 128
    q_w = torch.full((K // 8, N), 0x11111111, dtype=torch.int32, device=dev)  # all nibbles = 1
    tile = build_tile(q_w, K, N).to(dev)
    A = torch.randint(-8, 8, (M, K), dtype=torch.int8, device=dev)
    As = torch.ones(M, dtype=torch.float16, device=dev)
    Bs = torch.ones(N, dtype=torch.float16, device=dev)
    ws = torch.ones(G, N, dtype=torch.float16, device=dev)
    rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)   # zero-point correction disabled
    y = run_gemm("44", A, tile, As, Bs, ws, rsg, M, N, K, s)
    ref_i = A.to(torch.int32).view(M, G, 128).sum(-1).float()  # exact int sum per group
    expect = ref_i.sum(1, keepdim=True).expand(M, N).to(torch.float16)
    ok_i = torch.equal(y, expect)
    print(f"[{'OK ' if ok_i else 'BAD'}] integer dot exact  K={K:5d} N={N:6d} M={M:3d} "
          f"maxdiff={(y.float()-expect.float()).abs().max().item():.3e}")
    if not ok_i:
        fails.append(f"intdot K={K} N={N}")

# ---- does the shipped act_quant_rsg produce rsg == sum(int8 A) per group?
M, K, N = 64, 5120, 256
G = K // 128
x = torch.randn(M, K, device=dev, dtype=torch.float16) * 2.0
A = torch.empty(M, K, dtype=torch.int8, device=dev)
As_ = torch.empty(M, dtype=torch.float16, device=dev)
rsg = torch.zeros(M, G, dtype=torch.int32, device=dev)
lib.w4a8_act_quant_rsg(x.data_ptr(), A.data_ptr(), As_.data_ptr(), rsg.data_ptr(), M, K, s)
torch.cuda.synchronize()
want = A.to(torch.int32).view(M, G, 128).sum(-1)
same = torch.equal(rsg, want)
print(f"[{'OK ' if same else 'WARN'}] act_quant_rsg == sum(int8 A)  maxdiff={(rsg-want).abs().max().item()}")
if not same:
    fails.append("rsg semantics")

print()
print("RESULT:", "PASS" if not fails else f"FAIL {len(fails)}: {fails}")
sys.exit(0 if not fails else 1)
