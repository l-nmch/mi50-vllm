#!/usr/bin/env python3
"""align_probe.py — offline numeric alignment probe: stock dot4 MLP path vs the megakernel MLP op.
Layer-0 of the real checkpoint, identical weights (the fork's own col-requant layouts),
identical b8 vectors. Stock path mirrors _dot4_apply_body(SINGLE_LAYOUT): dot4_gemv (M<=8).
Run inside the vllm image. Env: VLLM_GFX906_DOT4=col MGK_LIB=/wt/vllm/gfx906_mgk/libmgk_serve.so
"""
import ctypes, json, os
import torch
torch.set_grad_enabled(False)

MODE = os.environ.get("VLLM_GFX906_DOT4", "col")
MODEL = os.environ.get("MODEL", "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR")
LAYER = int(os.environ.get("ALIGN_LAYER", "0"))
DEV = "cuda"
GS = 128
assert MODE == "col"

lib = ctypes.CDLL(os.environ.get("VLLM_GFX906_DOT4_LIB", "/usr/local/lib/dot4_serve.so"))
for pre in ("dot4_gemm_", "dot4_pg_"):
    for nm in ("44", "84", "48", "88", "168"):
        f = getattr(lib, pre + nm, None)
        if f is not None:
            f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
lib.dot4_gemv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

mgkl = ctypes.CDLL(os.environ["MGK_LIB"])
mgkl.mgk_mlp_launch.restype = ctypes.c_int
mgkl.mgk_mlp_launch.argtypes = [ctypes.c_void_p] * 18

def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def act_quant(x):
    M, K = x.shape
    aq = torch.empty(M, K, dtype=torch.int8, device=x.device)
    asc = torch.empty(M, dtype=torch.float16, device=x.device)
    lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
    return aq, asc

def gemv(aq, b, asc, bs, out, M, N, K):
    lib.dot4_gemv(aq.data_ptr(), b.data_ptr(), asc.data_ptr(), bs.data_ptr(),
                  out.data_ptr(), M, N, K, stream())

def build_layout(wq, ws, gs=GS):
    """Replicates exllama._build_dot4_layout col-mode (per-column requant)."""
    K, N = wq.shape[0] * 4, wq.shape[1]
    assert K % gs == 0 and K % 4 == 0 and N >= 32, (K, N)
    w_i8 = (wq.view(torch.int8).reshape(wq.shape[0], N, 4)
              .permute(0, 2, 1).contiguous().reshape(K, N).sub_(128))
    ws_rep = ws.repeat_interleave(gs, dim=0).float()
    CH = 1024
    col_amax = torch.zeros(N, dtype=torch.float32, device=w_i8.device)
    for k0 in range(0, K, CH):
        k1 = min(k0 + CH, K)
        dq = w_i8[k0:k1].float() * ws_rep[k0:k1]
        col_amax = torch.maximum(col_amax, dq.abs().amax(dim=0))
        del dq
    col_scale = (col_amax / 127.0).clamp_min(1e-12).to(torch.float16)
    b_nk = torch.empty(N, K, dtype=torch.int8, device=w_i8.device)
    inv = 1.0 / col_scale.float()
    for k0 in range(0, K, CH):
        k1 = min(k0 + CH, K)
        dq = w_i8[k0:k1].float() * ws_rep[k0:k1]
        b_nk[:, k0:k1] = torch.round(dq * inv).clamp_(-127, 127).to(torch.int8).t()
        del dq
    return b_nk, col_scale

from safetensors import safe_open
_idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
def load(name):
    with safe_open(f"{MODEL}/{_idx[name]}", framework="pt", device="cpu") as f:
        return f.get_tensor(name)

L = f"model.language_model.layers.{LAYER}.mlp"
R = int(os.environ.get("RANK", "0"))
TP = int(os.environ.get("TP", "4"))
I = 17408 // TP          # per-rank intermediate (4352 at TP4)
gate_q, up_q = load(f"{L}.gate_proj.qweight"), load(f"{L}.up_proj.qweight")
gate_s, up_s = load(f"{L}.gate_proj.scales"), load(f"{L}.up_proj.scales")
dn_q, dn_s = load(f"{L}.down_proj.qweight"), load(f"{L}.down_proj.scales")
# TP4 replication of vLLM sharding: column-parallel gate/up split on OUTPUT (N),
# row-parallel down split on INPUT (K -> packed qweight rows / scales rows).
gate_q, up_q = gate_q[:, R*I:(R+1)*I], up_q[:, R*I:(R+1)*I]
gate_s, up_s = gate_s[:, R*I:(R+1)*I], up_s[:, R*I:(R+1)*I]
dn_q = dn_q[R*(I//4):(R+1)*(I//4), :]
dn_s = dn_s[R*(I//GS):(R+1)*(I//GS), :]
gu_q = torch.cat([gate_q, up_q], dim=1).to(DEV)
gu_s = torch.cat([gate_s, up_s], dim=1).to(DEV)
dn_q = dn_q.to(DEV)
dn_s = dn_s.to(DEV)
print("rank", R, "shapes:", tuple(gu_q.shape), tuple(gu_s.shape), tuple(dn_q.shape), tuple(dn_s.shape), flush=True)

gu_b, gu_bs = build_layout(gu_q, gu_s)    # linear [8704,5120] i8, [8704] f16
dn_b, dn_bs = build_layout(dn_q, dn_s)    # linear [5120,4352] i8, [5120] f16
# stock kernels read B TILED [K/16][N][16] (dot4_gemv.cu / dot4_serve.cu contract);
# our megakernel reads the linear [N,K] form (mlp_op._to_nk converts to this).
def tiled(b, N, K):
    return b.reshape(N, K // 16, 16).permute(1, 0, 2).contiguous()
gu_bt = tiled(gu_b, 8704, 5120)
dn_bt = tiled(dn_b, 5120, 4352)
print("layout built (linear + tiled)", flush=True)

TB, HID, MGU, MG = 8, 5120, 8704, 4352
torch.manual_seed(7)
x = (torch.randn(TB, HID, device=DEV) * torch.linspace(0.5, 8.0, TB, device=DEV).view(-1, 1)).to(torch.float16)

# ---------- stock path ----------
aq, asc = act_quant(x)
gu_out = torch.empty(TB, MGU, dtype=torch.float16, device=DEV)
gemv(aq, gu_bt, asc, gu_bs, gu_out, TB, MGU, HID)
g_, u_ = gu_out[:, :MG].float(), gu_out[:, MG:].float()
y16 = (g_ * torch.sigmoid(g_) * u_).to(torch.float16)
aq2, asc2 = act_quant(y16)
dn_out = torch.empty(TB, HID, dtype=torch.float16, device=DEV)
gemv(aq2, dn_bt, asc2, dn_bs, dn_out, TB, HID, MG)
torch.cuda.synchronize()

# ---------- our op (fused, TB=8) ----------
f32, i8, i32 = torch.float32, torch.int8, torch.int32
tmp8 = torch.empty(TB, HID, dtype=f32, device=DEV)
xq = torch.empty(TB, HID, dtype=i8, device=DEV)
gu8 = torch.empty(TB, MGU, dtype=f32, device=DEV)
y8 = torch.empty(TB, HID, dtype=f32, device=DEV)
pq8 = torch.empty(TB, MG, dtype=i8, device=DEV)
xs16 = torch.empty(TB * (HID // 16), dtype=i32, device=DEV)
xsp16 = torch.empty(TB * ((MG + 15) // 16), dtype=i32, device=DEV)
s_a = torch.empty(TB, dtype=f32, device=DEV)
s_pq = torch.empty(TB, dtype=f32, device=DEV)
wgu_s = gu_bs.to(torch.float32).unsqueeze(0).expand(HID // GS, -1).contiguous()
wdn_s = dn_bs.to(torch.float32).unsqueeze(0).expand(MG // GS, -1).contiguous()
wgu_z = torch.zeros(HID // GS, MGU, dtype=i8, device=DEV)
wdn_z = torch.zeros(MG // GS, HID, dtype=i8, device=DEV)
tmp8.copy_(x)
e = mgkl.mgk_mlp_launch(tmp8.data_ptr(), None, tmp8.data_ptr(), xq.data_ptr(),
    gu_b.data_ptr(), wgu_z.data_ptr(), wgu_s.data_ptr(),
    dn_b.data_ptr(), wdn_z.data_ptr(), wdn_s.data_ptr(),
    gu8.data_ptr(), y8.data_ptr(), pq8.data_ptr(), xs16.data_ptr(), xsp16.data_ptr(),
    s_a.data_ptr(), s_pq.data_ptr(), stream())
torch.cuda.synchronize()
print("mgk launch rc:", e, flush=True)

def rep(nm, a, b):
    a32, b32 = a.float(), b.float()
    d = (a32 - b32).abs()
    rms = d.pow(2).mean().sqrt().item()
    ref = b32.abs().mean().item() + 1e-9
    eq = (a.half() == b.half()).float().mean().item() * 100
    print(f"{nm}: max|d|={d.max().item():.6g} mean|d|={d.mean().item():.6g} rms={rms:.6g} "
          f"rel_rms={rms/ref:.4g} bitequal_f16={eq:.2f}% |ref|mean={ref:.4g}", flush=True)

rep("gu  (ours vs stock)", gu8, gu_out.float())
rep("out (ours vs stock)", y8, dn_out.float())

# ---------- ground truth: exact fp32 dequant of the same checkpoint tensors ----------
def dequant_ref(wq, ws, gs=GS):
    K, N = wq.shape[0] * 4, wq.shape[1]
    w_i8 = (wq.view(torch.int8).reshape(wq.shape[0], N, 4)
              .permute(0, 2, 1).contiguous().reshape(K, N).float().sub_(128.0))
    ws_rep = ws.repeat_interleave(gs, dim=0).float()
    return w_i8 * ws_rep            # [K, N] fp32
Wgu = dequant_ref(gu_q, gu_s)
Wdn = dequant_ref(dn_q, dn_s)
gu_ref = (x.float() @ Wgu).half()                       # [8, 8704] f16
rep("gu  (stock vs TRUTH)", gu_out.float(), gu_ref.float())
rep("gu  (ours  vs TRUTH)", gu8, gu_ref.float())
y_ref = y16.float()
dn_ref = (y_ref @ Wdn).half()                           # [8, 5120] f16
rep("out (stock vs TRUTH)", dn_out.float(), dn_ref.float())
rep("out (ours  vs TRUTH)", y8, dn_ref.float())
c = torch.nn.functional.cosine_similarity(y8.flatten().unsqueeze(0),
                                          dn_out.float().flatten().unsqueeze(0)).item()
print(f"out cosine={c:.8f}", flush=True)
print("ALIGN_PROBE_DONE", flush=True)
