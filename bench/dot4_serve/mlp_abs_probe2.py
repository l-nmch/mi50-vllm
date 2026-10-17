#!/usr/bin/env python3
"""mlp_abs_probe.py — absolute b8 MLP timing: stock dot4 path vs our fused megakernel op.
Same layer-0 weights (rank-0 TP4 shards), same b8 vectors, event-timed, 200 reps each.
Answers the standing absolute question: does the fused op beat stock's 2-GEMV MLP at b8?
"""
import ctypes, json, os, time
import torch
torch.set_grad_enabled(False)
MODE = os.environ.get("VLLM_GFX906_DOT4", "col"); assert MODE == "col"
MODEL = "/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR"
DEV = "cuda"; GS = 128
lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
lib.dot4_gemv.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_void_p]
lib.dot4_act_quant_f16.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*2 + [ctypes.c_void_p]
mgkl = ctypes.CDLL(os.environ["MGK_LIB"]); mgkl.mgk_mlp_launch.restype = ctypes.c_int
mgkl.mgk_mlp_launch.argtypes = [ctypes.c_void_p]*18
if hasattr(mgkl, "mgk_mlp_launch_glue"):
    mgkl.mgk_mlp_launch_glue.restype = ctypes.c_int
    mgkl.mgk_mlp_launch_glue.argtypes = [ctypes.c_void_p]*12
def stream(): return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
def act_quant(x):
    M, K = x.shape
    aq = torch.empty(M, K, dtype=torch.int8, device=x.device); asc = torch.empty(M, dtype=torch.float16, device=x.device)
    lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream()); return aq, asc
def gemv(aq, b, asc, bs, out, M, N, K):
    lib.dot4_gemv(aq.data_ptr(), b.data_ptr(), asc.data_ptr(), bs.data_ptr(), out.data_ptr(), M, N, K, stream())
def build_layout(wq, ws, gs=GS):
    K, N = wq.shape[0]*4, wq.shape[1]
    w_i8 = (wq.view(torch.int8).reshape(wq.shape[0], N, 4).permute(0,2,1).contiguous().reshape(K,N).sub_(128))
    ws_rep = ws.repeat_interleave(gs, dim=0).float(); CH = 1024
    amax = torch.zeros(N, dtype=torch.float32, device=w_i8.device)
    for k0 in range(0, K, CH):
        dq = w_i8[k0:min(k0+CH,K)].float() * ws_rep[k0:min(k0+CH,K)]
        amax = torch.maximum(amax, dq.abs().amax(dim=0))
    cs = (amax/127.0).clamp_min(1e-12).to(torch.float16); inv = 1.0/cs.float()
    b = torch.empty(N, K, dtype=torch.int8, device=w_i8.device)
    for k0 in range(0, K, CH):
        dq = w_i8[k0:min(k0+CH,K)].float() * ws_rep[k0:min(k0+CH,K)]
        b[:, k0:min(k0+CH,K)] = torch.round(dq*inv).clamp_(-127,127).to(torch.int8).t()
    return b, cs
from safetensors import safe_open
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
def load(n):
    with safe_open(f"{MODEL}/{idx[n]}", framework="pt", device="cpu") as f: return f.get_tensor(n)
R, TP, L = 0, 4, 0; I = 17408//TP
gq, uq = load(f"model.language_model.layers.{L}.mlp.gate_proj.qweight"), load(f"model.language_model.layers.{L}.mlp.up_proj.qweight")
gs_, us = load(f"model.language_model.layers.{L}.mlp.gate_proj.scales"), load(f"model.language_model.layers.{L}.mlp.up_proj.scales")
dq, ds = load(f"model.language_model.layers.{L}.mlp.down_proj.qweight"), load(f"model.language_model.layers.{L}.mlp.down_proj.scales")
gu_q = torch.cat([gq[:, R*I:(R+1)*I], uq[:, R*I:(R+1)*I]], 1).to(DEV)
gu_s = torch.cat([gs_[:, R*I:(R+1)*I], us[:, R*I:(R+1)*I]], 1).to(DEV)
dn_q = dq[R*(I//4):(R+1)*(I//4), :].to(DEV); dn_s = ds[R*(I//GS):(R+1)*(I//GS), :].to(DEV)
gu_b, gu_bs = build_layout(gu_q, gu_s); dn_b, dn_bs = build_layout(dn_q, dn_s)
def tiled(b, N, K): return b.reshape(N, K//16, 16).permute(1,0,2).contiguous()
gu_bt, dn_bt = tiled(gu_b, 8704, 5120), tiled(dn_b, 5120, 4352)
TB, HID, MGU, MG = 8, 5120, 8704, 4352
torch.manual_seed(7)
x = (torch.randn(TB, HID, device=DEV) * torch.linspace(0.5, 8.0, TB, device=DEV).view(-1,1)).to(torch.float16)
gu_out = torch.empty(TB, MGU, dtype=torch.float16, device=DEV); dn_out = torch.empty(TB, HID, dtype=torch.float16, device=DEV)
ST = {}
def stock():
    aq, asc = act_quant(x); gemv(aq, gu_bt, asc, gu_bs, gu_out, TB, MGU, HID)
    g_, u_ = gu_out[:, :MG].float(), gu_out[:, MG:].float()
    y16 = (g_ * torch.sigmoid(g_) * u_).to(torch.float16)
    aq2, asc2 = act_quant(y16); gemv(aq2, dn_bt, asc2, dn_bs, dn_out, TB, HID, MG)
    ST.update(aq=aq, asc=asc, y16=y16, aq2=aq2, asc2=asc2)
f32, i8, i32 = torch.float32, torch.int8, torch.int32
tmp8 = torch.empty(TB, HID, dtype=f32, device=DEV); xq = torch.empty(TB, HID, dtype=i8, device=DEV)
gu8 = torch.empty(TB, MGU, dtype=f32, device=DEV); y8 = torch.empty(TB, HID, dtype=f32, device=DEV)
pq8 = torch.empty(TB, MG, dtype=i8, device=DEV); xs16 = torch.empty(TB*(HID//16), dtype=i32, device=DEV)
xsp16 = torch.empty(TB*((MG+15)//16), dtype=i32, device=DEV); s_a = torch.empty(TB, dtype=f32, device=DEV)
s_pq = torch.empty(TB, dtype=f32, device=DEV)
wgu_s = gu_bs.float().unsqueeze(0).expand(HID//GS, -1).contiguous(); wdn_s = dn_bs.float().unsqueeze(0).expand(MG//GS, -1).contiguous()
wgu_z = torch.zeros(HID//GS, MGU, dtype=i8, device=DEV); wdn_z = torch.zeros(MG//GS, HID, dtype=i8, device=DEV)
def ours():
    tmp8.copy_(x)
    e = mgkl.mgk_mlp_launch(tmp8.data_ptr(), None, tmp8.data_ptr(), xq.data_ptr(),
        gu_b.data_ptr(), wgu_z.data_ptr(), wgu_s.data_ptr(), dn_b.data_ptr(), wdn_z.data_ptr(), wdn_s.data_ptr(),
        gu8.data_ptr(), y8.data_ptr(), pq8.data_ptr(), xs16.data_ptr(), xsp16.data_ptr(),
        s_a.data_ptr(), s_pq.data_ptr(), stream())
    if e != 0: raise RuntimeError(f"rc={e}")
aq16 = torch.empty(TB, HID, dtype=torch.int8, device=DEV); asc16 = torch.empty(TB, dtype=torch.float16, device=DEV)
gu16 = torch.empty(TB, MGU, dtype=torch.float16, device=DEV)
pq16 = torch.empty(TB, MG, dtype=torch.int8, device=DEV); psc16 = torch.empty(TB, dtype=torch.float16, device=DEV)
y16o = torch.empty(TB, HID, dtype=torch.float16, device=DEV)
def glue():
    if not hasattr(mgkl, "mgk_mlp_launch_glue"): raise RuntimeError("no glue sym")
    e = mgkl.mgk_mlp_launch_glue(x.data_ptr(), gu_bt.data_ptr(), gu_bs.data_ptr(),
        dn_bt.data_ptr(), dn_bs.data_ptr(), aq16.data_ptr(), asc16.data_ptr(), gu16.data_ptr(),
        pq16.data_ptr(), psc16.data_ptr(), y16o.data_ptr(), stream())
    if e != 0: raise RuntimeError(f"glue rc={e}")
# warm
for _ in range(20): stock(); ours(); glue()
torch.cuda.synchronize()
def bench(fn, reps=200):
    best = 1e9
    for _tr in range(3):
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); [fn() for _ in range(reps)]; e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e)/reps)
    return best
ts = bench(stock); to = bench(ours); tg = bench(glue)
print(f"stock dot4 MLP path : {ts:.4f} ms/call  -> x64 layers = {ts*64:.2f} ms/step")
print(f"our fused mgk op    : {to:.4f} ms/call  -> x64 layers = {to*64:.2f} ms/step  (ratio {to/ts:.3f})")
print(f"GLUE fused-on-stock : {tg:.4f} ms/call  -> x64 layers = {tg*64:.2f} ms/step  (ratio {tg/ts:.3f})")
# stage-by-stage: stock vs glue
stock(); glue(); torch.cuda.synchronize()
def cmpb(nm, a, b):
    eq = (a.view(torch.int8) if a.dtype!=torch.float32 else a.float()).flatten()
    d = (a.float()-b.float()).abs() if a.dtype!=torch.int8 else (a!=b)
    print(f"  {nm}: equal={bool((d==0).all()) if a.dtype==torch.int8 else d.max().item():.6g}")
print("STAGES:")
print(" aq equal:", bool((ST["aq"] == aq16).all()), "asc equal:", bool((ST["asc"] == asc16).all()))
print(" gu diff: max", (gu_out.float()-gu16.float()).abs().max().item())
g_g = gu16[:, :MG].float(); u_g = gu16[:, MG:].float()
y_g = (g_g * torch.sigmoid(g_g) * u_g).to(torch.float16)
print(" silu-from-glue-gu vs stock y16: max", (ST["y16"].float()-y_g.float()).abs().max().item(), "| bitequal:", (ST["y16"]==y_g).float().mean().item())

nd = (pq16 != ST["aq2"]).sum().item()
print(f" pq differing elems: {nd}/{pq16.numel()}  max|psc-asc2|: {(psc16.float()-ST['asc2'].float()).abs().max().item():.6g}")
if nd:
    idx = (pq16 != ST["aq2"]).nonzero()[0]
    print("  first diff:", idx.tolist(), "glue", int(pq16[idx[0], idx[1]]), "stock", int(ST["aq2"][idx[0], idx[1]]),
          "| gu", float(gu16[idx[0], idx[1]]), float(gu16[idx[0], MG + idx[1]]))
d = (y16o.float() - dn_out.float()).abs()
print(f"glue vs stock FINAL: max|d|={d.max().item():.6g} mean|d|={d.mean().item():.6g} bitequal={(y16o==dn_out).float().mean().item()*100:.2f}%")
print("MLP_ABS_PROBE_DONE")
