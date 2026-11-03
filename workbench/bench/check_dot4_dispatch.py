#!/usr/bin/env python3
"""check_dot4_dispatch.py — do dot4_gemv (M<=8) and dot4_gemm_44 (M>8) agree numerically?

Serving switches kernels at M=8. If they disagree, results depend on batch size — a correctness bug,
not just a perf issue.
"""
import ctypes
import torch

torch.set_grad_enabled(False)
dev = "cuda"
K, N = 5120, 8704
lib = ctypes.CDLL("/usr/local/lib/dot4_serve.so")
P = ctypes.c_void_p
argt = [P] * 5 + [ctypes.c_int] * 3 + [P]
lib.dot4_gemv.argtypes = argt
lib.dot4_gemm_44.argtypes = argt
lib.dot4_act_quant_f16.argtypes = [P] * 3 + [ctypes.c_int] * 2 + [P]


def stream():
    return P(torch.cuda.current_stream().cuda_stream)


torch.manual_seed(0)
w = torch.randint(-127, 127, (K, N), dtype=torch.int8, device=dev)
bs = torch.randn(N, dtype=torch.float16, device=dev).abs().clamp(min=1e-3)


def run(x, kind):
    M = x.shape[0]
    aq = torch.empty(M, K, dtype=torch.int8, device=dev)
    asc = torch.empty(M, dtype=torch.float16, device=dev)
    lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
    out = torch.zeros(M, N, dtype=torch.float16, device=dev)
    fn = lib.dot4_gemv if kind == "gemv" else lib.dot4_gemm_44
    fn(aq.data_ptr(), w.data_ptr(), asc.data_ptr(), bs.data_ptr(), out.data_ptr(), M, N, K, stream())
    torch.cuda.synchronize()
    return out


for M in (1, 8):
    x = torch.randn(M, K, dtype=torch.float16, device=dev)
    a, b = run(x, "gemv"), run(x, "gemm")
    d = (a.float() - b.float()).abs()
    rel = d.mean().item() / max(a.float().abs().mean().item(), 1e-6)
    print(f"M={M}: gemv vs gemm_44  max|d|={d.max().item():.4f}  mean|d|={d.mean().item():.5f}  "
          f"rel={rel*100:.2f}%  zeros_gemv={(a==0).float().mean()*100:.1f}% zeros_gemm={(b==0).float().mean()*100:.1f}%")

# and confirm the GEMM is correct for rows > 8 by comparing against a torch dequant reference
M = 16
x = torch.randn(M, K, dtype=torch.float16, device=dev)
g = run(x, "gemm").float()
# try both weight conventions the dot4 layout could use
aq = torch.empty(M, K, dtype=torch.int8, device=dev)
asc = torch.empty(M, dtype=torch.float16, device=dev)
lib.dot4_act_quant_f16(x.data_ptr(), aq.data_ptr(), asc.data_ptr(), M, K, stream())
torch.cuda.synchronize()

for label, wf in (("w", w.float()), ("w-128", w.float() - 128.0), ("w+128", w.float() + 128.0)):
    ref = (aq.float() @ wf) * asc.float().unsqueeze(1) * bs.float().unsqueeze(0)
    cos = torch.nn.functional.cosine_similarity(g.flatten(), ref.flatten(), dim=0).item()
    print(f"  M=16 gemm vs ref[{label}]: cosine={cos:.4f}")
