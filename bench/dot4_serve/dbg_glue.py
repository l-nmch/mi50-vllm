#!/usr/bin/env python3
import ctypes, json, os, torch
torch.set_grad_enabled(False)
exec(open("/wt/bench/dot4_serve/mlp_abs_probe2.py").read().split("# stage-by-stage")[0])
stock(); glue(); torch.cuda.synchronize()
i, j = 1, 0
print("gu16 gate/up:", float(gu16[i, j]), float(gu16[i, MG + j]))
print("ST y16[i,j] :", float(ST["y16"][i, j]))
y_g = (gu16[:, :MG].float() * torch.sigmoid(gu16[:, :MG].float()) * gu16[:, MG:].float())
print("torch y float:", float(y_g[i, j]), " f16:", float(y_g.half()[i, j]))
print("psc/asc2:", float(psc16[i]), float(ST["asc2"][i]))
inv = 1.0 / float(ST["asc2"][i])
print("expected q = round(y*inv):", round(float(y_g.half()[i, j]) * inv))
print("stock aq2:", int(ST["aq2"][i, j]), " glue pq16:", int(pq16[i, j]))
print("stock amax row:", float(ST["y16"][i].abs().max()), " glue-row-implicit amax:", float(y_g.half()[i].abs().max()))
