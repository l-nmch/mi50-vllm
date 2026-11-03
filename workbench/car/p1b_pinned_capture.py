# p1b_pinned_capture.py — P1 gate, direct: the shipped Triton lookup kernel + pinned weight in a FULL graph
#
# Bypasses the class (its ctor needs vLLM's ETP group, irrelevant to the gfx906 question):
# replicates exactly what the class ctor does (torch.empty pin_memory + UVA view) and launches
# _lookup_ple_embedding_from_pinned_kernel the same way _lookup() does.
# Gates: capture ok on gfx906; bitwise vs CPU indexing of the same weight; us per 4096-row lookup.
import torch, time
import triton
torch.cuda.init()
assert torch.cuda.device_count() >= 1

from vllm.models.qwen4_exp.common.ngram_embedding import (
    _lookup_ple_embedding_from_pinned_kernel as KERN,
    get_accelerator_view_from_cpu_tensor,
)

NUM_EMB = 1 << 20
EMB_DIM = 160
BATCH = 4096
TP_START, TP_END = 0, NUM_EMB       # single "rank" owns the whole table

w = torch.empty(NUM_EMB, EMB_DIM, dtype=torch.float16, device="cpu", pin_memory=True)
w.normal_()
uva = get_accelerator_view_from_cpu_tensor(w)
print("uva view:", tuple(uva.shape), uva.dtype, uva.device)

ids = torch.randint(TP_START, TP_END, (BATCH,), device="cuda", dtype=torch.long)
ids_cpu = ids.cpu()
ref = w[ids_cpu].to("cuda")

out = torch.empty(BATCH, EMB_DIM, dtype=torch.float16, device="cuda")
def call():
    KERN[(BATCH,)](uva, ids, out, EMB_DIM, TP_START, TP_END,
                   BLOCK_D=triton.next_power_of_2(EMB_DIM))

with torch.no_grad():
    for _ in range(3):
        call()
torch.cuda.synchronize()
eq = torch.equal(out, ref)
print("eager bitwise vs CPU indexing:", eq)
if not eq:
    print("max abs diff:", (out.float() - ref.float()).abs().max().item())

g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    call()
torch.cuda.current_stream().wait_stream(s)

try:
    with torch.no_grad(), torch.cuda.graph(g):
        call()
    ok_cap = 1
    print("CAPTURE: ok (1/1)")
except Exception as ex:
    ok_cap = 0
    print("CAPTURE FAILED:", repr(ex)[:400])

if ok_cap:
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    per_us = (time.perf_counter() - t0) / 200 * 1e6
    print("replay: %.1f us / 4096-row lookup (1.31 MB read via UVA)" % per_us)
    ok_rep = torch.equal(out, ref)
    print("replay bitwise:", ok_rep)
    print("\nP1 VERDICT:", "PASS" if (eq and ok_cap and ok_rep) else "FAIL")
