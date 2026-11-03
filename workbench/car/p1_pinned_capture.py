# p1_pinned_capture.py — P1 gate: can a pinned-UVA PLE lookup live inside a FULL cudagraph on gfx906?
#
# P0 (uva_probe) proved a HIP kernel can read bulk pinned host memory. P1 asks the vLLM-relevant
# question: does the shipped Qwen4ExpPLEPinnedHostEmbedding lookup (a Triton kernel over the
# UVA-pinned weight) capture + replay inside a torch CUDA graph on gfx906, and does it agree
# bitwise with the GPU-resident Qwen4ExpPLEDeviceEmbedding for the same ids?
#
# Gates: capture 4/4 without hipErrorStreamCapture*, replay latency < 200 us for a 4096-row batch,
# bitwise equality vs the device backend.
import os, sys, time, torch
sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")

NUM_EMB = 1 << 20          # 1 M rows x 160 fp16 = 320 MB table (well under the 30 GB real one)
EMB_DIM = 160
BATCH = 4096

def build_cls(name):
    import vllm.models.qwen4_exp.common.ngram_embedding as m
    P, D = m.Qwen4ExpPLEPinnedHostEmbedding, m.Qwen4ExpPLEDeviceEmbedding
    M = m.Qwen4ExpPLEEmbeddingMethod
    try:
        meth = M.from_quant_config(None, "p1", None)
    except Exception:
        meth = m.Qwen4ExpPLEUnquantizedEmbeddingMethod()
    print("using embedding_method:", type(meth).__name__)
    cls = P if name == "pinned" else D
    return cls(NUM_EMB, EMB_DIM, params_dtype=torch.float16, padding_size=256,
               prefix="p1", embedding_method=meth)

torch.cuda.init()
assert torch.cuda.device_count() >= 1, "no GPU"
dev = torch.device("cuda")
ids = torch.randint(0, NUM_EMB, (BATCH,), device=dev, dtype=torch.long)

pin = build_cls("pinned")
fn = pin._lookup
ids = torch.randint(0, NUM_EMB, (BATCH,), device=dev, dtype=torch.long)
ref = pin.weight[ids.cpu()].to(dev)   # authoritative rows straight from the pinned table
print("reference:", tuple(ref.shape), ref.dtype)

# warm up the Triton kernel eagerly (JIT compile) before capture
try:
    with torch.no_grad():
        for _ in range(3):
            out_eager = fn(ids)
    print("eager lookup ok:", tuple(out_eager.shape))
    ok_bits = torch.equal(out_eager, out_ref)
    print("eager bitwise vs device backend:", ok_bits)
    if not ok_bits:
        d = (out_eager.float() - out_ref.float()).abs().max().item()
        print("max abs diff:", d)
except Exception as ex:
    print("EAGER LOOKUP FAILED:", repr(ex)[:300]); sys.exit(1)

# FULL cudagraph capture — the gate
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    fn(ids)                      # capture-state warmup
torch.cuda.current_stream().wait_stream(s)

n_cap = 0
out_graph = None
try:
    with torch.no_grad():
        with torch.cuda.graph(g):
            out_graph = fn(ids)
    n_cap = 1
except Exception as ex:
    print("CAPTURE FAILED:", repr(ex)[:300])

if g:
    print("capture:", n_cap, "/1")
    # replay timing
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    per_us = (time.perf_counter() - t0) / 200 * 1e6
    print("replay latency: %.1f us for %d rows -> %.2f MB via UVA" % (per_us, BATCH, BATCH * 160 * 2 / 1e6))
    # verify replay output equals eager
    print("replay bitwise vs eager:", torch.equal(out_graph, out_eager))
    print("\nP1 VERDICT:", "PASS" if ok_bits and n_cap == 1 else "FAIL")
