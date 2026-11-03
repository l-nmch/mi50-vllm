#!/usr/bin/env python3
"""Make gfx906_policy.resolve() push its decision into the env the kernel layer reads."""
import pathlib, sys
P = pathlib.Path("/usr/local/lib/python3.12/dist-packages/vllm/gfx906_policy.py")
src = P.read_text()
anchor = "    POLICY = Gfx906Policy("
if anchor not in src:
    sys.exit("anchor not found — refusing to guess")
if "single source of truth: push the resolved decision" in src:
    print("already patched"); sys.exit(0)
ins = (
    "    # --- single source of truth: push the resolved decision into the env the kernel layer reads ---\n"
    "    # Without this, exllama.py's module constants default to mode='0' and single_layout='0', so the\n"
    "    # policy would announce w8a8_col/single while the kernels ran stock/dual. DOT4=0 stays an opt-out.\n"
    "    if path.startswith((\"w8a8\", \"w4a8\")):\n"
    "        os.environ.setdefault(\"VLLM_GFX906_DOT4\", \"col\")\n"
    "    os.environ.setdefault(\"VLLM_GFX906_SINGLE_LAYOUT\", \"1\" if residency == \"single\" else \"0\")\n\n"
)
P.write_text(src.replace(anchor, ins + anchor, 1))
print("patched", P)
