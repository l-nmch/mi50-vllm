"""gfx906 megakernel serving rail.

Port pattern (two in-tree precedents): dot4 (`exllama.py` loads
`/usr/local/lib/dot4_serve.so` via ctypes; env `VLLM_GFX906_DOT4*`) and
`vllm/gfx906_fa/` (package + `_gfx906_fa_C` pyext + backend registration).

This package hosts the megakernel pieces as they are ported from the
standalone `patch-stage/megakernel-proto/` vehicle into serving:

  stage 1 (this): the rail — CDLL load + health probe + env gate.
  stage 2: the MLP decode op (mlp_layer3, b8-batched, bit-exact vs the
           standalone vehicle) replacing the fork's MLP decode for the
           same layers, gated `VLLM_GFX906_MGK_MLP=1` (default OFF).
  stage 3: the GDN core phases (conv/gnorm/recurrent) into the GDN
           decode path (`qwen_gdn_attention_core` call site).
  stage 4: A/B + numeric gates per the handoff dossier (57b...).

Nothing here loads unless on gfx906 and the gate env is set.
"""
__version__ = "0.1.0"
