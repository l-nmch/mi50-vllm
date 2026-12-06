# SPDX-License-Identifier: Apache-2.0
"""Tiled fp16 GEMM for gfx906 (batch 2..1024), used by rocm_unquantized_gemm_impl.

The row-major weight of a dense layer has a 4 KiB row stride (K = 2048 halves), which makes
every lane of a wavefront hit the same memory channel. A copy of the weight stored in tiles of
256 rows (element (r, k) at uint4 index ((r // 256) * K/8 + k // 8) * 256 + r % 256) makes each
wavefront read 1 KiB of consecutive memory per k step. The plan below maps (N, K) and the
batch size to the kernel variant and K split that beat the existing path in graph-timed
measurements on a MI50 (csrc/rocm/gfx906_tiled/). A shape or batch size that is not in the
plan keeps the existing path. Tiled copies are made on the first call of a weight, outside
graph capture.
"""

import ctypes
import os

import torch

_LIB_PATH = os.environ.get("VLLM_GFX906_TILED_LIB", "/usr/local/lib/gemm906_tiled.so")
_ENABLED = os.environ.get("VLLM_GFX906_TILED_GEMM", "1") == "1"
_TILE = 256

# (N, K) -> {batch size: (variant, k split)}; batch sizes 1 to 4 need their own entry, larger ones use
# the entry of the smallest listed size at or above them.
_PLAN = {(248320, 2048): {4: (19, 1), 8: (1, 2), 16: (10, 1)}, (8192, 2048): {8: (19, 4), 16: (19, 2), 32: (19, 2), 64: (19, 1)}, (4096, 2048): {8: (19, 4), 16: (19, 4)}, (2048, 4096): {4: (19, 8), 8: (19, 8), 16: (19, 8), 32: (19, 4), 64: (19, 2), 128: (19, 2), 256: (19, 1)}, (2048, 2048): {8: (19, 16), 16: (19, 8), 32: (19, 4)}, (8192, 256): {2: (18, 4), 3: (19, 4), 4: (19, 4), 8: (19, 4), 16: (19, 1), 32: (19, 1)}, (256, 8192): {2: (12, 32), 3: (12, 32), 8: (19, 32), 16: (19, 32), 32: (19, 32), 64: (19, 16), 128: (19, 8), 256: (19, 8), 1024: (19, 2)}, (256, 2048): {16: (19, 16), 32: (19, 16), 64: (19, 8), 128: (19, 8), 256: (19, 4), 1024: (19, 2)}, (512, 2048): {8: (19, 16), 16: (19, 16), 32: (19, 8), 64: (19, 8), 128: (19, 4), 256: (19, 2), 1024: (19, 1)}, (2048, 512): {16: (19, 4), 32: (19, 4), 64: (19, 1), 128: (19, 1)}}

_lib = None
_copies: dict[int, torch.Tensor] = {}


def _load():
    global _lib, _ENABLED
    if _lib is None and _ENABLED:
        try:
            lib = ctypes.CDLL(_LIB_PATH)
            lib.gemm906_tiled.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            lib.gemm906_tiled.restype = ctypes.c_int
            _lib = lib
        except OSError:
            _ENABLED = False
    return _lib


def _entry(n_rows: int, k: int, n: int):
    sizes = _PLAN.get((n_rows, k))
    if not sizes:
        return None
    if n <= 4:
        return sizes.get(n)
    for size in sizes:
        if size >= n:
            return sizes[size]
    return None


def _tile(weight: torch.Tensor) -> torch.Tensor:
    n_rows, k = weight.shape
    pad = -n_rows % _TILE
    w = weight
    if pad:
        w = torch.cat([w, w.new_zeros(pad, k)])
    return w.view(-1, _TILE, k // 8, 8).transpose(1, 2).contiguous()


def tiled_gemm(x: torch.Tensor, weight: torch.Tensor):
    """x @ weight.T through the tiled kernel, or None when the plan does not cover this call."""
    if not _ENABLED or x.dtype != torch.float16 or weight.dtype != torch.float16:
        return None
    n_rows, k = weight.shape
    if (n_rows, k) not in _PLAN or k % 8 or not weight.is_contiguous():
        return None
    # The copy is made on the first call whatever the batch size, so that the memory
    # profiling run (a large batch) already accounts for it.
    key = weight.data_ptr()
    tiled = _copies.get(key)
    if tiled is None:
        if torch.cuda.is_current_stream_capturing() or _load() is None:
            return None
        tiled = _copies[key] = _tile(weight)
    n = x.numel() // k
    entry = _entry(n_rows, k, n)
    lib = _load()
    if entry is None or lib is None:
        return None
    variant, ksplit = entry
    x2 = x.reshape(n, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    out = torch.empty(n, n_rows, device=x.device, dtype=torch.float16)
    xt = torch.empty((n + 31) * k, device=x.device, dtype=torch.float16)
    part = torch.empty(ksplit * n * n_rows if ksplit > 1 else 1, device=x.device, dtype=torch.float32)
    rc = lib.gemm906_tiled(
        x2.data_ptr(), xt.data_ptr(), tiled.data_ptr(), out.data_ptr(), part.data_ptr(),
        n, n_rows, k, ksplit, variant, torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        return None
    return out.reshape(*x.shape[:-1], n_rows)
