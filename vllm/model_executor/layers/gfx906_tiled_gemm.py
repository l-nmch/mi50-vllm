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
_PLAN = {
    (64, 2048): {8: (19, 16), 16: (19, 16), 32: (20, 16), 64: (20, 16)},
    (256, 2048): {16: (19, 16), 32: (20, 16), 64: (20, 16), 128: (19, 8), 256: (19, 4), 1024: (19, 2)},
    (256, 8192): {2: (12, 32), 3: (12, 32), 8: (18, 32), 16: (19, 32), 32: (20, 32), 64: (23, 32), 128: (19, 8), 256: (19, 8), 1024: (19, 2)},
    (272, 8192): {8: (19, 32), 16: (19, 32), 32: (20, 32), 64: (21, 32)},
    (512, 2048): {8: (13, 16), 16: (20, 16), 32: (20, 16), 64: (23, 16), 128: (19, 4), 256: (19, 2), 1024: (19, 1)},
    (640, 2048): {8: (19, 16), 16: (23, 16), 32: (23, 16), 64: (21, 16)},
    (1024, 2048): {2: (18, 16), 8: (19, 16), 16: (20, 16), 32: (23, 16), 64: (20, 8)},
    (2048, 512): {16: (19, 4), 32: (20, 4), 64: (23, 4), 128: (19, 1)},
    (8192, 256): {2: (18, 4), 3: (19, 4), 4: (19, 4), 8: (19, 4), 16: (19, 1), 32: (20, 1), 64: (20, 1)},
}

# Weights of at least 8 MiB (the output head included) are not kept in two layouts: the row-major copy
# is dropped when the layer is loaded and these shapes use the tiled kernel at every batch size
# up to 64 (best variant per batch size, whether or not it beats the old path, since the old path
# no longer has the weight). Larger batches rebuild a row-major weight for the call.
_FULL = {
    (2048, 2048): {1: (13, 8), 2: (18, 8), 4: (19, 8), 8: (23, 16), 16: (23, 16), 32: (21, 16), 64: (23, 4)},
    (2048, 4096): {1: (12, 8), 2: (18, 8), 4: (20, 8), 8: (20, 8), 16: (20, 8), 32: (23, 8), 64: (21, 4)},
    (4096, 2048): {1: (12, 4), 2: (18, 4), 4: (20, 4), 8: (20, 4), 16: (23, 8), 32: (21, 4), 64: (20, 2)},
    (8192, 2048): {1: (13, 4), 2: (19, 4), 4: (20, 4), 8: (20, 4), 16: (20, 2), 32: (23, 2), 64: (21, 2)},
    (9216, 2048): {1: (13, 4), 2: (13, 4), 4: (20, 4), 8: (20, 4), 16: (20, 4), 32: (21, 4), 64: (21, 4)},
    (10240, 2048): {1: (19, 2), 2: (19, 2), 4: (19, 2), 8: (20, 2), 16: (20, 2), 32: (23, 2), 64: (21, 2)},
    (12288, 2048): {1: (19, 2), 2: (19, 2), 4: (19, 2), 8: (20, 2), 16: (20, 2), 32: (23, 2), 64: (21, 2)},
    (248320, 2048): {1: (13, 2), 2: (13, 1), 4: (20, 1), 8: (20, 1), 16: (21, 1), 32: (21, 4), 64: (21, 2)},
}

# (N, K) -> (loads in flight, K split) of the single-token kernel on the tiled layout.
_GEMV1 = {
    (2048, 2048): (16, 4), (2048, 4096): (16, 4), (4096, 2048): (16, 2), (8192, 2048): (16, 1),
    (9216, 2048): (16, 1), (10240, 2048): (16, 1), (12288, 2048): (16, 1), (248320, 2048): (8, 1),
}

_lib = None
_inplace: dict[int, torch.Tensor] = {}
_copies: dict[int, torch.Tensor] = {}


def _load():
    global _lib, _ENABLED
    if _lib is None and _ENABLED:
        try:
            lib = ctypes.CDLL(_LIB_PATH)
            lib.gemm906_tiled.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            lib.gemm906_tiled.restype = ctypes.c_int
            lib.gemv1_tiled.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.gemv1_tiled.restype = ctypes.c_int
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


def maybe_tile_layer(layer: torch.nn.Module) -> None:
    """Keep only the tiled layout of a large dense weight (called after the layer is loaded)."""
    from vllm.platforms.rocm import on_gfx906

    w = layer.weight
    if not (_ENABLED and on_gfx906() and w.dim() == 2 and w.dtype == torch.float16 and w.is_cuda):
        return
    n_rows, k = w.shape
    if (n_rows, k) not in _FULL or n_rows % _TILE or k % 8 or not w.data.is_contiguous() or _load() is None:
        return
    tiled = _tile(w.data)
    # Same logical shape, one element of storage: any code path that bypasses tiled_gemm would
    # read garbage, so only layers that are used through the standard linear method come here.
    stub = torch.empty(1, dtype=w.dtype, device=w.device).expand(n_rows, k)
    _inplace[stub.data_ptr()] = tiled
    w.data = stub


def _untile(tiled: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    return tiled.view(n_rows // _TILE, k // 8, _TILE, 8).permute(0, 2, 1, 3).reshape(n_rows, k)


def _inplace_gemm(x, weight, bias, tiled):
    n_rows, k = weight.shape
    n = x.numel() // k
    if n == 1 and bias is None and x.dtype == torch.float16 and (n_rows, k) in _GEMV1:
        unroll, ksplit = _GEMV1[(n_rows, k)]
        x1 = x.reshape(1, k)
        if not x1.is_contiguous():
            x1 = x1.contiguous()
        out = torch.empty(1, n_rows, device=x.device, dtype=torch.float16)
        part = torch.empty(ksplit * n_rows if ksplit > 1 else 1, device=x.device, dtype=torch.float32)
        rc = _load().gemv1_tiled(x1.data_ptr(), tiled.data_ptr(), out.data_ptr(), part.data_ptr(), n_rows, k,
                                 ksplit, unroll, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"gemv1_tiled failed with code {rc} for N={n_rows} K={k}")
        return out.reshape(*x.shape[:-1], n_rows)
    sizes = _FULL[(n_rows, k)]
    entry = next((sizes[s] for s in sizes if s >= n), None)
    lib = _load()
    if bias is not None or x.dtype != torch.float16:
        return torch.nn.functional.linear(x, _untile(tiled, n_rows, k), bias)
    if entry is None:
        if n_rows < 100000:
            return torch.nn.functional.linear(x, _untile(tiled, n_rows, k), bias)
        # The output head (1 GB) is never rebuilt in row-major form: large batches go in chunks.
        last = max(sizes)
        flat = x.reshape(n, k)
        outs = [_launch(lib, flat[i:i + last], tiled, sizes[last], min(last, n - i), n_rows, k)
                for i in range(0, n, last)]
        return torch.cat(outs).reshape(*x.shape[:-1], n_rows)
    return _launch(lib, x, tiled, entry, n, n_rows, k)


def tiled_gemm(x: torch.Tensor, weight: torch.Tensor, bias=None):
    """x @ weight.T through the tiled kernel, or None when the plan does not cover this call."""
    if _inplace:
        tiled = _inplace.get(weight.data_ptr())
        if tiled is not None:
            return _inplace_gemm(x, weight, bias, tiled)
    if bias is not None or not _ENABLED or x.dtype != torch.float16 or weight.dtype != torch.float16:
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
    return _launch(lib, x, tiled, entry, n, n_rows, k)


def _launch(lib, x, tiled, entry, n, n_rows, k):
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
        raise RuntimeError(f"gemm906_tiled failed with code {rc} for n={n} N={n_rows} K={k}")
    return out.reshape(*x.shape[:-1], n_rows)
