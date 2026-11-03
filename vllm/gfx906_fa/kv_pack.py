"""Packed KV-slot layout for gfx906_fa — our own format, versioned and explicit.

A packed slot stores one KV head's K and V for one token contiguously, so the
allocator sizes the cache from a byte count instead of an fp16 tensor shape.

Layout v1 (per token, per KV head):

    offset 0                  K q8_0 row   (D//32)*34 bytes   (always q8)
    offset (D//32)*34         V row        mode dependent:
                                             fp16 -> D*2
                                             int8 -> (D//32)*34
                                             q4   -> (D//32)*18  (planned)

K is always q8_0: 32 int8 values plus one fp16 scale per block, which matches
the kernel's existing q8 cache view. V's codec is selected by GFX906_FA_KV_SLOT:

    off   (default) legacy fused fp16 row, K and V both fp16 halves
    fp16  K packed q8 + V fp16        -> (D//32)*34 + D*2      per head/token
    int8  K packed q8 + V int8 q8_0   -> (D//32)*34*2
    q4    K packed q8 + V q4_0        -> (D//32)*34 + (D//32)*18   (not yet wired)

KV_FORMAT_VERSION is part of the cache identity: transfer headers and on-disk KV
snapshots must carry it, so a packed block is never read as fp16 by an engine
that does not share this layout.
"""

from __future__ import annotations

import os

KV_FORMAT_VERSION = 1

_MODES = ("off", "fp16", "int8", "q4")


def slot_mode() -> str:
    """Active packed-slot mode ('off' keeps the legacy fused fp16 row)."""
    mode = os.environ.get("GFX906_FA_KV_SLOT", "off").strip().lower()
    if mode not in _MODES:
        raise ValueError(
            f"GFX906_FA_KV_SLOT={mode!r}; expected one of {_MODES}"
        )
    return mode


def enabled(mode: str | None = None) -> bool:
    return (slot_mode() if mode is None else mode) != "off"


def k_row_bytes(head_size: int) -> int:
    """q8_0 row: 32 values + fp16 scale per block."""
    return (head_size // 32) * 34


def v_row_bytes(head_size: int, mode: str) -> int:
    if mode == "fp16":
        return head_size * 2
    if mode == "int8":
        return (head_size // 32) * 34
    if mode == "q4":
        return (head_size // 32) * 18
    raise ValueError(f"no V row size for mode {mode!r}")


def slot_bytes(head_size: int, mode: str) -> int:
    """Bytes per (token, KV head) for the given mode."""
    return k_row_bytes(head_size) + v_row_bytes(head_size, mode)
