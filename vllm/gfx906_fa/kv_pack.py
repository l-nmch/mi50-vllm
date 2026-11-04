"""Packed KV-slot layout for gfx906_fa — our own format, versioned and explicit.

Slot names state the K/V bit widths directly, so the flag says what it costs:

    k16v16  legacy fused fp16 row, K and V both fp16     1024 B per head/token
    k8v16   K packed q8_0 + V fp16                        784 B
    k8v8    K packed q8_0 + V int8 q8_0                   544 B
    k8v4    K packed q8_0 + V q4_0                        416 B

K is always q8_0: 32 int8 values plus one fp16 scale per block, which matches the
kernel's existing q8 cache view. V is selected by GFX906_FA_KV_SLOT.

Default (flag unset or empty) = k16v16, i.e. "off": the legacy fused fp16 row.
That keeps a missing flag from silently changing numerics or capacity.

Legacy names are still accepted and normalised: off -> k16v16, fp16 -> k8v16,
int8 -> k8v8, q4 -> k8v4. k16v16 may also be given explicitly.

KV_FORMAT_VERSION is part of the cache identity: transfer headers and on-disk KV
snapshots must carry it, so a packed block is never read as fp16 by an engine
that does not share this layout.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

KV_FORMAT_VERSION = 1

K16V16 = "k16v16"
K8V16 = "k8v16"
K8V8 = "k8v8"
K8V4 = "k8v4"

_MODES = (K16V16, K8V16, K8V8, K8V4)

_ALIASES = {
    "off": K16V16,
    "fp16": K8V16,
    "int8": K8V8,
    "q4": K8V4,
    "": K16V16,
}

_warned = [False]


def normalize_slot(raw):
    """Map a user-supplied slot name onto a canonical k<key>v<value> name."""
    mode = (raw or K16V16).strip().lower()
    if mode in _ALIASES:
        canonical = _ALIASES[mode]
        if canonical != mode and not _warned[0]:
            _warned[0] = True
            logger.warning(
                "GFX906_FA_KV_SLOT=%r is a legacy alias; use %r "
                "(k = key bits, v = value bits)",
                mode,
                canonical,
            )
        return canonical
    if mode not in _MODES:
        raise ValueError(
            "GFX906_FA_KV_SLOT=%r; expected one of %s "
            "(legacy aliases still accepted: %s)"
            % (mode, _MODES, tuple(k for k in _ALIASES if k))
        )
    return mode


def slot_mode():
    """Active slot mode.

    Unset or empty means "off" (k16v16, the legacy fused fp16 row) — a missing flag
    must not silently change numerics or capacity. Every mode is still selectable by
    name: k16v16 / k8v16 / k8v8 / k8v4, plus the legacy words off / fp16 / int8 / q4.
    """
    raw = os.environ.get("GFX906_FA_KV_SLOT")
    if raw is None or not raw.strip():
        return K16V16
    return normalize_slot(raw)


def enabled(mode=None):
    return (slot_mode() if mode is None else normalize_slot(mode)) != K16V16


def k_row_bytes(head_size):
    """q8_0 row: 32 values + fp16 scale per block."""
    return (head_size // 32) * 34


def v_bits(mode):
    """Bits per V value as the kernel expects them."""
    mode = normalize_slot(mode)
    if mode == K8V16:
        return 16
    if mode == K8V8:
        return 8
    if mode == K8V4:
        return 4
    return 16


def v_row_bytes(head_size, mode):
    mode = normalize_slot(mode)
    if mode == K8V16:
        return head_size * 2
    if mode == K8V8:
        return (head_size // 32) * 34
    if mode == K8V4:
        return (head_size // 32) * 18
    raise ValueError("no packed V row size for legacy mode %r" % (mode,))


def slot_bytes(head_size, mode):
    """Bytes per (token, KV head) for the given mode."""
    return k_row_bytes(head_size) + v_row_bytes(head_size, mode)
