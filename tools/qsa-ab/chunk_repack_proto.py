#!/usr/bin/env python3
"""chunk_repack_proto.py — golden test + peak-transient measurement for a per-expert
chunked variant of `_repack_w4a16_wna16_layout`.

Original (both images, md5 6f7c351d) materialises, for the w13 set at TP4/EP4
(E=128, N=1280, K=2560):
    b  = w.to(torch.int32)            -> exactly 800 MiB   (the allocation that OOMs)
    lo = b & 0xF                      -> 800 MiB
    hi = (b >> 4) & 0xF               -> 800 MiB
    wq output                          -> 200 MiB
The AWQ path in the same file already loops per expert for this reason.
"""
import torch

SHAPES = [
    # (E, N, K, groups) — (label, real w13 shape, real w2 shape, correctness shape)
    (128, 1280, 2560, 20, "real w13 (the 800 MiB OOM shape)"),
    (128, 2560, 640, 5, "real w2"),
    (4, 64, 128, 2, "small correctness shape"),
]


def original_wna16(w, scales, qzeros):
    """Verbatim copy of the current fork implementation (int_wna16.py:1783+)."""
    E, N, k_half = w.shape
    K = 2 * k_half
    assert N % 8 == 0 and K % 8 == 0
    b = w.to(torch.int32).view(E, N, K // 8, 4)
    lo = b & 0xF
    hi = (b >> 4) & 0xF
    wq = (
        (
            lo[..., 0] | (lo[..., 1] << 4) | (lo[..., 2] << 8) | (lo[..., 3] << 12)
            | (hi[..., 0] << 16) | (hi[..., 1] << 20) | (hi[..., 2] << 24)
            | (hi[..., 3] << 28)
        ).permute(0, 2, 1).contiguous()
    )
    sc = scales.to(torch.float16).permute(0, 2, 1).contiguous()
    if qzeros is None:
        return wq, sc, None
    z = qzeros.to(torch.int32)
    zf = torch.stack([z & 0xF, (z >> 4) & 0xF], dim=2).reshape(E, N, -1)
    zr = zf.view(E, N // 8, 8, -1)
    zp = (
        (
            zr[..., 0, :] | (zr[..., 1, :] << 4) | (zr[..., 2, :] << 8) | (zr[..., 3, :] << 12)
            | (zr[..., 4, :] << 16) | (zr[..., 5, :] << 20) | (zr[..., 6, :] << 24)
            | (zr[..., 7, :] << 28)
        ).permute(0, 2, 1).contiguous()
    )
    return wq, sc, zp


def chunked_wna16(w, scales, qzeros):
    """Per-expert version of the same arithmetic: identical bytes, ~E-times smaller
    temporaries. Pattern mirrors the AWQ path in the same file ("Process one expert
    at a time to keep the temporary [K, N] unpack small")."""
    E, N, k_half = w.shape
    K = 2 * k_half
    assert N % 8 == 0 and K % 8 == 0
    wq = torch.empty(E, K // 8, N, dtype=torch.int32, device=w.device)
    sc = torch.empty(E, N, scales.shape[1], dtype=torch.float16, device=w.device)
    zp = (torch.empty(E, qzeros.shape[2], N // 8, dtype=torch.int32, device=w.device)
          if qzeros is not None else None)
    for e in range(E):
        we = w[e].to(torch.int32)              # [N, K/2] — 1/E of the old b
        be = we.view(N, K // 8, 4)
        lo = be & 0xF
        hi = (be >> 4) & 0xF
        wq[e] = (
            (lo[..., 0] | (lo[..., 1] << 4) | (lo[..., 2] << 8) | (lo[..., 3] << 12)
             | (hi[..., 0] << 16) | (hi[..., 1] << 20) | (hi[..., 2] << 24)
             | (hi[..., 3] << 28))
        ).permute(1, 0)
        sc[e] = scales[e].to(torch.float16).permute(1, 0)
        if qzeros is not None:
            z = qzeros[e].to(torch.int32)
            zf = torch.stack([z & 0xF, (z >> 4) & 0xF], dim=1).reshape(N, -1)
            zr = zf.view(N // 8, 8, -1)
            zp[e] = (
                (zr[..., 0, :] | (zr[..., 1, :] << 4) | (zr[..., 2, :] << 8)
                 | (zr[..., 3, :] << 12) | (zr[..., 4, :] << 16) | (zr[..., 5, :] << 20)
                 | (zr[..., 6, :] << 24) | (zr[..., 7, :] << 28))
            ).permute(1, 0)
    return wq, sc, zp


def peak(fn, *args):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = fn(*args)
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated()


def main():
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(1234)
    for E, N, K, G_size, label in SHAPES:
        w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g).to(dev)
        scales = (torch.rand((E, G_size, N), generator=g) * 0.1 + 0.9).to(dev)
        qz = torch.randint(0, 256, (E, N // 2, G_size), dtype=torch.uint8, generator=g).to(dev)

        (wq0, sc0, zp0), p0 = peak(original_wna16, w, scales, qz)
        (wq1, sc1, zp1), p1 = peak(chunked_wna16, w, scales, qz)

        ok = (torch.equal(wq0, wq1) and torch.equal(sc0, sc1)
              and ((zp0 is None) == (zp1 is None))
              and (zp0 is None or torch.equal(zp0, zp1)))
        print(f"[{label}] E={E} N={N} K={K} g={G_size}")
        print(f"    peak monolithic = {p0/2**20:8.1f} MiB")
        print(f"    peak chunked    = {p1/2**20:8.1f} MiB   ({p0/p1:.1f}x lower)")
        print(f"    bit-exact       = {ok}")
        assert ok, "GOLDEN FAIL — chunked output differs"
    print("\nALL SHAPES: chunked is bit-exact vs monolithic")


if __name__ == "__main__":
    main()
