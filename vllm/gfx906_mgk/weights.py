"""Weight bridge: build megakernel-layout MLP shards from the GPTQ checkpoint.

Exact reimplementation of the megakernel-proto extractor repack (mlp_prep.py) that
produced the byte-verified real_mlp/rank*/ bins. Layout semantics:
  w = raw int8 [N, K] (K-fast), z = raw int8 [G, N], sc = f32 [G, N], G = K // 128
  dot: out[n] = sum_g ( (xq_g . w_g[n]) - z_g[n]*sum(xq_g) ) * sc_g[n],  xq int8 @ scale 7.
TP4 shards (N-slice 4352 for gate/up; K-slice 4352 for down):
  gu  = concat(gate_rows[nsl], up_rows[nsl])  [8704, 5120] i8
  gu_z/gu_sc [40, 8704]; dn [5120, 4352]; dn_z/dn_sc [34, 5120]
Bit-exactness vs real_mlp bins is THE gate for this module (test_weights.py).
"""
import json
import struct

import numpy as np

_HDR_CACHE: dict = {}


def _hdr(model_dir: str, shard: str) -> dict:
    if (model_dir, shard) not in _HDR_CACHE:
        with open(f"{model_dir}/{shard}", "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            _HDR_CACHE[(model_dir, shard)] = json.loads(f.read(n))
    return _HDR_CACHE[(model_dir, shard)]


def _raw(model_dir: str, wm: dict, key: str):
    s = wm[key]
    t = _hdr(model_dir, s)[key]
    with open(f"{model_dir}/{s}", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + n + t["data_offsets"][0])
        return f.read(t["data_offsets"][1] - t["data_offsets"][0]), t


def _wraw_z_sc(model_dir: str, wm: dict, key: str):
    """-> (w [N,K] int8 raw, z [G,N] int8, sc [G,N] f32). Exact mlp_prep.wraw_z_sc."""
    qw, tw = _raw(model_dir, wm, key + ".qweight")
    qz, _ = _raw(model_dir, wm, key + ".qzeros")
    sc, _ = _raw(model_dir, wm, key + ".scales")
    K4, N = tw["shape"]
    K = K4 * 4
    qw = np.frombuffer(qw, np.int32).reshape(K4, N)
    qz = np.frombuffer(qz, np.int32).reshape(K // 128, N // 4)
    sc = np.frombuffer(sc, np.float16).astype(np.float32).reshape(K // 128, N)
    u = np.empty((K, N), np.uint8)
    for b in range(4):
        u[b::4, :] = ((qw >> (8 * b)) & 0xFF).astype(np.uint8)
    w = (u.astype(np.int16) - 256 * (u > 127)).astype(np.int8)
    zu = np.empty((K // 128, N // 4, 4), np.uint8)
    for b in range(4):
        zu[:, :, b] = ((qz >> (8 * b)) & 0xFF).astype(np.uint8)
    z = (zu.astype(np.int16) - 256 * (zu > 127)).astype(np.int8).reshape(K // 128, N)
    return w.T, z, sc


def build_mlp_shards(model_dir: str, layer: int, rank: int,
                     key_prefix: str = "model.language_model.layers.") -> dict:
    """Build the TP4 MLP shard set for one layer/rank. Returns numpy arrays."""
    with open(f"{model_dir}/model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    L = f"{key_prefix}{layer}."
    Wg_raw, Wg_z, Wg_sc = _wraw_z_sc(model_dir, wm, L + "mlp.gate_proj")
    Wu_raw, Wu_z, Wu_sc = _wraw_z_sc(model_dir, wm, L + "mlp.up_proj")
    Wd_raw, Wd_z, Wd_sc = _wraw_z_sc(model_dir, wm, L + "mlp.down_proj")
    nsl = slice(rank * 4352, (rank + 1) * 4352)
    ksl = slice(rank * 4352, (rank + 1) * 4352)
    zsl = slice(rank * 34, (rank + 1) * 34)
    gu = np.concatenate([Wg_raw[nsl], Wu_raw[nsl]], axis=0).astype(np.int8)
    gu_z = np.concatenate([Wg_z[:, nsl], Wu_z[:, nsl]], axis=1).astype(np.int8)
    gu_sc = np.concatenate([Wg_sc[:, nsl], Wu_sc[:, nsl]], axis=1).astype(np.float32)
    dn = Wd_raw[:, ksl].astype(np.int8)
    dn_z = Wd_z[zsl].astype(np.int8)
    dn_sc = Wd_sc[zsl].astype(np.float32)
    return {"gu": gu, "gu_z": gu_z, "gu_sc": gu_sc,
            "dn": dn, "dn_z": dn_z, "dn_sc": dn_sc}
