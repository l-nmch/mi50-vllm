# docker/mc0314 — p2p-tools snapshot (vendored)

These two files were baked into the deployed `v31-dflash:1.42-mc0314` image
from `bradgharrison/p2p-tools` (not this repo) and are vendored here so the
image is reproducible from a fresh clone of this repo.

- `mooncake.json` — Mooncake KV-store config used by the p2p/proxy path
  (deployed at `/mc/mooncake.json`).
- `proxy.py` — Mooncake connector proxy (deployed at `/proxy.py`).

Snapshot taken from the running image `v31-dflash:1.42-mc0314` on 2026-11-13
(sha256 `3cc41f5b4b7f…` / `be6d579ba795…`). If p2p-tools moves on, re-vendor
from there and note the date.

The recipe that baked them (`Dockerfile.mc0314`, repo root) is retired and deleted — the shipped image
is built by `images/v31-dflash/Dockerfile.kernels` on top of the published base. These two files stay
because `disagg/compose.yml` still mounts `mooncake.json`.
