#!/bin/bash
# Rebuild the multikv overlay and verify the patch is actually inside the image.
# NOTE: re-generate multi_connector.patched.py from the new base image after any 1.39-kv -> 1.4x bump,
# otherwise this ships a stale copy of a version-sensitive vLLM file.
set -eu
cd "$(dirname "$0")"
docker build -t v31-dflash:1.39-kv-multikv .
docker run --rm --entrypoint python3 v31-dflash:1.39-kv-multikv -c "
p='/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py'
src=open(p).read()
assert 'PATCH (2026-11-03)' in src, 'patch missing'
import py_compile
py_compile.compile(p, doraise=True)
print('multikv overlay OK')"
