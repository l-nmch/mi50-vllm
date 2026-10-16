#!/bin/bash
# build_mgk_serve.sh — build the serving rail .so (run on localhost with ROCm).
# Kernel sources: kernels/mgk_mlp_kernel.hip = `sed -n '1,197p' megakernel-proto/mlp_layer3.hip`
# (standalone main() excluded). Re-sync that extract when the vehicle kernel changes.
set -e
cd "$(dirname "$0")"
mkdir -p kernels
hipcc -O3 --offload-arch=gfx906 -fPIC -shared \
    mgk_serve.cpp mgk_mlp_serve_ext.cpp kernels/mgk_mlp_kernel.hip \
    -o libmgk_serve.so
echo "built: $(pwd)/libmgk_serve.so"
nm -D libmgk_serve.so | grep -E "mgk_serve|mgk_mlp" || true
hipcc -O3 --offload-arch=gfx906 mgk_mlp_smoke.cpp -o mgk_mlp_smoke -L. -lmgk_serve -Wl,-rpath,'$ORIGIN'
echo "built: $(pwd)/mgk_mlp_smoke"
