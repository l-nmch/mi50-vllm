#!/bin/bash
# build_mgk_serve.sh — build the serving rail .so (run on localhost with ROCm).
# Real kernels get appended as .hip objects and linked here.
set -e
cd "$(dirname "$0")"
hipcc -O3 --offload-arch=gfx906 -fPIC -shared mgk_serve.cpp -o libmgk_serve.so
echo "built: $(pwd)/libmgk_serve.so"
nm -D libmgk_serve.so | grep mgk_serve
