#!/bin/bash
# build_mgk_serve.sh — build the serving rail .so. RUN INSIDE the vllm-gfx906 container
# (image ROCm 7.1.4); the host ROCm is 6.3.4 and produces .so that cannot load here.
# GDN spec kernel is built twice; the op picks by sequence count:
#   r64  (BV=64,  512 thr, occ 3) -> N < 10  (best at N=1..8)
#   r128 (BV=128, 512 thr, occ 2) -> N >= 10 (best at the warmup/profile shape)
set -e
cd "$(dirname "$0")"
mkdir -p kernels build_obj
O=build_obj

hipcc -O3 --offload-arch=gfx906 -fPIC -c -DBV=64 -DNT=512 -DOCC=3 \
    -DKNAME=mgk_gdn_spec_r64_kernel -DLNAME=mgk_gdn_spec_r64_launch \
    mgk_gdn_spec_rr.hip -o $O/r64_hip.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c -DBV=64 -DNT=512 -DOCC=3 \
    -DKNAME=mgk_gdn_spec_r64_kernel -DLNAME=mgk_gdn_spec_r64_launch \
    mgk_gdn_spec_rr_ext.cpp -o $O/r64_ext.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c -DBV=128 -DNT=512 -DOCC=2 \
    -DKNAME=mgk_gdn_spec_r128_kernel -DLNAME=mgk_gdn_spec_r128_launch \
    mgk_gdn_spec_rr.hip -o $O/r128_hip.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c -DBV=128 -DNT=512 -DOCC=2 \
    -DKNAME=mgk_gdn_spec_r128_kernel -DLNAME=mgk_gdn_spec_r128_launch \
    mgk_gdn_spec_rr_ext.cpp -o $O/r128_ext.o

hipcc -O3 --offload-arch=gfx906 -fPIC -c mgk_serve.cpp -o $O/serve.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c mgk_mlp_serve_ext.cpp -o $O/mlp_ext.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c mgk_mlp_glue.cpp -o $O/mlp_glue.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c mgk_gdn_dec_ext.cpp -o $O/gdn_dec_ext.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c mgk_gdn_spec_ext.cpp -o $O/gdn_spec_ext.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c kernels/mgk_mlp_kernel.hip -o $O/mlp_kernel.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c kernels/mgk_gdn_dec.hip -o $O/gdn_dec_kernel.o
hipcc -O3 --offload-arch=gfx906 -fPIC -c kernels/mgk_gdn_spec.hip -o $O/gdn_spec_kernel.o

hipcc -O3 --offload-arch=gfx906 -fPIC -shared $O/*.o -o libmgk_serve.so
echo "built: $(pwd)/libmgk_serve.so"
nm -D libmgk_serve.so | grep -E "mgk_gdn_spec_r(64|128)_launch|mgk_gdn_spec_launch" || true
hipcc -O3 --offload-arch=gfx906 mgk_mlp_smoke.cpp -o mgk_mlp_smoke -L. -lmgk_serve -Wl,-rpath,'$ORIGIN'
echo "built: $(pwd)/mgk_mlp_smoke"
