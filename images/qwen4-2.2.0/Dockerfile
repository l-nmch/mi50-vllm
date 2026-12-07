# syntax=docker/dockerfile:1
#
# Overlay on the published 2.2.0 image (vLLM 0.35.0.dev0, whose sources are not in
# this tree), adding the two gfx906 MoE changes of this branch:
#   - the W4A16 dequantisation fix, as an op override over the prebuilt _rocm_C;
#   - the opt-in symmetric GPTQ path (VLLM_GFX906_GPTQ_MOE=1), as a patch;
# and repairing two defects of the published image (boot-fixes.patch):
#   - _allocate_kv_cache_buffer raises NameError and returns nothing;
#   - a KV geometry log line reads a removed KVCacheGroup attribute;
#   - GFX906_HIP is missing from the WNA16 backend priority list, so MoE runs
#     on the generic Triton kernel; its safety gates and weight processing
#     dispatch are missing too.
# One COPY and one RUN: the base is close to the overlay2 layer cap.
#
#   docker build -f images/qwen4-2.2.0/Dockerfile -t mi50-vllm:2.2.0-moefix .

ARG BASE=hermesbradgharrison/mi50-vllm:2.2.0
FROM ${BASE}

ARG _PKG=/usr/local/lib/python3.12/dist-packages

COPY . /src

RUN set -eux; \
    torch="$(python3 -c 'import torch,os;print(os.path.dirname(torch.__file__))')"; \
    abi="$(python3 -c 'import torch;print(int(torch.compiled_with_cxx11_abi()))')"; \
    mkdir -p /stage/lib; \
    python3 /src/cmake/hipify.py -p /src/csrc -o /stage/hip /src/csrc/rocm/moe_q_gemm_gfx906.cu \
        /src/csrc/rocm/moe_q_gemm_gfx906_override.cpp > /stage/hipified.txt; \
    hipcc -O3 --offload-arch=gfx906 -std=c++20 --shared -fPIC -DUSE_ROCM -D_GLIBCXX_USE_CXX11_ABI="$abi" \
        -Dvllm=vllm_moe_override -Dmoe_gptq_gemm_gfx906=moe_gptq_gemm_gfx906_override \
        -Dtake_moe_m1_dispatch_path=take_moe_m1_dispatch_path_override \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I/opt/rocm/include \
        -x hip $(tail -n 2 /stage/hipified.txt) -o /stage/lib/gfx906_moe_override.so \
        -L"$torch/lib" -ltorch -ltorch_hip -ltorch_cpu -lc10 -lc10_hip; \
    install -m755 /stage/lib/gfx906_moe_override.so /usr/local/lib/gfx906_moe_override.so; \
    install -m644 /src/vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py \
        "${_PKG}/vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py"; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/gptq-moe.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/boot-fixes.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/skinny-gfx906.patch; \
    hipcc -O3 --offload-arch=gfx906 -std=c++17 --shared -fPIC /src/csrc/rocm/gfx906_tiled/gemm_tiled_gfx906.cu \
        -o /usr/local/lib/gemm906_tiled.so; \
    install -m644 /src/vllm/model_executor/layers/gfx906_tiled_gemm.py \
        "${_PKG}/vllm/model_executor/layers/gfx906_tiled_gemm.py"; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/tiled-gemm-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/tiled-linear-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/tiled-lmhead-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/qsa-rows-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/qsa-sparse-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/pinned-exact-gfx906.patch; \
    patch -d "${_PKG}" -p1 --fuzz=0 < /src/images/qwen4-2.2.0/qsa-fp8-bits-gfx906.patch; \
    grep -q "return gfx906 + prioritize_humming" "${_PKG}/vllm/model_executor/layers/fused_moe/oracle/int_wna16.py"; \
    grep -q "_is_gptq_sym_moe" "${_PKG}/vllm/model_executor/layers/fused_moe/oracle/int_wna16.py"; \
    grep -q "_MOE_KERNEL_OVERRIDE" "${_PKG}/vllm/model_executor/layers/fused_moe/experts/gfx906_w4a16_moe.py"; \
    test -s /usr/local/lib/gfx906_moe_override.so; \
    rm -rf /src /stage
