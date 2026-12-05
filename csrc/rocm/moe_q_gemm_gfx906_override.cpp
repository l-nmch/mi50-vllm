// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Overrides the gfx906 MoE W4A16 ops of an already built _rocm_C with the
// kernel of moe_q_gemm_gfx906.cu, so an image layered over a prebuilt base can
// ship a kernel fix without rebuilding the whole extension.
//
// Build (see images/v31-dflash/Dockerfile.kernels): compile together with
// moe_q_gemm_gfx906.cu, renaming `vllm`, `moe_gptq_gemm_gfx906` and
// `take_moe_m1_dispatch_path` so no symbol collides with _rocm_C. Load with
// torch.ops.load_library() after _rocm_C.

#include <torch/all.h>
#include <torch/library.h>

void moe_gptq_gemm_gfx906(torch::Tensor a, torch::Tensor c,
                          torch::Tensor b_q_weight, torch::Tensor b_scales,
                          torch::Tensor b_qzeros, torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t top_k,
                          int64_t block_size_m, bool mul_topk_weight,
                          int64_t output_topk, int64_t zero_offset);

int64_t take_moe_m1_dispatch_path();

// The string literals are the op names registered by _rocm_C; macros do not
// expand inside them, so the renaming above leaves them alone.
TORCH_LIBRARY_IMPL(_rocm_C, CUDA, m) {
  m.impl("moe_gptq_gemm_gfx906", &moe_gptq_gemm_gfx906);
}

TORCH_LIBRARY_IMPL(_rocm_C, CompositeExplicitAutograd, m) {
  m.impl("take_moe_m1_dispatch_path", &take_moe_m1_dispatch_path);
}
