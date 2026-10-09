# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.utils import get_draft_quant_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

logger = init_logger(__name__)


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # "auto" KV dtype is resolved inside Attention against
    # get_current_vllm_config().model_config — still the TARGET's ModelConfig
    # here (fp16 under --dtype half), so a bf16 draft would get an fp16 cache
    # tensor while the flash-cache writer stores bf16 bits raw into it and the
    # reader reinterprets them as fp16: silently corrupted draft attention.
    # Resolve "auto" against the drafter's own dtype instead; explicit dtypes
    # pass through unchanged. (Port of curvedinf/int8-vllm 29d0f9845.)
    draft_kv_dtype = (
        speculative_config.kv_cache_dtype
        if speculative_config.kv_cache_dtype is not None
        else vllm_config.cache_config.cache_dtype
    )
    if draft_kv_dtype == "auto":
        draft_kv_dtype = {
            torch.bfloat16: "bfloat16",
            torch.float16: "float16",
        }.get(draft_model_config.dtype, "auto")
    logger.info_once(
        "DFlash draft KV cache dtype: %s (draft compute dtype %s)",
        draft_kv_dtype,
        draft_model_config.dtype,
    )
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        # INT8-PACKED-1: the draft must be built with ITS OWN quantization
        # scheme, not the target's. The two configs differ in their ignore
        # lists (the W8 draft preserves candidate_selector/_conv as fp16;
        # a target's scheme would quantize them), and a misclassified module
        # ends in a wrong-shaped dequant whose pointwise kernel faults.
        quant_config=get_draft_quant_config(vllm_config),
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=replace(vllm_config.cache_config, cache_dtype=draft_kv_dtype),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head

    return dflash_model
