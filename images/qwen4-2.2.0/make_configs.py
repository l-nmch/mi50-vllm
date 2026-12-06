"""Derive the two config.json files the Qwen4 image needs from the checkpoints as published.

The 2.2.0 image registers the model as ``qwen4_exp`` (architecture
``Qwen4ExpForConditionalGeneration``) and calls the sparse-attention layers
``qwen_sparse_attention``. The checkpoints use the ``qwen4_moe`` names, so each one is mounted
under a rewritten config.json:

    python3 make_configs.py MODEL_DIR TOKENIZER_DIR OUT_DIR

writes OUT_DIR/config.model.json (mount over MODEL_DIR/config.json) and
OUT_DIR/config.tokenizer.json (mount over TOKENIZER_DIR/config.json).
"""

import copy
import json
import sys
from pathlib import Path

LAYER_TYPES = {"full_attention": "qwen_sparse_attention", "indexed_attention": "qwen_sparse_attention"}


def rename_layers(cfg: dict) -> None:
    text = cfg["text_config"]
    text["layer_types"] = [LAYER_TYPES.get(t, t) for t in text["layer_types"]]


def model_config(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    out["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    out["model_type"] = "qwen4_exp"
    out["dtype"] = "bfloat16"
    out["use_cache"] = False
    out["transformers_version"] = "5.23.0"
    text = out["text_config"]
    text["model_type"] = "qwen4_exp_text"
    text["norm_topk_prob"] = True
    text["number_of_conv_states"] = 3
    text["pad_token_id"] = 248044
    text["seed"] = 1234
    rename_layers(out)
    vision = out["vision_config"]
    vision["model_type"] = "qwen4_exp_vision"
    vision["dtype"] = "bfloat16"
    vision["rope_parameters"] = {"rope_theta": 10000.0, "rope_type": "axial"}
    return out


def tokenizer_config(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    rename_layers(out)
    return out


def main() -> None:
    model_dir, tokenizer_dir, out_dir = (Path(a) for a in sys.argv[1:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    for src, name, convert in (
        (model_dir / "config.json", "config.model.json", model_config),
        (tokenizer_dir / "config.json", "config.tokenizer.json", tokenizer_config),
    ):
        (out_dir / name).write_text(json.dumps(convert(json.loads(src.read_text())), indent=4) + "\n")
        print("wrote", out_dir / name)


if __name__ == "__main__":
    main()
