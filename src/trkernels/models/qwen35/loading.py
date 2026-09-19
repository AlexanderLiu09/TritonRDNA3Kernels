"""Load the installed and vendored text models with identical checkpoint checks."""

import json

import torch


def check_loaded_weights(model, model_path, loading_info):
    """Catch failed text-prefix remapping before executing the model."""
    from safetensors import safe_open

    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading_info.get(field):
            raise RuntimeError(f"Checkpoint loading {field}: {loading_info[field]}")
    # Vision and multi-token-prediction weights are intentionally unused by the
    # text-only class. Unconsumed language-model weights indicate a bad remap.
    unexpected = [key for key in loading_info.get("unexpected_keys", [])
                  if not key.startswith(("model.visual.", "visual.", "mtp.", "model.mtp."))]
    if unexpected:
        raise RuntimeError(f"Unexpected text checkpoint keys: {unexpected[:10]}")
    key = "model.language_model.layers.0.linear_attn.A_log"
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    with safe_open(str(model_path / index["weight_map"][key]), framework="pt", device="cpu") as handle:
        expected = handle.get_tensor(key)
    actual = model.model.layers[0].linear_attn.A_log.detach().cpu()
    if not torch.equal(actual, expected.to(actual.dtype)):
        raise RuntimeError("Loaded A_log does not match checkpoint")
    if model.config.tie_word_embeddings:
        if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
            raise RuntimeError("Expected tied embedding/lm_head weights")


def load_stock_model(model_path):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True).get_text_config()
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16,
        local_files_only=True, output_loading_info=True,
    )
    check_loaded_weights(model, model_path, info)
    return model.to("cuda:0").eval()


def load_vendored_model(model_path, backends):
    from transformers import AutoConfig
    from trkernels.models.qwen35.adapters import set_backends
    from trkernels.models.qwen35.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True).get_text_config()
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        key_mapping={r"^model\.language_model\.": "model."},
        local_files_only=True, output_loading_info=True,
    )
    check_loaded_weights(model, model_path, info)
    set_backends(model, **backends)
    return model.to("cuda:0").eval()
