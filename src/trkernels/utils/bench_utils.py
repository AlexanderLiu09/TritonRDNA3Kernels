"""Shared inputs, reporting, and environment checks for Qwen3.5 experiments.

Used by benchmarking and verification. Token construction and stock-backend
checks are Qwen-specific; model loading, timing, and numerical comparisons live
in their respective modules and scripts.
"""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch


STOCK_BACKENDS = {
    "prefill_conv": "causal_conv1d", "decode_conv": "causal_conv1d",
    "prefill_delta": "fla", "decode_delta": "fla",
}


PROSE = (
    "The city library reopened after three years of renovation, and the reading rooms "
    "were full within a week. The architects kept the old stone facade but replaced "
    "the interior with light wood shelving and tall windows. Visitors mostly praised "
    "the change, though some missed the narrow corridors and the smell of the old "
    "archive in the basement. A librarian explained how the collection was arranged. "
    "Books about local history stood beside maps, photographs, and handwritten letters. "
    "At a nearby table, a student compared two accounts of the same journey and wrote "
    "down the details on which they disagreed. Outside, the rain stopped, and people "
    "began arriving for an evening discussion about the town and its future. "
)


ENV_KEYS = (
    "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
    "TORCH_ROCM_FA_PREFER_CK", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
    "PYTORCH_ROCM_ARCH",
)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(model_path):
    """Compatibility fields, captured before candidate attention flags change."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as stock

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        raise RuntimeError("Unset HSA_OVERRIDE_GFX_VERSION; this verifier targets native RDNA3")
    if not torch.cuda.is_available():
        raise RuntimeError("Capture/compare require GPU access; --self-test is CPU-only")
    index_path = model_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shards = {}
    for name in sorted(set(index["weight_map"].values())):
        stat = (model_path / name).stat()
        shards[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    props = torch.cuda.get_device_properties(0)
    return {
        "model_path": str(model_path),
        "config_sha256": file_hash(model_path / "config.json"),
        "checkpoint_index_sha256": file_hash(index_path), "checkpoint_shards": shards,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "triton", "transformers", "flash-linear-attention", "causal-conv1d",
        )},
        "torch_hip": torch.version.hip, "stock_sha256": file_hash(stock.__file__),
        "gpu": props.name, "architecture": getattr(props, "gcnArchName", None),
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
        "sdpa_flags": {name: getattr(torch.backends.cuda, name)() for name in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
        )},
        "rocm_fa_preference": str(torch.backends.cuda.preferred_rocm_fa_library()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "dtype": "torch.bfloat16", "batch_size": 1,
    }


def stock_bindings(model):
    expected = {
        "causal_conv1d_fn": ("causal_conv1d", "causal_conv1d_fn"),
        "causal_conv1d_update": ("causal_conv1d", "causal_conv1d_update"),
        "chunk_gated_delta_rule": ("fla", "chunk_gated_delta_rule"),
        "recurrent_gated_delta_rule": ("fla", "fused_recurrent_gated_delta_rule"),
    }
    bindings = {}
    for i, layer in enumerate(model.model.layers):
        if not hasattr(layer, "linear_attn"):
            continue
        bindings[str(i)] = {}
        for attr, (module_prefix, name) in expected.items():
            fn = getattr(layer.linear_attn, attr, None)
            if (fn is None or not fn.__module__.startswith(module_prefix + ".")
                    or fn.__name__ != name):
                raise RuntimeError(f"Stock layer {i} {attr} differs from audited Baseline A")
            bindings[str(i)][attr] = f"{fn.__module__}.{fn.__name__}"
    if not bindings or model.config._attn_implementation != "sdpa":
        raise RuntimeError("Expected stock linear-attention layers and SDPA; rerun the stock audit")
    return bindings


def make_cases(tokenizer, prompt_lengths, decode_steps):
    """Repeat a fixed passage as necessary, then save exact token slices."""
    required = max(prompt_lengths) + decode_steps
    text = PROSE
    tokens = tokenizer.encode(text, add_special_tokens=False)
    while len(tokens) < required:
        text += PROSE
        tokens = tokenizer.encode(text, add_special_tokens=False)
    return [{"name": f"prompt_{length}", "prompt_ids": tokens[:length],
             "continuation_ids": tokens[length:length + decode_steps]}
            for length in prompt_lengths]
