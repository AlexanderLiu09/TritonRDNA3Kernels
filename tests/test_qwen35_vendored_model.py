"""CPU structure tests for the vendored Qwen3.5 model (no weights, no GPU).

These pass before the TODO(human) dispatch regions are written: they only
instantiate the model and exercise backend selection, never forward.
"""

from __future__ import annotations

import pytest
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from trkernels.bench.qwen35 import (
    DEFAULT_BACKENDS,
    get_backends,
    resolve_backends,
    set_backends,
)
from trkernels.bench.qwen35.modeling_qwen3_5 import Qwen3_5ForCausalLM


LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


@pytest.fixture
def tiny_model():
    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=list(LAYER_TYPES),
    )
    return Qwen3_5ForCausalLM(config)


def test_layer_structure(tiny_model):
    layers = tiny_model.model.layers
    assert len(layers) == len(LAYER_TYPES)
    for index, layer_type in enumerate(LAYER_TYPES):
        if layer_type == "linear_attention":
            assert hasattr(layers[index], "linear_attn")
        else:
            assert hasattr(layers[index], "self_attn")


def test_default_backends(tiny_model):
    assert get_backends(tiny_model) == DEFAULT_BACKENDS


def test_set_backends_updates_every_linear_layer(tiny_model):
    applied = set_backends(tiny_model, decode_conv="trkernels", decode_delta="trkernels")
    assert applied == {
        **DEFAULT_BACKENDS,
        "decode_conv": "trkernels",
        "decode_delta": "trkernels",
    }
    for layer in tiny_model.model.layers:
        linear = getattr(layer, "linear_attn", None)
        if linear is None:
            continue
        assert linear.decode_conv_backend == "trkernels"
        assert linear.decode_delta_backend == "trkernels"
        assert linear.prefill_conv_backend == DEFAULT_BACKENDS["prefill_conv"]
        assert linear.prefill_delta_backend == DEFAULT_BACKENDS["prefill_delta"]
    assert get_backends(tiny_model) == applied


def test_set_backends_resets_unspecified_seams(tiny_model):
    set_backends(tiny_model, decode_conv="fla")
    applied = set_backends(tiny_model, decode_delta="torch")
    assert applied["decode_conv"] == DEFAULT_BACKENDS["decode_conv"]
    assert get_backends(tiny_model)["decode_conv"] == DEFAULT_BACKENDS["decode_conv"]


def test_unknown_seam_rejected(tiny_model):
    with pytest.raises(ValueError, match="unknown seams"):
        set_backends(tiny_model, attention="sdpa")


def test_unknown_backend_rejected(tiny_model):
    with pytest.raises(ValueError, match="decode_conv backend"):
        set_backends(tiny_model, decode_conv="cudnn")


def test_resolve_backends_merges_defaults():
    resolved = resolve_backends(decode_delta="trkernels")
    assert resolved == {**DEFAULT_BACKENDS, "decode_delta": "trkernels"}


def test_set_backends_requires_model_layers():
    with pytest.raises(RuntimeError, match="model.layers"):
        set_backends(object())
