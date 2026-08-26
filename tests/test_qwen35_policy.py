"""CPU-only policy, registry, and fake-model binding tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from trkernels.bench.qwen35 import (
    BackendRegistry,
    BackendSpec,
    DecodeExtensionHooks,
    PhasePolicy,
    PolicyError,
    RunPolicy,
    UnavailableBackendError,
    UnknownBackendError,
    build_registry,
    decode_policy,
    install_policy,
    stock_policy,
    validate_decode_mvp_policy,
)


def test_policy_json_round_trip():
    policy = decode_policy("fla", "torch")
    assert RunPolicy.from_json(policy.to_json()) == policy
    assert RunPolicy.from_dict(policy.to_dict()) == policy


def test_stock_policy_matches_audited_decode_backends():
    policy = stock_policy()
    assert policy.prefill == PhasePolicy("torch", "fla", "sdpa_auto")
    assert policy.decode == PhasePolicy("torch", "fla", "sdpa_auto")
    validate_decode_mvp_policy(policy)


@pytest.mark.parametrize(
    "policy,match",
    [
        (
            RunPolicy(
                PhasePolicy("fla", "fla", "sdpa_auto"),
                PhasePolicy("torch", "torch", "sdpa_auto"),
            ),
            "fixes prefill",
        ),
        (
            RunPolicy(
                PhasePolicy("torch", "fla", "math"),
                PhasePolicy("torch", "torch", "sdpa_auto"),
            ),
            "attention",
        ),
        (
            RunPolicy(
                PhasePolicy("torch", "fla", "sdpa_auto"),
                PhasePolicy("mystery", "torch", "sdpa_auto"),
            ),
            "unknown decode convolution",
        ),
    ],
)
def test_invalid_mvp_policies_fail(policy, match):
    with pytest.raises(PolicyError, match=match):
        validate_decode_mvp_policy(policy)


def test_registry_resolves_known_backend_and_rejects_unknown():
    registry = build_registry()
    spec = registry.resolve("decode_convolution", "torch")
    assert spec.provider == "torch"
    assert spec.operation == "decode_convolution"
    assert spec.available
    with pytest.raises(UnknownBackendError, match="unknown decode_delta_rule"):
        registry.resolve("decode_delta_rule", "not_registered")


def test_unavailable_backend_fails_explicitly():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            operation="decode_convolution",
            provider="optional",
            callable=None,
            available=False,
            source="optional package",
            evidence="package is not installed",
        )
    )
    with pytest.raises(UnavailableBackendError, match="package is not installed"):
        registry.resolve("decode_convolution", "optional")


def test_missing_trkernels_hooks_never_fall_back():
    registry = build_registry()
    with pytest.raises(UnavailableBackendError, match="no callable was supplied"):
        registry.resolve("decode_convolution", "trkernels")
    with pytest.raises(UnavailableBackendError, match="no callable was supplied"):
        registry.resolve("decode_delta_rule", "trkernels")


def test_extension_hooks_register_exact_callables():
    def convolution(*args, **kwargs):
        return args[0]

    def delta_rule(*args, **kwargs):
        return args[0], kwargs.get("initial_state")

    registry = build_registry(DecodeExtensionHooks(convolution, delta_rule))
    assert registry.resolve("decode_convolution", "trkernels").callable is convolution
    assert registry.resolve("decode_delta_rule", "trkernels").callable is delta_rule


class _FakeLinearAttention:
    causal_conv1d_fn = object()
    causal_conv1d_update = object()
    chunk_gated_delta_rule = object()
    recurrent_gated_delta_rule = object()


class _FakeLinearLayer:
    def __init__(self):
        self.linear_attn = _FakeLinearAttention()


class _FakeAttentionLayer:
    def __init__(self):
        self.self_attn = SimpleNamespace(marker="unchanged")


def _fake_model():
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)]
    layers = [
        _FakeLinearLayer() if kind == "linear_attention" else _FakeAttentionLayer()
        for kind in layer_types
    ]
    return SimpleNamespace(
        config=SimpleNamespace(layer_types=layer_types, _attn_implementation="sdpa"),
        model=SimpleNamespace(layers=layers),
    )


def test_fake_model_binding_covers_24_gdn_and_leaves_8_attention_modules():
    model = _fake_model()
    attention_before = [
        layer.self_attn for layer in model.model.layers if hasattr(layer, "self_attn")
    ]
    registry = build_registry()
    manifest = install_policy(model, decode_policy("fla", "fla"), registry)

    assert manifest["layers"]["linear_attention"] == 24
    assert manifest["layers"]["full_attention"] == 8
    assert manifest["resolved"]["decode_convolution"]["provider"] == "fla"
    assert manifest["resolved"]["decode_delta_rule"]["provider"] == "fla"
    assert manifest["resolved"]["attention"]["binding"] == "unchanged"

    linear_modules = [
        layer.linear_attn for layer in model.model.layers if hasattr(layer, "linear_attn")
    ]
    assert all(module.causal_conv1d_fn is None for module in linear_modules)
    assert all(module.causal_conv1d_update is not None for module in linear_modules)
    assert all(module.chunk_gated_delta_rule is not None for module in linear_modules)
    assert all(module.recurrent_gated_delta_rule is not None for module in linear_modules)
    attention_after = [
        layer.self_attn for layer in model.model.layers if hasattr(layer, "self_attn")
    ]
    assert all(before is after for before, after in zip(attention_before, attention_after, strict=True))
    assert all(module.marker == "unchanged" for module in attention_after)


def test_install_rejects_non_hybrid_fake_model():
    model = _fake_model()
    model.config.layer_types = ["linear_attention"] * 32
    model.model.layers = [_FakeLinearLayer() for _ in range(32)]
    with pytest.raises(Exception, match="hybrid model"):
        install_policy(model, stock_policy(), build_registry())
