"""ROCm contract tests for Qwen3.5 decode backend adapters."""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from trkernels.bench.qwen35 import AuditCounters, build_registry, install_policy, stock_policy
from trkernels.bench.qwen35.adapters import (
    external_decode_convolution,
    fla_decode_convolution,
    fla_decode_delta_rule,
    torch_decode_convolution,
    torch_decode_delta_rule,
)
from trkernels.bench.qwen35.runner import BF16_REL_TOL, FP32_STATE_REL_TOL


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No ROCm/cuda device detected"
)


def _relative_error(actual, expected):
    return float(
        torch.linalg.vector_norm((actual - expected).float())
        / torch.linalg.vector_norm(expected.float())
    )


def _conv_inputs(dtype=torch.bfloat16, channels=64):
    torch.manual_seed(4)
    hidden = torch.randn(1, channels, 1, device="cuda", dtype=dtype)
    state = torch.randn(1, channels, 4, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    return hidden, state, weight


@requires_gpu
def test_torch_and_fla_convolution_contract_and_cache_parity():
    hidden, initial_state, weight = _conv_inputs()
    torch_state = initial_state.clone()
    fla_state = initial_state.clone()
    torch_pointer = torch_state.data_ptr()
    fla_pointer = fla_state.data_ptr()

    torch_output = torch_decode_convolution(hidden, torch_state, weight, None, "silu")
    fla_output = fla_decode_convolution(hidden, fla_state, weight, None, "silu")
    torch.cuda.synchronize()

    assert torch_output.shape == hidden.shape
    assert fla_output.shape == hidden.shape
    assert torch_output.dtype == hidden.dtype
    assert fla_output.dtype == hidden.dtype
    assert torch_state.data_ptr() == torch_pointer
    assert fla_state.data_ptr() == fla_pointer
    assert torch.equal(torch_state, fla_state)
    assert _relative_error(fla_output, torch_output) < BF16_REL_TOL


@requires_gpu
@pytest.mark.skipif(
    importlib.util.find_spec("causal_conv1d") is None,
    reason="optional causal_conv1d package is absent",
)
def test_external_causal_conv1d_contract():
    hidden, initial_state, weight = _conv_inputs()
    reference_state = initial_state.clone()
    external_state = initial_state.clone()
    reference = torch_decode_convolution(hidden, reference_state, weight, None, "silu")
    output = external_decode_convolution(hidden, external_state, weight, None, "silu")
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert torch.equal(external_state, reference_state)
    assert _relative_error(output, reference) < BF16_REL_TOL


def _delta_inputs(dtype=torch.bfloat16):
    torch.manual_seed(9)
    q = torch.randn(1, 1, 2, 64, device="cuda", dtype=dtype)
    k = torch.randn(1, 1, 2, 64, device="cuda", dtype=dtype)
    v = torch.randn(1, 1, 2, 64, device="cuda", dtype=dtype)
    g = F.logsigmoid(torch.randn(1, 1, 2, device="cuda", dtype=torch.float32))
    beta = torch.randn(1, 1, 2, device="cuda", dtype=torch.float32).sigmoid()
    state = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float32)
    return q, k, v, g, beta, state


@requires_gpu
def test_torch_and_fla_recurrence_parity_with_common_external_normalization():
    """A common Q/K materialization isolates the recurrent implementations."""

    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    q, k, v, g, beta, state = _delta_inputs()
    q = l2norm(q, dim=-1, eps=1e-6).contiguous()
    k = l2norm(k, dim=-1, eps=1e-6).contiguous()
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": False,
    }
    torch_output, torch_state = torch_decode_delta_rule(q, k, v, **kwargs)
    fla_output, fla_state = fla_decode_delta_rule(q, k, v, **kwargs)
    torch.cuda.synchronize()

    assert torch_output.shape == q.shape
    assert fla_output.shape == q.shape
    assert torch_output.dtype == q.dtype
    assert fla_output.dtype == q.dtype
    assert torch_state.shape == state.shape
    assert fla_state.shape == state.shape
    assert torch_state.dtype == torch.float32
    assert fla_state.dtype == torch.float32
    assert _relative_error(fla_output, torch_output) < BF16_REL_TOL
    assert _relative_error(fla_state, torch_state) < FP32_STATE_REL_TOL


@requires_gpu
def test_torch_and_fla_native_normalization_are_bf16_compatible():
    """Native normalization locations need BF16 compatibility, not fp32 identity."""

    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    q, k, v, g, beta, state = _delta_inputs()
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    torch_output, torch_state = torch_decode_delta_rule(q, k, v, **kwargs)
    fla_output, fla_state = fused_recurrent_gated_delta_rule(q, k, v, **kwargs)
    torch.cuda.synchronize()

    assert torch_output.shape == q.shape
    assert fla_output.shape == q.shape
    assert torch_output.dtype == q.dtype
    assert fla_output.dtype == q.dtype
    assert torch_state.shape == state.shape
    assert fla_state.shape == state.shape
    assert torch_state.dtype == torch.float32
    assert fla_state.dtype == torch.float32
    assert torch.isfinite(torch_state).all()
    assert torch.isfinite(fla_state).all()
    assert _relative_error(fla_output, torch_output) < BF16_REL_TOL
    assert _relative_error(fla_state, torch_state) < BF16_REL_TOL


class _Linear:
    causal_conv1d_fn = None
    causal_conv1d_update = None
    chunk_gated_delta_rule = None
    recurrent_gated_delta_rule = None


class _Layer:
    def __init__(self, kind):
        if kind == "linear_attention":
            self.linear_attn = _Linear()
        else:
            self.self_attn = object()


@requires_gpu
def test_audit_counters_report_24_calls_per_decode_token():
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)]
    model = type("Fake", (), {})()
    model.config = type(
        "Config", (), {"layer_types": layer_types, "_attn_implementation": "sdpa"}
    )()
    model.model = type("Base", (), {"layers": [_Layer(kind) for kind in layer_types]})()
    counters = AuditCounters()
    install_policy(model, stock_policy(), build_registry(), audit_counters=counters)

    hidden, initial_conv, weight = _conv_inputs(channels=8)
    q, k, v, g, beta, initial_recurrent = _delta_inputs()
    for layer, kind in zip(model.model.layers, layer_types, strict=True):
        if kind != "linear_attention":
            continue
        conv_state = initial_conv.clone()
        output = layer.linear_attn.causal_conv1d_update(
            hidden, conv_state, weight, None, "silu"
        )
        assert output.shape == hidden.shape
        output, final_state = layer.linear_attn.recurrent_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_recurrent,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert output.shape == q.shape
        assert final_state.shape == initial_recurrent.shape

    assert counters.calls == {"decode_convolution": 24, "decode_delta_rule": 24}
