"""ROCm contract tests for the Qwen3.5 backend adapter shims.

FLA/trkernels convolution adapters use (B, L, D); Dao uses (B, D, L).
Convolution oracles use channel-first Torch ops, then return sequence-first
outputs for comparison. Decode tests check in-place (B, D, W) cache updates.
Delta-rule tests use contiguous inputs to isolate numerical parity; they do
not validate the model's split-view handoff to trkernels decode.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from trkernels.bench.qwen35.adapters import (
    external_decode_convolution,
    external_prefill_convolution,
    fla_decode_convolution,
    fla_decode_delta_rule,
    fla_prefill_convolution,
    trkernels_decode_convolution,
    trkernels_decode_delta_rule,
    trkernels_prefill_convolution,
    trkernels_prefill_delta_rule,
)
from trkernels.bench.qwen35.modeling_qwen3_5 import (
    l2norm,
    torch_causal_conv1d_update,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from trkernels.bench.qwen35.runner import BF16_REL_TOL, FP32_STATE_REL_TOL


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No ROCm/cuda device detected"
)

requires_causal_conv1d = pytest.mark.skipif(
    importlib.util.find_spec("causal_conv1d") is None,
    reason="optional causal_conv1d package is absent",
)


def _relative_error(actual, expected):
    return float(
        torch.linalg.vector_norm((actual - expected).float())
        / torch.linalg.vector_norm(expected.float())
    )


def _conv_inputs(dtype=torch.bfloat16, channels=64, batch=1):
    torch.manual_seed(4)
    hidden = torch.randn(batch, 1, channels, device="cuda", dtype=dtype)
    state = torch.randn(batch, channels, 4, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    return hidden, state, weight


@requires_gpu
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_decode_convolution, id="fla"),
        pytest.param(external_decode_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_decode_convolution, id="trkernels"),
    ],
)
def test_decode_convolution_contract_and_cache_parity(adapter, batch):
    hidden, initial_state, weight = _conv_inputs(batch=batch)
    reference_state = initial_state.clone()
    candidate_state = initial_state.clone()
    candidate_pointer = candidate_state.data_ptr()

    reference = torch_causal_conv1d_update(
        hidden.transpose(1, 2), reference_state, weight, None, "silu"
    ).transpose(1, 2)
    adapter_input = hidden.transpose(1, 2) if adapter is external_decode_convolution else hidden
    output = adapter(adapter_input, candidate_state, weight, None, "silu")
    torch.cuda.synchronize()

    assert output.shape == adapter_input.shape
    if adapter is external_decode_convolution:
        output = output.transpose(1, 2)
    assert output.dtype == hidden.dtype
    assert candidate_state.data_ptr() == candidate_pointer
    assert torch.equal(candidate_state, reference_state)
    assert _relative_error(output, reference) < BF16_REL_TOL


def _prefill_conv_inputs(dtype=torch.bfloat16, channels=64, seq_len=16, batch=1):
    torch.manual_seed(5)
    hidden = torch.randn(batch, seq_len, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    return hidden, weight


def _torch_prefill_reference(hidden, weight, bias=None, activation="silu"):
    """Independent depthwise-convolution oracle with (B, L, D) input/output."""
    kernel_size = weight.shape[-1]
    padded = F.pad(hidden.transpose(1, 2), (kernel_size - 1, 0))
    out = F.conv1d(padded, weight.unsqueeze(1), bias, groups=hidden.shape[-1])
    if activation is not None:
        out = F.silu(out)
    return out.transpose(1, 2)


@requires_gpu
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq_len", [1, 3, 16, 65])
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_prefill_convolution, id="fla"),
        pytest.param(external_prefill_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_prefill_convolution, id="trkernels"),
    ],
)
def test_prefill_convolution_matches_torch_reference(adapter, batch, seq_len):
    hidden, weight = _prefill_conv_inputs(batch=batch, seq_len=seq_len)
    reference = _torch_prefill_reference(hidden, weight)
    adapter_input = hidden.transpose(1, 2) if adapter is external_prefill_convolution else hidden
    output = adapter(adapter_input, weight, None, "silu")
    torch.cuda.synchronize()

    assert output.shape == adapter_input.shape
    if adapter is external_prefill_convolution:
        output = output.transpose(1, 2)
    assert output.dtype == hidden.dtype
    assert _relative_error(output, reference) < BF16_REL_TOL


@requires_gpu
@pytest.mark.parametrize("seq_len", [1, 3, 16, 65])
@pytest.mark.parametrize("activation", [None, "silu", "swish"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fla_prefill_convolution_parity(seq_len, activation, with_bias):
    torch.manual_seed(5)
    # FLA now receives the sequence-first projection directly.
    hidden = torch.randn(2, seq_len, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 4, device="cuda", dtype=hidden.dtype)
    bias = torch.randn(64, device="cuda", dtype=hidden.dtype) if with_bias else None
    reference = _torch_prefill_reference(hidden, weight, bias, activation)

    output = fla_prefill_convolution(hidden, weight, bias, activation)
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert _relative_error(output, reference) < BF16_REL_TOL


@requires_gpu
@pytest.mark.parametrize("prefix_len", [1, 16])
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_prefill_convolution, id="fla"),
        pytest.param(external_prefill_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_prefill_convolution, id="trkernels"),
    ],
)
def test_prefill_convolution_cached_continuation(adapter, prefix_len):
    """Prepending channel-first cache context must reproduce a full prefill."""
    hidden, weight = _prefill_conv_inputs(seq_len=prefix_len + 3, batch=2)
    reference = _torch_prefill_reference(hidden, weight)
    state = F.pad(hidden[:, :prefix_len, :].transpose(1, 2), (4 - prefix_len, 0)).contiguous()
    continuation = torch.cat([state.transpose(1, 2), hidden[:, prefix_len:, :]], dim=1)
    adapter_input = continuation.transpose(1, 2) if adapter is external_prefill_convolution else continuation
    output = adapter(adapter_input, weight, activation="silu")
    if adapter is external_prefill_convolution:
        output = output.transpose(1, 2)
    output = output[:, -3:, :]
    assert output.shape == hidden[:, prefix_len:, :].shape
    assert _relative_error(output, reference[:, prefix_len:, :]) < BF16_REL_TOL


@requires_gpu
@pytest.mark.parametrize("prefix_len", [1, 16])
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_decode_convolution, id="fla"),
        pytest.param(external_decode_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_decode_convolution, id="trkernels"),
    ],
)
def test_decode_convolution_from_prefill_cache(adapter, prefix_len):
    """Two decode steps from a Qwen-style prefill cache match full convolution."""
    hidden, weight = _prefill_conv_inputs(seq_len=prefix_len + 2, batch=2)
    reference = _torch_prefill_reference(hidden, weight)
    state = F.pad(hidden[:, :prefix_len, :].transpose(1, 2), (4 - prefix_len, 0)).contiguous()
    state_pointer = state.data_ptr()
    for index in range(prefix_len, prefix_len + 2):
        # A fresh one-token projection is contiguous across the batch.
        token = hidden[:, index:index + 1, :].contiguous()
        adapter_input = token.transpose(1, 2) if adapter is external_decode_convolution else token
        output = adapter(adapter_input, state, weight, activation="silu")
        if adapter is external_decode_convolution:
            output = output.transpose(1, 2)
        expected_state = F.pad(hidden[:, :index + 1, :].transpose(1, 2), (4 - (index + 1), 0))
        assert state.data_ptr() == state_pointer
        assert torch.equal(state, expected_state)
        assert output.shape == token.shape
        assert _relative_error(output, reference[:, index:index + 1, :]) < BF16_REL_TOL


def test_fla_prefill_convolution_rejects_seq_idx():
    with pytest.raises(NotImplementedError, match="seq_idx"):
        fla_prefill_convolution(None, None, seq_idx=object())


def _delta_inputs(dtype=torch.bfloat16, seq_len=1):
    torch.manual_seed(9)
    q = torch.randn(1, seq_len, 2, 64, device="cuda", dtype=dtype)
    k = torch.randn(1, seq_len, 2, 64, device="cuda", dtype=dtype)
    v = torch.randn(1, seq_len, 2, 64, device="cuda", dtype=dtype)
    g = F.logsigmoid(torch.randn(1, seq_len, 2, device="cuda", dtype=torch.float32))
    beta = torch.randn(1, seq_len, 2, device="cuda", dtype=torch.float32).sigmoid()
    state = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float32)
    return q, k, v, g, beta, state


@requires_gpu
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_decode_delta_rule, id="fla"),
        pytest.param(trkernels_decode_delta_rule, id="trkernels"),
    ],
)
def test_decode_recurrence_parity_with_common_external_normalization(adapter):
    """A common Q/K materialization isolates the recurrent implementations."""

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
    torch_output, torch_state = torch_recurrent_gated_delta_rule(q, k, v, **kwargs)
    output, final_state = adapter(q, k, v, **kwargs)
    torch.cuda.synchronize()

    assert output.shape == q.shape
    assert output.dtype == q.dtype
    assert final_state.shape == state.shape
    assert final_state.dtype == torch.float32
    assert _relative_error(output, torch_output) < BF16_REL_TOL
    assert _relative_error(final_state, torch_state) < FP32_STATE_REL_TOL


@requires_gpu
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_decode_delta_rule, id="fla"),
        pytest.param(trkernels_decode_delta_rule, id="trkernels"),
    ],
)
def test_decode_recurrence_native_normalization_is_bf16_compatible(adapter):
    """Native normalization locations need BF16 compatibility, not fp32 identity."""

    q, k, v, g, beta, state = _delta_inputs()
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    torch_output, torch_state = torch_recurrent_gated_delta_rule(q, k, v, **kwargs)
    output, final_state = adapter(q, k, v, **kwargs)
    torch.cuda.synchronize()

    assert output.shape == q.shape
    assert output.dtype == q.dtype
    assert final_state.shape == state.shape
    assert final_state.dtype == torch.float32
    assert torch.isfinite(torch_state).all()
    assert torch.isfinite(final_state).all()
    assert _relative_error(output, torch_output) < BF16_REL_TOL
    assert _relative_error(final_state, torch_state) < BF16_REL_TOL


@requires_gpu
def test_prefill_recurrence_parity_with_common_external_normalization():
    """The trkernels recurrent kernel must match the chunked torch fallback over a sequence."""

    q, k, v, g, beta, state = _delta_inputs(seq_len=32)
    q = l2norm(q, dim=-1, eps=1e-6).contiguous()
    k = l2norm(k, dim=-1, eps=1e-6).contiguous()
    kwargs = {
        "g": g,
        "beta": beta,
        "initial_state": state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": False,
    }
    torch_output, torch_state = torch_chunk_gated_delta_rule(q, k, v, **kwargs)
    output, final_state = trkernels_prefill_delta_rule(q, k, v, **kwargs)
    torch.cuda.synchronize()

    assert output.shape == q.shape
    assert output.dtype == q.dtype
    assert final_state.shape == state.shape
    assert final_state.dtype == torch.float32
    assert _relative_error(output, torch_output) < BF16_REL_TOL
    assert _relative_error(final_state, torch_state) < FP32_STATE_REL_TOL


@requires_gpu
def test_trkernels_prefill_delta_rejects_packed_sequences():
    q, k, v, g, beta, state = _delta_inputs(seq_len=4)
    with pytest.raises(NotImplementedError, match="cu_seqlens"):
        trkernels_prefill_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 4], device="cuda", dtype=torch.int32),
        )
