"""ROCm contract tests for the Qwen3.5 backend adapter shims.

Ported from the pre-vendoring harness tests: the torch reference callables now
come from the vendored modeling file, and the trkernels adapters are covered
first-class instead of through extension hooks.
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


def _conv_inputs(dtype=torch.bfloat16, channels=64):
    torch.manual_seed(4)
    hidden = torch.randn(1, channels, 1, device="cuda", dtype=dtype)
    state = torch.randn(1, channels, 4, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    return hidden, state, weight


@requires_gpu
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(fla_decode_convolution, id="fla"),
        pytest.param(external_decode_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_decode_convolution, id="trkernels"),
    ],
)
def test_decode_convolution_contract_and_cache_parity(adapter):
    hidden, initial_state, weight = _conv_inputs()
    reference_state = initial_state.clone()
    candidate_state = initial_state.clone()
    candidate_pointer = candidate_state.data_ptr()

    reference = torch_causal_conv1d_update(hidden, reference_state, weight, None, "silu")
    output = adapter(hidden, candidate_state, weight, None, "silu")
    torch.cuda.synchronize()

    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert candidate_state.data_ptr() == candidate_pointer
    assert torch.equal(candidate_state, reference_state)
    assert _relative_error(output, reference) < BF16_REL_TOL


def _prefill_conv_inputs(dtype=torch.bfloat16, channels=64, seq_len=16):
    torch.manual_seed(5)
    hidden = torch.randn(1, channels, seq_len, device="cuda", dtype=dtype)
    weight = torch.randn(channels, 4, device="cuda", dtype=dtype)
    return hidden, weight


def _torch_prefill_reference(hidden, weight):
    kernel_size = weight.shape[-1]
    padded = F.pad(hidden, (kernel_size - 1, 0))
    out = F.conv1d(padded, weight.unsqueeze(1), None, groups=hidden.shape[1])
    return F.silu(out)


@requires_gpu
@pytest.mark.parametrize(
    "adapter",
    [
        pytest.param(external_prefill_convolution, id="causal_conv1d", marks=requires_causal_conv1d),
        pytest.param(trkernels_prefill_convolution, id="trkernels"),
    ],
)
def test_prefill_convolution_matches_torch_reference(adapter):
    hidden, weight = _prefill_conv_inputs()
    reference = _torch_prefill_reference(hidden, weight)
    output = adapter(hidden, weight, None, "silu")
    torch.cuda.synchronize()

    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert _relative_error(output, reference) < BF16_REL_TOL


@requires_gpu
@pytest.mark.parametrize("seq_len", [1, 3, 16, 65])
@pytest.mark.parametrize("activation", [None, "silu", "swish"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fla_prefill_convolution_parity(seq_len, activation, with_bias):
    torch.manual_seed(5)
    # Qwen's projection followed by transpose produces this strided layout.
    hidden = torch.randn(2, seq_len, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn(64, 4, device="cuda", dtype=hidden.dtype)
    bias = torch.randn(64, device="cuda", dtype=hidden.dtype) if with_bias else None
    reference = F.conv1d(F.pad(hidden, (3, 0)), weight.unsqueeze(1), bias, groups=64)
    if activation is not None:
        reference = F.silu(reference)

    output = fla_prefill_convolution(hidden, weight, bias, activation)
    assert output.shape == hidden.shape
    assert output.dtype == hidden.dtype
    assert _relative_error(output, reference) < BF16_REL_TOL


@requires_gpu
def test_fla_prefill_convolution_cached_continuation():
    hidden, weight = _prefill_conv_inputs(seq_len=19)
    reference = _torch_prefill_reference(hidden, weight)
    prefix = hidden[:, :, :16]
    state = F.pad(prefix, (4 - prefix.shape[-1], 0))
    continuation = torch.cat([state, hidden[:, :, 16:]], dim=-1)
    output = fla_prefill_convolution(continuation, weight, activation="silu")[:, :, -3:]
    assert _relative_error(output, reference[:, :, -3:]) < BF16_REL_TOL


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
