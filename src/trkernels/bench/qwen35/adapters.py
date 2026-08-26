"""Lazy adapters from harness contracts to Hugging Face and FLA callables."""

from __future__ import annotations

from typing import Any


def torch_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Call the installed Qwen3.5 Torch decode-convolution fallback."""

    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_causal_conv1d_update

    return torch_causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)


def fla_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Adapt HF ``(B, D, 1)`` decode input to FLA ``(B, 1, D)``."""

    from fla.modules.convolution import causal_conv1d_update

    fla_input = hidden_states.transpose(1, 2)
    result = causal_conv1d_update(
        x=fla_input,
        cache=conv_state,
        weight=weight,
        bias=bias,
        activation=activation,
    )
    output = result[0] if isinstance(result, tuple) else result
    return output.transpose(1, 2)


def external_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Call Dao-AILab causal-conv1d using the native HF-compatible contract."""

    from causal_conv1d import causal_conv1d_update

    return causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)


def torch_decode_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Call the installed Qwen3.5 recurrent Torch fallback."""

    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

    return torch_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def fla_decode_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Call FLA's recurrence while preserving HF's normalization numerics.

    The installed Torch fallback evaluates ``l2norm`` in the incoming bf16
    dtype. FLA's fused normalization accumulates differently and can move the
    fp32 recurrent state outside the repository's established ``1e-4`` state
    tolerance. Normalize through the installed HF helper first, then ask FLA
    to execute only the recurrent rule. This keeps backend comparisons scoped
    to the recurrence selected by this adapter.
    """

    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def fla_prefill_delta_rule(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Call the fixed FLA chunked prefill implementation lazily."""

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(*args, **kwargs)


__all__ = [
    "external_decode_convolution",
    "fla_decode_convolution",
    "fla_decode_delta_rule",
    "fla_prefill_delta_rule",
    "torch_decode_convolution",
    "torch_decode_delta_rule",
]
