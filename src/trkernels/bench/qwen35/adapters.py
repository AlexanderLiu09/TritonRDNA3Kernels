"""Backend shims and runtime backend selection for the vendored Qwen3.5 model.

The vendored modeling file dispatches each of the four kernel seams
(prefill_conv, prefill_delta, decode_conv, decode_delta) on a string attribute
of every Qwen3_5GatedDeltaNet module. This module holds:

1. Adapter shims translating the HF call contracts to FLA, Dao-AILab
   causal-conv1d, and trkernels callables. All library imports are lazy, so an
   unavailable backend surfaces as an ImportError at call time.
2. The seam tables plus resolve_backends/set_backends/get_backends helpers
   used by the runner and CLI.
"""

from __future__ import annotations

from typing import Any


SEAMS = ("prefill_conv", "prefill_delta", "decode_conv", "decode_delta")

ALLOWED_BACKENDS = {
    "prefill_conv": ("torch", "causal_conv1d", "trkernels"),
    "prefill_delta": ("fla", "torch", "trkernels"),
    "decode_conv": ("torch", "fla", "causal_conv1d", "trkernels"),
    "decode_delta": ("fla", "torch", "trkernels"),
}

# The audited stock policy every committed baseline was measured against
# (results/qwen35_decode_*.json): torch convolution, FLA delta rule. Note that
# stock upstream HF would now resolve causal_conv1d for both conv seams since
# the library is installed; the parity reference stays pinned to the audited
# policy instead.
DEFAULT_BACKENDS = {
    "prefill_conv": "torch",
    "prefill_delta": "fla",
    "decode_conv": "torch",
    "decode_delta": "fla",
}


def resolve_backends(**seams: str) -> dict[str, str]:
    """Merge the requested seams over DEFAULT_BACKENDS and validate every name."""

    unknown = set(seams) - set(SEAMS)
    if unknown:
        raise ValueError(f"unknown seams {sorted(unknown)}; expected a subset of {list(SEAMS)}")
    resolved = {**DEFAULT_BACKENDS, **seams}
    for seam, name in resolved.items():
        if name not in ALLOWED_BACKENDS[seam]:
            raise ValueError(
                f"unknown {seam} backend {name!r}; expected one of {list(ALLOWED_BACKENDS[seam])}"
            )
    return resolved


def set_backends(model: Any, **seams: str) -> dict[str, str]:
    """Set the full backend policy on every linear-attention layer of the model.

    Unspecified seams reset to DEFAULT_BACKENDS, so each call installs a complete,
    deterministic policy (the parity runner relies on this when it flips between
    reference and candidate on one loaded model). Returns the applied mapping.
    """

    applied = resolve_backends(**seams)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError("model has no model.layers; expected the vendored Qwen3_5ForCausalLM")
    touched = 0
    for layer in layers:
        linear = getattr(layer, "linear_attn", None)
        if linear is None:
            continue
        linear.prefill_conv_backend = applied["prefill_conv"]
        linear.prefill_delta_backend = applied["prefill_delta"]
        linear.decode_conv_backend = applied["decode_conv"]
        linear.decode_delta_backend = applied["decode_delta"]
        touched += 1
    if touched == 0:
        raise RuntimeError("model has no linear-attention layers; nothing to configure")
    return applied


def get_backends(model: Any) -> dict[str, str]:
    """Read the four backend names from the first linear-attention layer."""

    for layer in getattr(getattr(model, "model", None), "layers", ()):
        linear = getattr(layer, "linear_attn", None)
        if linear is not None:
            return {
                "prefill_conv": linear.prefill_conv_backend,
                "prefill_delta": linear.prefill_delta_backend,
                "decode_conv": linear.decode_conv_backend,
                "decode_delta": linear.decode_delta_backend,
            }
    raise RuntimeError("model has no linear-attention layers")


def _use_silu(activation: str | None) -> bool:
    if activation is None:
        return False
    if activation.lower() in ("silu", "swish"):
        return True
    raise NotImplementedError(f"activation {activation!r} is not supported by trkernels kernels")


#NOTE updated 
def fla_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Adapt HF ``(B, D, 1)`` decode input to FLA ``(B, 1, D)``."""

    from fla.modules.convolution import causal_conv1d_update

    fla_input = hidden_states
    result = causal_conv1d_update(
        x=fla_input,
        cache=conv_state,
        weight=weight,
        bias=bias,
        activation=activation,
    )
    output = result[0] if isinstance(result, tuple) else result
    return output


def external_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Call Dao-AILab causal-conv1d decode using the native HF-compatible contract."""

    from causal_conv1d import causal_conv1d_update

    return causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)


#NOTE:updated
def trkernels_decode_convolution(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Adapt HF ``(B, D, 1)`` decode input to the trkernels ``(B, D)`` fused conv."""

    if bias is not None:
        raise NotImplementedError("Current trkernels convolution kernel does not support bias")

    from trkernels.kernels.deltanet.delta_net_fused_conv import causal_conv_decode

    return causal_conv_decode(
        qkv_in=hidden_states.squeeze(1),
        weight=weight,
        cache_in=conv_state,
        cache_out=conv_state,
        USE_SILU=_use_silu(activation),
        return_cache=False,
    ).unsqueeze(1)


#NOTE: updated
def fla_prefill_convolution(
    hidden_states: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
    seq_idx: Any = None,
) -> Any:
    """Adapt HF ``(B, D, L)`` prefill input to FLA ``(B, L, D)``.

    Select FLA's Triton implementation explicitly. The Qwen caller owns cache
    seeding, prepends cached context for multi-token continuation, and trims
    those context outputs afterward, so no FLA state is needed here.

    Packed sequences expressed as HF ``seq_idx`` are unsupported: FLA's
    Triton path needs ``cu_seqlens`` instead and would silently ignore seq_idx.
    """

    if seq_idx is not None:
        raise NotImplementedError("FLA prefill convolution adapter does not support seq_idx")

    from fla.modules.convolution import causal_conv1d

    output, _ = causal_conv1d(
        x=hidden_states,
        weight=weight,
        bias=bias,
        activation=activation,
        backend="triton",
        output_final_state=False,
    )
    return output


def external_prefill_convolution(
    hidden_states: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
    seq_idx: Any = None,
) -> Any:
    """Call Dao-AILab causal-conv1d prefill using the native HF-compatible contract."""

    from causal_conv1d import causal_conv1d_fn

    return causal_conv1d_fn(
        x=hidden_states,
        weight=weight,
        bias=bias,
        activation=activation,
        seq_idx=seq_idx,
    )


#NOTE: updated
def trkernels_prefill_convolution(
    hidden_states: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
) -> Any:
    """Adapt HF ``(B, D, L)`` prefill input to the trkernels ``(B, L, D)`` layout.

    The HF caller owns the conv cache (it writes the padded state before the conv
    runs), so the kernel's cache return stays disabled.
    """

    if bias is not None:
        raise NotImplementedError("Current trkernels convolution kernel does not support bias")

    from trkernels.kernels.deltanet.delta_net_fused_conv import causal_conv_prefill

    qkv_in = hidden_states
    output = causal_conv_prefill(
        qkv_in=qkv_in,
        weight=weight,
        USE_SILU=_use_silu(activation),
        return_cache=False,
    )
    return output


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


def trkernels_decode_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Any, Any]:
    """Call the trkernels recurrent delta-rule kernel for one decode step."""

    from trkernels.kernels.deltanet.delta_net_recurrent import delta_net_recurrent

    O, S = delta_net_recurrent(
        q=query,
        k=key,
        v=value,
        beta=beta,
        g=g,
        initial_state=initial_state,
        NORMALIZE_QK=use_qk_l2norm_in_kernel,
    )
    if not output_final_state:
        S = None
    return O, S


def fla_prefill_delta_rule(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Call the FLA chunked prefill implementation lazily."""

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(*args, **kwargs)


def trkernels_prefill_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Any = None,
) -> tuple[Any, Any]:
    """Run the trkernels recurrent kernel over a multi-token sequence.

    The recurrent kernel walks tokens serially, so any seq_len works; packed
    variable-length batches (cu_seqlens) are not supported.
    """

    if cu_seqlens is not None:
        raise NotImplementedError(
            "trkernels prefill delta rule does not support packed sequences (cu_seqlens)"
        )

    from trkernels.kernels.deltanet.delta_net_recurrent import delta_net_recurrent

    O, S = delta_net_recurrent(
        q=query.contiguous(),
        k=key.contiguous(),
        v=value.contiguous(),
        beta=beta.contiguous(),
        g=g.contiguous(),
        initial_state=initial_state,
        NORMALIZE_QK=use_qk_l2norm_in_kernel,
    )
    if not output_final_state:
        S = None
    return O, S


__all__ = [
    "ALLOWED_BACKENDS",
    "DEFAULT_BACKENDS",
    "SEAMS",
    "external_decode_convolution",
    "external_prefill_convolution",
    "fla_decode_convolution",
    "fla_decode_delta_rule",
    "fla_prefill_convolution",
    "fla_prefill_delta_rule",
    "get_backends",
    "resolve_backends",
    "set_backends",
    "trkernels_decode_convolution",
    "trkernels_decode_delta_rule",
    "trkernels_prefill_convolution",
    "trkernels_prefill_delta_rule",
]
