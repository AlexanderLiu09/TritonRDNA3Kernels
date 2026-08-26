"""Install one validated decode policy on a loaded Qwen3.5 model."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable

from .adapters import fla_prefill_delta_rule
from .backends import BackendRegistry
from .policy import RunPolicy, validate_decode_mvp_policy


class ModelStructureError(RuntimeError):
    pass


@dataclass
class AuditCounters:
    calls: dict[str, int] = field(
        default_factory=lambda: {"decode_convolution": 0, "decode_delta_rule": 0}
    )

    def increment(self, operation: str) -> None:
        self.calls[operation] = self.calls.get(operation, 0) + 1


def _counted(function: Callable[..., Any], operation: str, counters: AuditCounters):
    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any):
        counters.increment(operation)
        return function(*args, **kwargs)

    return wrapper


def _model_layers(model: Any) -> tuple[Any, list[Any]]:
    candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ]
    for base in candidates:
        layers = getattr(base, "layers", None)
        if layers is not None:
            return base, list(layers)
    raise ModelStructureError("could not locate Qwen3.5 decoder layers on the loaded model")


def install_policy(
    model: Any,
    policy: RunPolicy,
    registry: BackendRegistry,
    *,
    audit_counters: AuditCounters | None = None,
) -> dict[str, Any]:
    """Bind fixed prefill and selected decode callables on all GDN layers."""

    validate_decode_mvp_policy(policy)
    registry.validate_policy(policy)
    conv_spec = registry.resolve("decode_convolution", policy.decode.convolution)
    delta_spec = registry.resolve("decode_delta_rule", policy.decode.delta_rule)

    _, layers = _model_layers(model)
    config = getattr(model, "config", None)
    layer_types = list(getattr(config, "layer_types", ()))
    if len(layer_types) != len(layers):
        raise ModelStructureError(
            f"config has {len(layer_types)} layer types but model has {len(layers)} decoder layers"
        )
    unknown_types = sorted(set(layer_types) - {"linear_attention", "full_attention"})
    if unknown_types:
        raise ModelStructureError(f"unexpected Qwen3.5 layer types: {unknown_types}")
    if not layer_types or "linear_attention" not in layer_types or "full_attention" not in layer_types:
        raise ModelStructureError("expected a hybrid model with linear_attention and full_attention layers")

    conv_callable = conv_spec.callable
    delta_callable = delta_spec.callable
    assert conv_callable is not None and delta_callable is not None
    if audit_counters is not None:
        conv_callable = _counted(conv_callable, "decode_convolution", audit_counters)
        delta_callable = _counted(delta_callable, "decode_delta_rule", audit_counters)

    attention_evidence: list[dict[str, Any]] = []
    linear_indices: list[int] = []
    for index, (layer, layer_type) in enumerate(zip(layers, layer_types, strict=True)):
        if layer_type == "linear_attention":
            linear = getattr(layer, "linear_attn", None)
            if linear is None:
                raise ModelStructureError(f"linear-attention layer {index} has no linear_attn module")
            for attribute in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "recurrent_gated_delta_rule",
            ):
                if not hasattr(linear, attribute):
                    raise ModelStructureError(f"linear-attention layer {index} lacks {attribute}")
            linear.causal_conv1d_fn = None
            linear.chunk_gated_delta_rule = fla_prefill_delta_rule
            linear.causal_conv1d_update = conv_callable
            linear.recurrent_gated_delta_rule = delta_callable
            linear_indices.append(index)
        else:
            attention = getattr(layer, "self_attn", None)
            if attention is None:
                raise ModelStructureError(f"full-attention layer {index} has no self_attn module")
            attention_evidence.append(
                {
                    "layer_index": index,
                    "module_class": f"{type(attention).__module__}.{type(attention).__name__}",
                    "object_id": id(attention),
                }
            )

    return {
        "requested_policy": policy.to_dict(),
        "resolved": {
            "prefill_convolution": {
                "provider": "torch",
                "callable": "torch.nn.Conv1d plus torch.nn.functional.silu",
                "binding": "causal_conv1d_fn=None",
                "available": True,
                "availability_evidence": "loaded Qwen3.5 module exposes its Conv1d prefill path",
            },
            "prefill_delta_rule": {
                "provider": "fla",
                "callable_module": fla_prefill_delta_rule.__module__,
                "callable_qualname": fla_prefill_delta_rule.__qualname__,
                "source": "fla.ops.gated_delta_rule.chunk_gated_delta_rule",
                "available": True,
                "availability_evidence": "BackendRegistry validated the fixed FLA prefill dependency",
            },
            "decode_convolution": conv_spec.manifest(),
            "decode_delta_rule": delta_spec.manifest(),
            "attention": {
                "provider": "sdpa_auto",
                "binding": "unchanged",
                "config_value": getattr(config, "_attn_implementation", None),
                "available": True,
                "availability_evidence": "loaded model retains its configured Torch SDPA implementation",
            },
        },
        "layers": {
            "total": len(layers),
            "linear_attention": len(linear_indices),
            "full_attention": len(attention_evidence),
            "linear_attention_indices": linear_indices,
            "full_attention_indices": [x["layer_index"] for x in attention_evidence],
        },
        "attention_modules_untouched": attention_evidence,
        "audit_enabled": audit_counters is not None,
    }


__all__ = ["AuditCounters", "ModelStructureError", "install_policy"]
