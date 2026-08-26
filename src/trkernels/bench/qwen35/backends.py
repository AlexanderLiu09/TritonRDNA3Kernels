"""Typed backend registry and extension hooks for Qwen3.5 decode."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from . import adapters


Operation = Literal["decode_convolution", "decode_delta_rule"]


@runtime_checkable
class DecodeConvolution(Protocol):
    def __call__(
        self,
        hidden_states: Any,
        conv_state: Any,
        weight: Any,
        bias: Any = None,
        activation: str | None = None,
    ) -> Any: ...


@runtime_checkable
class DecodeDeltaRule(Protocol):
    def __call__(
        self,
        query: Any,
        key: Any,
        value: Any,
        g: Any,
        beta: Any,
        initial_state: Any,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
    ) -> tuple[Any, Any]: ...


@dataclass(frozen=True)
class DecodeExtensionHooks:
    """Optional adapters supplied by an external trkernels extension."""

    convolution: DecodeConvolution | None = None
    delta_rule: DecodeDeltaRule | None = None


@dataclass(frozen=True)
class BackendSpec:
    operation: Operation
    provider: str
    callable: Callable[..., Any] | None
    available: bool
    source: str
    evidence: str

    def manifest(self) -> dict[str, Any]:
        function = self.callable
        return {
            "operation": self.operation,
            "provider": self.provider,
            "available": self.available,
            "source": self.source,
            "availability_evidence": self.evidence,
            "callable_module": getattr(function, "__module__", None),
            "callable_qualname": getattr(function, "__qualname__", None),
        }


class BackendError(RuntimeError):
    pass


class UnknownBackendError(BackendError):
    pass


class UnavailableBackendError(BackendError):
    pass


class BackendRegistry:
    def __init__(self) -> None:
        self._specs: dict[tuple[Operation, str], BackendSpec] = {}

    def register(self, spec: BackendSpec) -> None:
        key = (spec.operation, spec.provider)
        if key in self._specs:
            raise BackendError(f"backend already registered: {spec.operation}/{spec.provider}")
        self._specs[key] = spec

    def list(self, operation: Operation | None = None) -> tuple[BackendSpec, ...]:
        specs = (s for s in self._specs.values() if operation is None or s.operation == operation)
        return tuple(sorted(specs, key=lambda s: (s.operation, s.provider)))

    def resolve(self, operation: Operation, provider: str) -> BackendSpec:
        try:
            spec = self._specs[(operation, provider)]
        except KeyError as exc:
            known = [s.provider for s in self.list(operation)]
            raise UnknownBackendError(
                f"unknown {operation} backend {provider!r}; registered backends: {known}"
            ) from exc
        if not spec.available or spec.callable is None:
            raise UnavailableBackendError(
                f"{operation} backend {provider!r} is unavailable: {spec.evidence}"
            )
        return spec

    def validate_policy(self, policy: Any) -> None:
        self.resolve("decode_convolution", policy.decode.convolution)
        self.resolve("decode_delta_rule", policy.decode.delta_rule)
        fla = _module_available("fla")
        if not fla[0]:
            raise UnavailableBackendError(
                "fixed prefill delta-rule backend 'fla' is unavailable: " + fla[1]
            )


def _module_available(module: str) -> tuple[bool, str]:
    try:
        found = importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError) as exc:
        return False, f"importlib could not inspect {module!r}: {exc}"
    if found:
        return True, f"importlib.util.find_spec({module!r}) found an installed module"
    return False, f"importlib.util.find_spec({module!r}) returned None"


def _spec(
    operation: Operation,
    provider: str,
    function: Callable[..., Any],
    module: str,
    source: str,
) -> BackendSpec:
    available, evidence = _module_available(module)
    return BackendSpec(operation, provider, function, available, source, evidence)


def build_registry(hooks: DecodeExtensionHooks | None = None) -> BackendRegistry:
    registry = BackendRegistry()
    registry.register(
        _spec(
            "decode_convolution",
            "torch",
            adapters.torch_decode_convolution,
            "transformers",
            "transformers Qwen3.5 torch_causal_conv1d_update",
        )
    )
    registry.register(
        _spec(
            "decode_convolution",
            "fla",
            adapters.fla_decode_convolution,
            "fla",
            "fla.modules.convolution.causal_conv1d_update",
        )
    )
    registry.register(
        _spec(
            "decode_convolution",
            "causal_conv1d",
            adapters.external_decode_convolution,
            "causal_conv1d",
            "causal_conv1d.causal_conv1d_update",
        )
    )
    registry.register(
        _spec(
            "decode_delta_rule",
            "torch",
            adapters.torch_decode_delta_rule,
            "transformers",
            "transformers Qwen3.5 torch_recurrent_gated_delta_rule",
        )
    )
    registry.register(
        _spec(
            "decode_delta_rule",
            "fla",
            adapters.fla_decode_delta_rule,
            "fla",
            "fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule",
        )
    )

    hooks = hooks or DecodeExtensionHooks()
    for operation, function in (
        ("decode_convolution", hooks.convolution),
        ("decode_delta_rule", hooks.delta_rule),
    ):
        available = function is not None
        registry.register(
            BackendSpec(
                operation=operation,
                provider="trkernels",
                callable=function,
                available=available,
                source=(
                    f"{function.__module__}.{getattr(function, '__qualname__', function.__class__.__name__)}"
                    if function is not None
                    else "extension hook"
                ),
                evidence=(
                    "callable supplied by DecodeExtensionHooks"
                    if available
                    else "no callable was supplied by DecodeExtensionHooks"
                ),
            )
        )
    return registry


def load_extension_factory(path: str) -> DecodeExtensionHooks:
    """Load and invoke a no-argument ``module:function`` hook factory."""

    module_name, separator, function_name = path.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("extension factory must have the form 'module:function'")
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    hooks = factory()
    if not isinstance(hooks, DecodeExtensionHooks):
        raise TypeError(
            f"extension factory {path!r} returned {type(hooks).__name__}, "
            "expected DecodeExtensionHooks"
        )
    return hooks


__all__ = [
    "BackendError",
    "BackendRegistry",
    "BackendSpec",
    "DecodeConvolution",
    "DecodeDeltaRule",
    "DecodeExtensionHooks",
    "UnavailableBackendError",
    "UnknownBackendError",
    "build_registry",
    "load_extension_factory",
]
