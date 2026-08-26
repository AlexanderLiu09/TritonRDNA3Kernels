"""Experiment policies for the Qwen3.5 decode backend harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Mapping


PREFILL_CONV = "torch"
PREFILL_DELTA = "fla"
ATTENTION = "sdpa_auto"

_CONV_NAMES = frozenset({"torch", "fla", "causal_conv1d", "trkernels"})
_DELTA_NAMES = frozenset({"torch", "fla", "trkernels"})
_ATTENTION_NAMES = frozenset({ATTENTION})


class PolicyError(ValueError):
    """Raised when a requested experiment policy is outside the MVP."""


@dataclass(frozen=True)
class PhasePolicy:
    """Backend names for one model phase."""

    convolution: str
    delta_rule: str
    attention: str = ATTENTION

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PhasePolicy":
        return cls(
            convolution=str(value["convolution"]),
            delta_rule=str(value["delta_rule"]),
            attention=str(value.get("attention", ATTENTION)),
        )


@dataclass(frozen=True)
class RunPolicy:
    """Complete prefill and decode policy for one process invocation."""

    prefill: PhasePolicy
    decode: PhasePolicy

    def to_dict(self) -> dict[str, dict[str, str]]:
        return asdict(self)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RunPolicy":
        return cls(
            prefill=PhasePolicy.from_dict(value["prefill"]),
            decode=PhasePolicy.from_dict(value["decode"]),
        )

    @classmethod
    def from_json(cls, value: str) -> "RunPolicy":
        return cls.from_dict(json.loads(value))


def stock_policy() -> RunPolicy:
    """Return the fixed prefill baseline and audited stock decode backends."""

    return RunPolicy(
        prefill=PhasePolicy(PREFILL_CONV, PREFILL_DELTA, ATTENTION),
        decode=PhasePolicy("torch", "fla", ATTENTION),
    )


def decode_policy(convolution: str, delta_rule: str) -> RunPolicy:
    """Build an MVP policy with the mandatory fixed prefill and attention."""

    policy = RunPolicy(
        prefill=PhasePolicy(PREFILL_CONV, PREFILL_DELTA, ATTENTION),
        decode=PhasePolicy(convolution, delta_rule, ATTENTION),
    )
    validate_decode_mvp_policy(policy)
    return policy


def validate_decode_mvp_policy(policy: RunPolicy) -> None:
    """Reject unknown names and every combination outside the decode MVP."""

    for phase_name, phase in (("prefill", policy.prefill), ("decode", policy.decode)):
        if phase.convolution not in _CONV_NAMES:
            raise PolicyError(
                f"unknown {phase_name} convolution backend {phase.convolution!r}; "
                f"expected one of {sorted(_CONV_NAMES)}"
            )
        if phase.delta_rule not in _DELTA_NAMES:
            raise PolicyError(
                f"unknown {phase_name} delta-rule backend {phase.delta_rule!r}; "
                f"expected one of {sorted(_DELTA_NAMES)}"
            )
        if phase.attention not in _ATTENTION_NAMES:
            raise PolicyError(
                f"unsupported {phase_name} attention backend {phase.attention!r}; "
                f"the MVP requires {ATTENTION!r}"
            )

    expected_prefill = PhasePolicy(PREFILL_CONV, PREFILL_DELTA, ATTENTION)
    if policy.prefill != expected_prefill:
        raise PolicyError(
            "the decode MVP fixes prefill to torch convolution, FLA chunked "
            "delta rule, and sdpa_auto attention"
        )


__all__ = [
    "ATTENTION",
    "PhasePolicy",
    "PolicyError",
    "RunPolicy",
    "decode_policy",
    "stock_policy",
    "validate_decode_mvp_policy",
]
