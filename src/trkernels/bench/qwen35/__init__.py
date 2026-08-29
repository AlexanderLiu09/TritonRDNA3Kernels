"""Qwen3.5 vendored-model backend selection, parity, and benchmark harness."""

from .adapters import (
    ALLOWED_BACKENDS,
    DEFAULT_BACKENDS,
    SEAMS,
    get_backends,
    resolve_backends,
    set_backends,
)
from .runner import (
    BF16_REL_TOL,
    FP32_STATE_REL_TOL,
    HarnessError,
    VENDORED_TRANSFORMERS,
    resolve_model_path,
    run_benchmark,
    run_parity,
    run_smoke,
    write_result,
)

__all__ = [
    "ALLOWED_BACKENDS",
    "BF16_REL_TOL",
    "DEFAULT_BACKENDS",
    "FP32_STATE_REL_TOL",
    "HarnessError",
    "SEAMS",
    "VENDORED_TRANSFORMERS",
    "get_backends",
    "resolve_backends",
    "resolve_model_path",
    "run_benchmark",
    "run_parity",
    "run_smoke",
    "set_backends",
    "write_result",
]
