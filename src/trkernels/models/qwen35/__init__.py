"""Backend selection for the vendored Qwen3.5 model."""

from .adapters import (
    ALLOWED_BACKENDS,
    DEFAULT_BACKENDS,
    SEAMS,
    get_backends,
    resolve_backends,
    set_backends,
)

__all__ = [
    "ALLOWED_BACKENDS",
    "DEFAULT_BACKENDS",
    "SEAMS",
    "get_backends",
    "resolve_backends",
    "set_backends",
]
