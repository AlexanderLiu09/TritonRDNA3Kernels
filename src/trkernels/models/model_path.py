"""Resolve local model checkpoints without downloading or reading audit reports."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_model_path(
    model_path: str | os.PathLike[str] | None = None,
    *,
    env_var: str | None = None,
) -> Path:
    """Validate an explicit checkpoint path, falling back to env_var if provided."""
    if model_path is None and env_var is not None:
        model_path = os.environ.get(env_var)
    if model_path is None or not os.fspath(model_path).strip():
        hint = f" or set {env_var}" if env_var else ""
        raise ValueError(f"No model path configured; pass --model-path{hint}")
    resolved = Path(model_path).expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"Local model directory does not exist: {resolved}")
    if not (resolved / "config.json").is_file():
        raise ValueError(f"Local model directory has no config.json: {resolved}")
    return resolved
