"""Local checkpoint configuration without loading model weights."""

import os
from pathlib import Path

import pytest

from trkernels.models.model_path import resolve_model_path


ENV_VAR = "TRKERNELS_TEST_MODEL_PATH"


def make_checkpoint(path):
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


def test_explicit_path_overrides_environment(tmp_path, monkeypatch):
    checkpoint = make_checkpoint(tmp_path / "explicit")
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "missing"))
    assert resolve_model_path(checkpoint, env_var=ENV_VAR) == checkpoint


def test_environment_fallback_expands_home(tmp_path, monkeypatch):
    checkpoint = make_checkpoint(tmp_path / "checkpoint")
    monkeypatch.setenv(ENV_VAR, "~/" + os.path.relpath(checkpoint, Path.home()))
    assert resolve_model_path(env_var=ENV_VAR) == checkpoint


def test_explicit_relative_path_is_resolved(tmp_path, monkeypatch):
    checkpoint = make_checkpoint(tmp_path / "checkpoint")
    monkeypatch.chdir(tmp_path)
    assert resolve_model_path("checkpoint") == checkpoint


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_configuration(tmp_path, monkeypatch, value):
    # Even a config in the working directory must not turn an empty setting
    # into an implicit checkpoint selection.
    monkeypatch.chdir(make_checkpoint(tmp_path / "checkpoint"))
    monkeypatch.delenv(ENV_VAR, raising=False)
    if value is not None:
        monkeypatch.setenv(ENV_VAR, value)
    with pytest.raises(ValueError, match=f"pass --model-path or set {ENV_VAR}"):
        resolve_model_path(env_var=ENV_VAR)


def test_no_implicit_environment_fallback(tmp_path, monkeypatch):
    checkpoint = make_checkpoint(tmp_path / "checkpoint")
    monkeypatch.setenv("TRKERNELS_QWEN35_MODEL_PATH", str(checkpoint))
    with pytest.raises(ValueError, match="No model path configured"):
        resolve_model_path()


@pytest.mark.parametrize("kind", ["missing", "file", "directory_without_config"])
def test_invalid_checkpoint(tmp_path, kind):
    checkpoint = tmp_path / "checkpoint"
    if kind == "file":
        checkpoint.write_text("not a directory")
    elif kind == "directory_without_config":
        checkpoint.mkdir()
    with pytest.raises(ValueError, match="Local model directory"):
        resolve_model_path(checkpoint)
