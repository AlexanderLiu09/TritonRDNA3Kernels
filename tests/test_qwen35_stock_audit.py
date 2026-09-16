"""CPU checks for audit inputs and preserving diagnostic evidence."""

import importlib.util
import json
from pathlib import Path
import warnings

import pytest


spec = importlib.util.spec_from_file_location(
    "stock_audit", Path(__file__).resolve().parents[1] / "scripts/audit_qwen35_stock_backends.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Tokenizer:
    def encode(self, text):
        return [ord(char) for char in text]


@pytest.mark.parametrize("length", [1, 128, 2048])
def test_exact_prompt_and_continuation(length):
    prompt, continuation = audit.make_token_ids(Tokenizer(), length)
    expected = (audit.PROMPT + " ") * (length // len(audit.PROMPT) + 2)
    assert prompt == [ord(char) for char in expected[:length]]
    assert continuation == [ord(char) for char in expected[length:length + 2]]


def test_default_preserves_original_prompt():
    prompt, continuation = audit.make_token_ids(Tokenizer())
    assert prompt == Tokenizer().encode(audit.PROMPT)
    assert len(continuation) == 2


def test_cli(tmp_path):
    args = audit.parse_args(["--prompt-length", "2048", "--output", str(tmp_path / "audit.json")])
    assert args.prompt_length == 2048
    assert args.output == tmp_path / "audit.json"
    assert audit.parse_args([]).output == audit.OUTPUT
    assert audit.parse_args([]).prompt_length is None
    with pytest.raises(SystemExit):
        audit.parse_args(["--prompt-length", "0"])


def test_initial_report_before_model_loading():
    report = audit.initial_report()
    assert report["dtype"] == "torch.bfloat16"
    assert report["weight_check_passed"] is False
    assert report["attention_override"] is None


def test_existing_report_is_not_overwritten(tmp_path, monkeypatch):
    output = tmp_path / "audit.json"
    output.write_text("original")
    monkeypatch.setattr(audit, "initial_report", lambda: pytest.fail("must refuse before initialization"))
    with pytest.raises(FileExistsError):
        audit.main(["--output", str(output)])
    assert output.read_text() == "original"


def test_failure_preserves_completed_phases_and_warnings(tmp_path, monkeypatch):
    output = tmp_path / "audit.json"
    monkeypatch.setattr(audit, "initial_report", lambda: {})

    def fail(args, report):
        report["phases"]["prefill"] = {"status": "completed", "logits_finite": True}
        report["active_phase"] = "decode_1"
        warnings.warn("diagnostic warning", UserWarning)
        raise RuntimeError("decode failed")

    monkeypatch.setattr(audit, "run_audit", fail)
    assert audit.main(["--output", str(output)]) == 1
    report = json.loads(output.read_text())
    assert report["status"] == "error"
    assert report["active_phase"] == "decode_1"
    assert report["phases"]["prefill"]["logits_finite"]
    assert report["error"] == "RuntimeError: decode failed"
    assert report["warnings"][0]["message"] == "diagnostic warning"
