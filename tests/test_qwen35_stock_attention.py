"""Ensure the attention experiment cannot bypass unrelated reference checks."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture
def experiment(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("stock_attention", scripts / "compare_qwen35_stock_attention.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_experimental_flag_may_change(experiment):
    reference = {"versions": {"torch": "pinned"}, "environment": {
        experiment.FLAG: None, "HIP_VISIBLE_DEVICES": "0"}}
    current = deepcopy(reference)
    current["environment"][experiment.FLAG] = "1"
    assert experiment.check_environment(current, reference) == {
        experiment.FLAG: {"reference": None, "candidate": "1"}}
    assert reference["environment"][experiment.FLAG] is None
    assert current["environment"][experiment.FLAG] == "1"
    current["environment"]["HIP_VISIBLE_DEVICES"] = "1"
    with pytest.raises(ValueError, match="environment"):
        experiment.check_environment(current, reference)


def test_version_mismatch_still_rejected(experiment):
    reference = {"versions": {"torch": "pinned"}, "environment": {experiment.FLAG: None}}
    current = deepcopy(reference)
    current["environment"][experiment.FLAG] = "1"
    current["versions"]["torch"] = "changed"
    with pytest.raises(ValueError, match="versions"):
        experiment.check_environment(current, reference)
