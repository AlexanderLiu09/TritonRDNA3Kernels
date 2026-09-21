"""CPU checks for Pacific timestamps and immutable benchmark input companions."""

from datetime import datetime
import hashlib
import json
import shutil

import pytest

from trkernels.utils import benchmark_reports as reports


@pytest.mark.parametrize("month,abbreviation,offset", [(1, "PST", "-08:00"), (9, "PDT", "-07:00")])
def test_pacific_timestamps(month, abbreviation, offset):
    now = datetime(2026, month, 21, 14, 30, 5, 123456, tzinfo=reports.PACIFIC)
    fields = reports.timestamp_fields(now)
    assert fields == {"created_at": f"2026-{month:02d}-21T14:30:05.123456{offset}",
                      "timezone": "America/Los_Angeles", "timezone_abbreviation": abbreviation}
    assert reports.experiment_name(now) == f"test_2026-{month:02d}-21_14-30-05.123456_{abbreviation}"


def test_fall_clock_repetition_has_distinct_directory_names():
    first = datetime(2026, 11, 1, 1, 30, tzinfo=reports.PACIFIC, fold=0)
    second = first.replace(fold=1)
    assert reports.experiment_name(first).endswith("PDT")
    assert reports.experiment_name(second).endswith("PST")


def test_exact_deterministic_inputs_and_movable_pair(tmp_path):
    cases = [{"name": "prompt_3", "prompt_ids": [10, 11, 12], "continuation_ids": [13, 14]}]
    first = reports.write_inputs(tmp_path / "first.json", cases)
    second = reports.write_inputs(tmp_path / "second.json", cases)
    assert first["sha256"] == second["sha256"]
    data = (tmp_path / first["path"]).read_bytes()
    assert first["sha256"] == hashlib.sha256(data).hexdigest()
    assert json.loads(data) == {"format_version": 1, "cases": cases}
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.move(tmp_path / first["path"], moved / first["path"])
    assert reports.read_inputs(moved / "first.json", first) == cases
    with pytest.raises(FileExistsError):
        reports.write_inputs(moved / "first.json", [])
    assert (moved / first["path"]).read_bytes() == data


@pytest.mark.parametrize("fault", ["missing", "changed", "path", "format"])
def test_invalid_companion_rejected(tmp_path, fault):
    output = tmp_path / "result.json"
    ref = reports.write_inputs(output, [])
    companion = reports.inputs_path(output)
    if fault == "missing":
        companion.unlink()
    elif fault == "changed":
        companion.write_text("changed")
    elif fault == "path":
        ref["path"] = "../result.inputs.json"
    else:
        companion.write_text('{"format_version": 99, "cases": []}')
        ref["sha256"] = hashlib.sha256(companion.read_bytes()).hexdigest()
    with pytest.raises((ValueError, FileNotFoundError)):
        reports.read_inputs(output, ref)
