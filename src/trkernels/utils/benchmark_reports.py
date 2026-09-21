"""Benchmark timestamps and companion input files, without GPU dependencies."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


PACIFIC = ZoneInfo("America/Los_Angeles")


def pacific_now():
    return datetime.now(PACIFIC)


def timestamp_fields(now):
    local = now.astimezone(PACIFIC)
    return {"created_at": local.isoformat(), "timezone": PACIFIC.key,
            "timezone_abbreviation": local.tzname()}


def experiment_name(now):
    return now.astimezone(PACIFIC).strftime("test_%Y-%m-%d_%H-%M-%S.%f_%Z")


def inputs_path(output):
    return Path(output).with_suffix(".inputs.json")


def write_inputs(output, cases):
    """Create the deterministic companion once; never overwrite an existing file."""
    path = inputs_path(output)
    payload = {"format_version": 1, "cases": cases}
    data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as handle:
        handle.write(data)
    return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def read_inputs(output, reference):
    """Resolve the adjacent file and verify its bytes before reading token IDs."""
    path = inputs_path(output)
    if reference["path"] != path.name:
        raise ValueError("Inputs reference must name the adjacent .inputs.json file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("Inputs file SHA-256 mismatch")
    payload = json.loads(data)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported inputs format version")
    return payload["cases"]
