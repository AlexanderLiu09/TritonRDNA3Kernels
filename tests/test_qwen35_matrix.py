"""CPU driver checks. Matrix children are simulated; no benchmark is launched."""

import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("bench_qwen35_matrix")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint with spaces"
    path.mkdir()
    (path / "config.json").write_text("{}")
    monkeypatch.setenv("TRKERNELS_QWEN35_MODEL_PATH", str(path))
    return path


def child_report(run, manifest):
    cases = []
    for length in manifest["prompt_lengths"]:
        steps = manifest["decode_steps"]
        trial = {"prompt_tokens": length, "decode_calls": steps,
                 "final_cache_length": length + steps, "final_logits_finite": True}
        cases.append({"prompt_ids": list(range(length)), "continuation_ids": list(range(steps)),
                      "warmup_trials": [dict(trial) for _ in range(manifest["warmup_trials"])],
                      "measured_trials": [trial], "summary": {"num_measured_trials": 1}})
    return {
        "status": "completed", "complete": True, "model": run["model"],
        "backends": run["backends"], "warmup_trials": manifest["warmup_trials"],
        "measured_trials": 1, "dispatch_profiled": False, "measurement": "fixed_token_replay",
        "environment": {"model_path": manifest["model_path"],
                        "environment": {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": run["experimental_flag"]}},
        "cases": cases,
    }


def install_simulated_children(matrix, monkeypatch, output_dir, fault=None):
    calls = []

    def run(command, *, cwd, env, stdout, stderr, check):
        manifest = json.loads((output_dir / "manifest.json").read_text())
        index = len(calls)
        current = manifest["runs"][index]
        assert all(r["status"] == "completed" for r in manifest["runs"][:index])
        assert current["status"] == "running"
        assert all(r["status"] == "pending" for r in manifest["runs"][index + 1:])
        assert command == current["command"] and command[0] == sys.executable
        assert Path(command[1]).is_absolute() and cwd == matrix.REPO
        assert env.get(matrix.EXPERIMENTAL_FLAG) == current["experimental_flag"]
        assert env["MATRIX_TEST_SENTINEL"] == "inherited"
        assert stderr == subprocess.STDOUT and check is False
        assert command[command.index("--trials") + 1] == "1"
        assert command[command.index("--model-path") + 1] == manifest["model_path"]
        if current["model"] == "stock":
            assert "--decode-conv" not in command and "--decode-delta" not in command
        else:
            assert command[command.index("--decode-conv") + 1] == current["backends"]["decode_conv"]
            assert command[command.index("--decode-delta") + 1] == current["backends"]["decode_delta"]
        calls.append(current["configuration"])
        stdout.write("simulated stdout and stderr\n")
        report = child_report(current, manifest)
        if index == 2 and fault:
            if fault == "exit":
                return SimpleNamespace(returncode=7)
            if fault == "interrupt":
                raise matrix.RunInterrupted(signal.SIGINT)
            if fault == "missing":
                return SimpleNamespace(returncode=0)
            if fault == "invalid_json":
                Path(current["output"]).write_text("unfinished")
                return SimpleNamespace(returncode=0)
            if fault == "incomplete":
                report["complete"] = False
            elif fault == "flag":
                report["environment"]["environment"][matrix.EXPERIMENTAL_FLAG] = None
            elif fault == "backend":
                report["backends"]["decode_delta"] = "wrong"
            elif fault == "workload":
                report["cases"][0]["prompt_ids"].pop()
            elif fault == "trials":
                report["cases"][0]["measured_trials"] = []
        Path(current["output"]).write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv(matrix.EXPERIMENTAL_FLAG, "1")
    monkeypatch.setenv("MATRIX_TEST_SENTINEL", "inherited")
    monkeypatch.setattr(matrix.subprocess, "run", run)
    return calls


def test_default_schedule_and_successful_simulated_execution(matrix, checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "matrix"
    calls = install_simulated_children(matrix, monkeypatch, output)
    assert matrix.main(["--output-dir", str(output)]) == 0
    names = ["stock_default", "stock_experimental", "vendored_baseline", "both_fla",
             "custom_convolution", "custom_recurrence", "both_custom"]
    assert calls == names + names[::-1] + names + names[::-1] + names
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["complete"]
    assert manifest["prompt_lengths"] == [128, 2048] and manifest["warmup_trials"] == 2
    assert manifest["decode_steps"] == 128 and manifest["measured_trials_per_workload"] == 1
    assert len(manifest["driver_sha256"]) == 64
    assert len(list(output.glob("round_*.json"))) == len(list(output.glob("*.log"))) == 35
    assert not (output / "manifest.json.tmp").exists()
    for run in manifest["runs"]:
        assert run["status"] == "completed" and run["returncode"] == 0
        assert Path(run["log"]).read_text() == "simulated stdout and stderr\n"
    assert os.environ[matrix.EXPERIMENTAL_FLAG] == "1"


@pytest.mark.parametrize("fault", ["exit", "interrupt", "missing", "invalid_json", "incomplete",
                                  "flag", "backend", "workload", "trials"])
def test_failure_preserves_completed_outputs_and_stops(matrix, checkpoint, tmp_path, monkeypatch, fault):
    output = tmp_path / "matrix"
    calls = install_simulated_children(matrix, monkeypatch, output, fault)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    expected_code = 130 if fault == "interrupt" else 1
    assert matrix.main(["--output-dir", str(output), "--rounds", "1"]) == expected_code
    assert len(calls) == 3
    manifest = json.loads((output / "manifest.json").read_text())
    expected_status = "interrupted" if fault == "interrupt" else "error"
    assert manifest["status"] == expected_status and not manifest["complete"]
    assert all(run["status"] == "completed" for run in manifest["runs"][:2])
    assert manifest["runs"][2]["status"] == expected_status
    assert all(run["status"] == "pending" for run in manifest["runs"][3:])
    for run in manifest["runs"][:2]:
        assert json.loads(Path(run["output"]).read_text())["complete"]
        assert Path(run["log"]).exists()
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def test_dry_run_creates_nothing_and_launches_nothing(matrix, checkpoint, tmp_path, monkeypatch, capsys):
    output = tmp_path / "absent_parent" / "matrix"
    monkeypatch.setattr(matrix, "run_child", lambda run: pytest.fail("Dry run launched a child"))
    assert matrix.main(["--output-dir", str(output), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "DRY RUN: 35 processes" in text
    assert text.count("--trials 1") == 35
    assert text.count(f"{matrix.EXPERIMENTAL_FLAG}=unset") == 5
    assert not output.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_existing_directory_is_preserved(matrix, checkpoint, tmp_path, monkeypatch, dry_run):
    output = tmp_path / "existing"
    output.mkdir()
    original = output / "manifest.json"
    original.write_text("original")
    monkeypatch.setattr(matrix, "run_child", lambda run: pytest.fail("Existing directory launched a child"))
    args = ["--output-dir", str(output)] + (["--dry-run"] if dry_run else [])
    assert matrix.main(args) == 1
    assert original.read_text() == "original"


@pytest.mark.parametrize("option,value", [("--rounds", "0"), ("--decode-steps", "0"),
                                        ("--prompt-lengths", "0"), ("--warmup-trials", "-1")])
def test_invalid_counts(matrix, option, value):
    with pytest.raises(SystemExit):
        matrix.parse_args(["--output-dir", "unused", option, value])


def test_explicit_checkpoint_and_custom_workload(matrix, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setenv("TRKERNELS_QWEN35_MODEL_PATH", "/missing")
    output = tmp_path / "matrix"
    install_simulated_children(matrix, monkeypatch, output)
    assert matrix.main(["--model-path", str(checkpoint), "--output-dir", str(output),
                        "--rounds", "1", "--prompt-lengths", "3", "5",
                        "--decode-steps", "2", "--warmup-trials", "0"]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["prompt_lengths"] == [3, 5] and manifest["warmup_trials"] == 0
    assert manifest["decode_steps"] == 2 and len(manifest["runs"]) == 7


def test_missing_checkpoint_does_not_create_outputs(matrix, tmp_path, monkeypatch):
    monkeypatch.delenv("TRKERNELS_QWEN35_MODEL_PATH", raising=False)
    output = tmp_path / "matrix"
    assert matrix.main(["--output-dir", str(output)]) == 1
    assert not output.exists()


def test_import_does_not_load_gpu_modules(matrix):
    # A fresh CPU interpreter establishes this independently of pytest's imports.
    code = ("import runpy, sys; runpy.run_path(sys.argv[1]); "
            "assert 'torch' not in sys.modules; assert 'bench_qwen35' not in sys.modules")
    subprocess.run([sys.executable, "-c", code, matrix.__file__], check=True)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interruption_reaps_a_harmless_cpu_child(matrix, tmp_path, signum):
    # This child only records its PID, signals the parent, and waits. No benchmark.
    pid_path = tmp_path / "pid"
    code = ("import os, signal, sys, time; from pathlib import Path; "
            "Path(sys.argv[1]).write_text(str(os.getpid())); "
            "os.kill(os.getppid(), int(sys.argv[2])); time.sleep(30)")
    run = {"command": [sys.executable, "-c", code, str(pid_path), str(signum)],
           "log": str(tmp_path / "child.log"), "experimental_flag": None}
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(matrix.RunInterrupted) as exc:
        matrix.run_child(run)
    assert exc.value.signum == signum
    pid = int(pid_path.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers
