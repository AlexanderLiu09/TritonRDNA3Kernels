"""CPU driver checks. Matrix children are simulated; no benchmark is launched."""

import importlib
from datetime import datetime
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("bench_qwen35_matrix")
    now = datetime(2026, 9, 21, 14, 30, 5, 123456, tzinfo=module.reports.PACIFIC)
    monkeypatch.setattr(module.reports, "pacific_now", lambda: now)
    return module


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint with spaces"
    path.mkdir()
    (path / "config.json").write_text("{}")
    monkeypatch.setenv("TRKERNELS_QWEN35_MODEL_PATH", str(path))
    return path


def child_report(matrix, run, manifest):
    cases = []
    inputs = []
    for length in manifest["prompt_lengths"]:
        steps = manifest["decode_steps"]
        scale = 1 + [config[0] for config in matrix.CONFIGURATIONS].index(run["configuration"])
        trial = {"prompt_tokens": length, "decode_calls": steps,
                 "prefill_seconds": 2 * run["round"] * scale,
                 "decode_seconds": 8 * run["round"] * scale,
                 "final_cache_length": length + steps, "final_logits_finite": True}
        inputs.append({"name": f"prompt_{length}", "prompt_ids": list(range(length)),
                       "continuation_ids": list(range(steps))})
        cases.append({"name": f"prompt_{length}", "prompt_tokens": length, "decode_calls": steps,
                      "warmup_trials": [dict(trial, prefill_seconds=900, decode_seconds=9000)
                                        for _ in range(manifest["warmup_trials"])],
                      "measured_trials": [trial], "summary": {"num_measured_trials": 1}})
    return {
        "report_version": 3, "status": "completed", "complete": True, "model": run["model"],
        "inputs": matrix.reports.write_inputs(run["output"], inputs),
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
        report = child_report(matrix, current, manifest)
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
                report["environment"]["environment"][matrix.EXPERIMENTAL_FLAG] = (
                    None if current["experimental_flag"] == "1" else "1")
            elif fault == "backend":
                report["backends"]["decode_delta"] = "wrong"
            elif fault == "workload":
                report["cases"][0]["prompt_tokens"] += 1
            elif fault == "trials":
                report["cases"][0]["measured_trials"] = []
            elif fault == "duration":
                report["cases"][0]["measured_trials"][0]["decode_seconds"] = -1
            elif fault == "missing_inputs":
                Path(current["inputs"]).unlink()
            elif fault == "altered_inputs":
                with Path(current["inputs"]).open("a") as f:
                    f.write(" ")
            elif fault in ("case_name", "input_count", "different_ids"):
                tokens = matrix.reports.read_inputs(current["output"], report["inputs"])
                if fault == "case_name":
                    tokens[0]["name"] = "wrong"
                elif fault == "input_count":
                    tokens[0]["prompt_ids"].pop()
                else:
                    tokens[0]["prompt_ids"][0] += 1
                Path(current["inputs"]).unlink()
                report["inputs"] = matrix.reports.write_inputs(current["output"], tokens)
        Path(current["output"]).write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv(matrix.EXPERIMENTAL_FLAG, "1")
    monkeypatch.setenv("MATRIX_TEST_SENTINEL", "inherited")
    monkeypatch.setattr(matrix.subprocess, "run", run)
    return calls


def test_default_schedule_and_successful_simulated_execution(matrix, checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "matrix" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    calls = install_simulated_children(matrix, monkeypatch, output)
    assert matrix.main(["--output-root", str(output.parent)]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert calls == [run["configuration"] for run in manifest["runs"]]
    assert manifest["status"] == "completed" and manifest["complete"]
    assert manifest["manifest_version"] == 2 and manifest["seed"] == 0
    assert manifest["scheduling_policy"] == "seeded_shuffle"
    assert manifest["created_at"] == "2026-09-21T14:30:05.123456-07:00"
    assert manifest["timezone_abbreviation"] == "PDT" and "created_utc" not in manifest
    assert manifest["prompt_lengths"] == [128, 2048] and manifest["warmup_trials"] == 2
    assert manifest["decode_steps"] == 128 and manifest["measured_trials_per_workload"] == 1
    assert len(manifest["driver_sha256"]) == 64
    assert len(list(output.rglob("round_*.json"))) == 70
    assert len(list(output.rglob("*.inputs.json"))) == len(list(output.rglob("*.log"))) == 35
    assert {p.name for p in output.iterdir() if p.is_dir()} == {
        "stock_math", "stock_AO", "vendored_causal_conv1d_fla_AO", "vendored_fla_fla_AO",
        "vendored_trkernels_fla_AO", "vendored_causal_conv1d_trkernels_AO", "vendored_trkernels_trkernels_AO"}
    assert not (output / "manifest.json.tmp").exists()
    for run in manifest["runs"]:
        assert run["status"] == "completed" and run["returncode"] == 0
        assert run["inputs_sha256"] == manifest["inputs_sha256"]
        assert Path(run["log"]).read_text() == "simulated stdout and stderr\n"
    assert os.environ[matrix.EXPERIMENTAL_FLAG] == "1"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["summary_version"] == 1 and summary["complete"]
    assert summary["status"] == "completed"
    assert summary["completed_runs"] == summary["expected_runs"] == 35
    assert summary["inputs_sha256"] == manifest["inputs_sha256"]
    assert summary["created_at"] == manifest["created_at"]
    assert not summary["warmups_included"]
    assert not (output / "summary.json.tmp").exists()
    for scale, group in enumerate(summary["configurations"], 1):
        assert group["configuration"] == matrix.CONFIGURATIONS[scale - 1][0]
        assert [report["round"] for report in group["reports"]] == [1, 2, 3, 4, 5]
        assert all((output / report["path"]).is_file() and not Path(report["path"]).is_absolute()
                   for report in group["reports"])
        assert [case["prompt_tokens"] for case in group["cases"]] == [128, 2048]
        for case in group["cases"]:
            assert case["measured_trials"] == 5
            assert case["prefill"] == {"median_seconds": 6 * scale, "median_ms": 6000 * scale,
                                       "min_ms": 2000 * scale, "max_ms": 10000 * scale}
            assert case["decode"]["median_seconds"] == 24 * scale
            assert case["decode"]["median_ms_per_token"] == 24000 * scale / 128
            assert case["decode"]["tokens_per_second"] == 128 / (24 * scale)
            for baseline, multiplier in (("stock_default", 1), ("stock_experimental", 2),
                                         ("vendored_baseline", 3)):
                assert case["speedup_vs"][baseline] == {"prefill": multiplier / scale,
                                                       "decode": multiplier / scale}


@pytest.mark.parametrize("fault", ["exit", "interrupt", "missing", "invalid_json", "incomplete",
                                  "flag", "backend", "workload", "trials", "missing_inputs",
                                  "altered_inputs", "case_name", "input_count", "different_ids", "duration"])
def test_failure_preserves_completed_outputs_and_stops(matrix, checkpoint, tmp_path, monkeypatch, fault):
    output = tmp_path / "matrix" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    calls = install_simulated_children(matrix, monkeypatch, output, fault)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    expected_code = 130 if fault == "interrupt" else 1
    assert matrix.main(["--output-root", str(output.parent), "--rounds", "1"]) == expected_code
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
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == expected_status and not summary["complete"]
    assert summary["completed_runs"] == 2 and summary["expected_runs"] == 7
    assert len(summary["configurations"]) == 2
    for group in summary["configurations"]:
        assert len(group["reports"]) == 1
        assert all(case["measured_trials"] == 1 and case["speedup_vs"] is None for case in group["cases"])


def test_dry_run_creates_nothing_and_launches_nothing(matrix, checkpoint, tmp_path, monkeypatch, capsys):
    output = tmp_path / "absent_parent" / "matrix"
    monkeypatch.setattr(matrix, "run_child", lambda run: pytest.fail("Dry run launched a child"))
    assert matrix.main(["--output-root", str(output), "--seed", "42", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "DRY RUN: 35 processes" in text
    assert "Scheduling policy: seeded_shuffle; seed: 42" in text
    assert "test_2026-09-21_14-30-05.123456_PDT" in text
    assert text.count("--trials 1") == 35
    assert text.count(f"{matrix.EXPERIMENTAL_FLAG}=unset") == 5
    assert not output.parent.exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_existing_directory_is_preserved(matrix, checkpoint, tmp_path, monkeypatch, dry_run):
    output = tmp_path / "existing" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    output.mkdir(parents=True)
    original = output / "manifest.json"
    original.write_text("original")
    monkeypatch.setattr(matrix, "run_child", lambda run: pytest.fail("Existing directory launched a child"))
    args = ["--output-root", str(output.parent)] + (["--dry-run"] if dry_run else [])
    assert matrix.main(args) == 1
    assert original.read_text() == "original"


@pytest.mark.parametrize("option,value", [("--rounds", "0"), ("--decode-steps", "0"),
                                        ("--prompt-lengths", "0"), ("--warmup-trials", "-1"),
                                        ("--seed", "-1"), ("--seed", "abc")])
def test_invalid_counts(matrix, option, value):
    with pytest.raises(SystemExit):
        matrix.parse_args([option, value])


def test_explicit_checkpoint_and_custom_workload(matrix, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setenv("TRKERNELS_QWEN35_MODEL_PATH", "/missing")
    output = tmp_path / "matrix" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    install_simulated_children(matrix, monkeypatch, output)
    assert matrix.main(["--model-path", str(checkpoint), "--output-root", str(output.parent),
                        "--rounds", "1", "--prompt-lengths", "3", "5",
                        "--decode-steps", "2", "--warmup-trials", "0", "--seed", "42"]) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["prompt_lengths"] == [3, 5] and manifest["warmup_trials"] == 0
    assert manifest["decode_steps"] == 2 and len(manifest["runs"]) == 7
    assert manifest["seed"] == 42


def test_missing_checkpoint_does_not_create_outputs(matrix, tmp_path, monkeypatch):
    monkeypatch.delenv("TRKERNELS_QWEN35_MODEL_PATH", raising=False)
    output = tmp_path / "matrix"
    assert matrix.main(["--output-root", str(output)]) == 1
    assert not output.exists()


def test_output_cli_defaults_and_removed_argument(matrix):
    args = matrix.parse_args([])
    assert args.output_root == matrix.REPO / "results/qwen35_benchmark"
    assert args.seed == 0
    with pytest.raises(SystemExit):
        matrix.parse_args(["--output-dir", "obsolete"])


def test_seeded_schedule_reproducibility_and_permutations(matrix, checkpoint, tmp_path):
    def schedule(seed):
        args = matrix.parse_args(["--seed", str(seed)])
        return matrix.build_schedule(args, checkpoint, tmp_path / "test")

    state = random.getstate()
    first = schedule(0)
    assert first == schedule(0)
    assert [r["configuration"] for r in first] != [r["configuration"] for r in schedule(42)]
    assert random.getstate() == state
    names = {"stock_default", "stock_experimental", "vendored_baseline", "both_fla",
             "custom_convolution", "custom_recurrence", "both_custom"}
    for seed in (0, 1, 42):
        runs = schedule(seed)
        for round_number in range(1, 6):
            order = [r["configuration"] for r in runs if r["round"] == round_number]
            assert len(order) == 7 and set(order) == names
        assert len({r["output"] for r in runs}) == 35


def test_later_invocation_uses_a_new_timestamp_directory(matrix, checkpoint, tmp_path, monkeypatch):
    root = tmp_path / "matrix"
    first = root / matrix.reports.experiment_name(matrix.reports.pacific_now())
    install_simulated_children(matrix, monkeypatch, first)
    assert matrix.main(["--output-root", str(root), "--rounds", "1"]) == 0
    original = (first / "manifest.json").read_bytes()
    later = datetime(2026, 9, 21, 14, 31, 0, tzinfo=matrix.reports.PACIFIC)
    monkeypatch.setattr(matrix.reports, "pacific_now", lambda: later)
    second = root / matrix.reports.experiment_name(later)
    install_simulated_children(matrix, monkeypatch, second)
    assert matrix.main(["--output-root", str(root), "--rounds", "1"]) == 0
    assert first != second and len(list(root.iterdir())) == 2
    assert (first / "manifest.json").read_bytes() == original


def test_import_does_not_load_gpu_modules(matrix):
    # A fresh CPU interpreter establishes this independently of pytest's imports.
    code = ("import runpy, sys; runpy.run_path(sys.argv[1]); "
            "assert 'torch' not in sys.modules; assert 'bench_qwen35' not in sys.modules")
    subprocess.run([sys.executable, "-c", code, matrix.__file__], check=True)


def test_even_trial_median_and_throughput_arithmetic(matrix):
    trials = [{"prefill_seconds": p, "decode_seconds": d}
              for p, d in zip([1, 3, 5, 7], [2, 4, 10, 20])]
    summary = matrix.summarize_trials(trials, 14)
    assert summary["measured_trials"] == 4
    assert summary["prefill"]["median_seconds"] == 4
    assert summary["decode"] == {
        "median_seconds": 7, "median_ms": 7000, "min_ms": 2000, "max_ms": 20000,
        "median_ms_per_token": 500, "tokens_per_second": 2,
        "min_ms_per_token": 2000 / 14, "max_ms_per_token": 20000 / 14,
    }


def test_first_child_failure_produces_empty_partial_summary(matrix, checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "matrix" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    monkeypatch.setattr(matrix, "run_child", lambda run: 9)
    assert matrix.main(["--output-root", str(output.parent)]) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert not summary["complete"] and summary["completed_runs"] == 0
    assert summary["configurations"] == []


def test_summary_write_failure_preserves_reports(matrix, checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "matrix" / matrix.reports.experiment_name(matrix.reports.pacific_now())
    install_simulated_children(matrix, monkeypatch, output)

    def fail(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(matrix, "save_summary", fail)
    assert matrix.main(["--output-root", str(output.parent), "--rounds", "1"]) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["summary_error"] == "OSError: disk failure"
    assert manifest["status"] == "error" and not manifest["complete"]
    assert all(run["status"] == "completed" and Path(run["output"]).is_file()
               for run in manifest["runs"])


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
