#!/usr/bin/env python
"""Run Qwen3.5 configurations sequentially in fresh benchmark processes.

Use --dry-run to inspect every command without launching children or writing files.
This driver never imports the benchmark, PyTorch, or GPU reporting utilities.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

from trkernels.models.model_path import resolve_model_path


REPO = Path(__file__).resolve().parents[1]
EXPERIMENTAL_FLAG = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
# name, model, decode convolution, decode recurrence, experimental flag
CONFIGURATIONS = (
    ("stock_default", "stock", "causal_conv1d", "fla", None),
    ("stock_experimental", "stock", "causal_conv1d", "fla", "1"),
    ("vendored_baseline", "vendored", "causal_conv1d", "fla", "1"),
    ("both_fla", "vendored", "fla", "fla", "1"),
    ("custom_convolution", "vendored", "trkernels", "fla", "1"),
    ("custom_recurrence", "vendored", "causal_conv1d", "trkernels", "1"),
    ("both_custom", "vendored", "trkernels", "trkernels", "1"),
)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Otherwise use TRKERNELS_QWEN35_MODEL_PATH")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory, preferably under results/qwen35_benchmark/")
    parser.add_argument("--rounds", type=positive_int, default=5)
    parser.add_argument("--prompt-lengths", type=positive_int, nargs="+", default=[128, 2048])
    parser.add_argument("--decode-steps", type=positive_int, default=128)
    parser.add_argument("--warmup-trials", type=nonnegative_int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def build_schedule(args, model_path, output_dir):
    runs = []
    for round_number in range(1, args.rounds + 1):
        order = CONFIGURATIONS if round_number % 2 else reversed(CONFIGURATIONS)
        for name, model, conv, delta, experimental in order:
            stem = f"round_{round_number:02d}_{name}"
            output = output_dir / f"{stem}.json"
            command = [sys.executable, str(REPO / "scripts/bench_qwen35.py"),
                       "--model", model, "--model-path", str(model_path),
                       "--prompt-lengths", *map(str, args.prompt_lengths),
                       "--decode-steps", str(args.decode_steps),
                       "--warmup-trials", str(args.warmup_trials), "--trials", "1",
                       "--output", str(output)]
            if model == "vendored":
                command.extend(["--decode-conv", conv, "--decode-delta", delta])
            runs.append({
                "round": round_number, "configuration": name, "model": model,
                "backends": {"prefill_conv": "causal_conv1d", "prefill_delta": "fla",
                             "decode_conv": conv, "decode_delta": delta},
                "experimental_flag": experimental, "command": command,
                "output": str(output), "log": str(output_dir / f"{stem}.log"),
                "status": "pending", "returncode": None,
            })
    return runs


def child_environment(experimental):
    environment = os.environ.copy()
    if experimental is None:
        environment.pop(EXPERIMENTAL_FLAG, None)
    else:
        environment[EXPERIMENTAL_FLAG] = experimental
    return environment


def write_manifest(path, manifest):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def print_run(index, total, run):
    flag = run["experimental_flag"]
    print(f"[{index}/{total}] round {run['round']}: {run['configuration']}; "
          f"{EXPERIMENTAL_FLAG}={'unset' if flag is None else flag}", flush=True)
    print(shlex.join(run["command"]), flush=True)
    print(f"Log: {run['log']}", flush=True)


class RunInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f"Interrupted by signal {signum}")


def run_child(run):
    # Use a regular exception for signals so subprocess.run kills AND waits for
    # its child, instead of KeyboardInterrupt's bounded wait in Popen.__exit__.
    def interrupt(signum, frame):
        raise RunInterrupted(signum)

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, interrupt)
        with Path(run["log"]).open("x") as log:
            return subprocess.run(run["command"], cwd=REPO,
                                  env=child_environment(run["experimental_flag"]),
                                  stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def validate_report(run, args, model_path):
    """Reject missing/incomplete or mismatched child reports before continuing."""
    report = json.loads(Path(run["output"]).read_text())
    expected = {"status": "completed", "complete": True, "model": run["model"],
                "backends": run["backends"], "warmup_trials": args.warmup_trials,
                "measured_trials": 1, "dispatch_profiled": False,
                "measurement": "fixed_token_replay"}
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Child report {key}: expected {value!r}, got {report.get(key)!r}")
    environment = report["environment"]
    if environment["environment"].get(EXPERIMENTAL_FLAG) != run["experimental_flag"]:
        raise ValueError("Child report experimental flag differs from requested setting")
    if environment["model_path"] != str(model_path):
        raise ValueError("Child report checkpoint path differs from requested path")
    if len(report["cases"]) != len(args.prompt_lengths):
        raise ValueError("Child report workload count differs from requested count")
    for case, length in zip(report["cases"], args.prompt_lengths):
        if len(case["prompt_ids"]) != length or len(case["continuation_ids"]) != args.decode_steps:
            raise ValueError("Child report token counts differ from requested workload")
        if len(case["warmup_trials"]) != args.warmup_trials or len(case["measured_trials"]) != 1:
            raise ValueError("Child report trial counts differ from requested counts")
        if case["summary"] is None:
            raise ValueError("Child report has no workload summary")
        for trial in case["warmup_trials"] + case["measured_trials"]:
            if (trial["prompt_tokens"] != length or trial["decode_calls"] != args.decode_steps
                    or trial["final_cache_length"] != length + args.decode_steps
                    or trial["final_logits_finite"] is not True):
                raise ValueError("Child report trial workload or execution checks failed")


def main(argv=None):
    args = parse_args(argv)
    try:
        model_path = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        runs = build_schedule(args, model_path, output_dir)
        if args.dry_run:
            print(f"DRY RUN: {len(runs)} processes; no children or files created. Working directory: {REPO}")
            for index, run in enumerate(runs, 1):
                print_run(index, len(runs), run)
            return 0
        output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    manifest_path = output_dir / "manifest.json"
    manifest = {
        "manifest_version": 1, "status": "running", "complete": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cwd": str(REPO), "model_path": str(model_path),
        "rounds": args.rounds, "prompt_lengths": args.prompt_lengths,
        "decode_steps": args.decode_steps, "warmup_trials": args.warmup_trials,
        "measured_trials_per_workload": 1, "runs": runs,
    }
    current = None
    exit_code = 0
    try:
        write_manifest(manifest_path, manifest)
        for index, current in enumerate(runs, 1):
            print_run(index, len(runs), current)
            current["status"] = "running"
            write_manifest(manifest_path, manifest)
            current["returncode"] = run_child(current)
            if current["returncode"] != 0:
                raise RuntimeError(f"Child exited with code {current['returncode']}; see {current['log']}")
            validate_report(current, args, model_path)
            current["status"] = "completed"
            write_manifest(manifest_path, manifest)
            print(f"Completed {index}/{len(runs)}: {current['configuration']}", flush=True)
        manifest.update(status="completed", complete=True)
    except (RunInterrupted, KeyboardInterrupt) as exc:
        exit_code = 128 + (exc.signum if isinstance(exc, RunInterrupted) else signal.SIGINT)
        manifest.update(status="interrupted", error=str(exc) or "KeyboardInterrupt")
        if current is not None and current["status"] != "completed":
            current["status"] = "interrupted"
        print("Interrupted; completed outputs preserved.", file=sys.stderr)
    except Exception as exc:
        exit_code = 1
        manifest.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if current is not None and current["status"] != "completed":
            current.update(status="error", error=manifest["error"])
        print(manifest["error"], file=sys.stderr)
    finally:
        write_manifest(manifest_path, manifest)
    print(f"Saved {manifest_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
