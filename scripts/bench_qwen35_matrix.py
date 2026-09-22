#!/usr/bin/env python
"""Run Qwen3.5 configurations sequentially in fresh benchmark processes.

Use --dry-run to inspect every command without launching children or writing files.
This driver never imports the benchmark, PyTorch, or GPU reporting utilities.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import signal
import statistics
import subprocess
import sys

from trkernels.models.model_path import resolve_model_path
from trkernels.utils import benchmark_reports as reports


REPO = Path(__file__).resolve().parents[1]
EXPERIMENTAL_FLAG = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
SCHEDULING_POLICY = "seeded_shuffle"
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
    parser.add_argument("--output-root", type=Path, default=REPO / "results/qwen35_benchmark",
                        help="Parent for an automatically named test_<Pacific datetime> directory")
    parser.add_argument("--seed", type=nonnegative_int, default=0)
    parser.add_argument("--rounds", type=positive_int, default=5)
    parser.add_argument("--prompt-lengths", type=positive_int, nargs="+", default=[128, 2048])
    parser.add_argument("--decode-steps", type=positive_int, default=128)
    parser.add_argument("--warmup-trials", type=nonnegative_int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def build_schedule(args, model_path, output_dir):
    runs = []
    rng = random.Random(args.seed)
    for round_number in range(1, args.rounds + 1):
        order = list(CONFIGURATIONS)
        rng.shuffle(order)
        for name, model, conv, delta, experimental in order:
            suffix = "AO" if experimental == "1" else "math"
            folder = f"stock_{suffix}" if model == "stock" else f"vendored_{conv}_{delta}_{suffix}"
            stem = output_dir / folder / f"round_{round_number:02d}"
            output = stem.with_suffix(".json")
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
                "output": str(output), "inputs": str(reports.inputs_path(output)),
                "log": str(stem.with_suffix(".log")),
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


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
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
    expected = {"report_version": 3, "status": "completed", "complete": True, "model": run["model"],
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
    inputs = reports.read_inputs(run["output"], report["inputs"])
    if len(report["cases"]) != len(args.prompt_lengths) or len(inputs) != len(args.prompt_lengths):
        raise ValueError("Child report workload count differs from requested count")
    for case, tokens, length in zip(report["cases"], inputs, args.prompt_lengths):
        if case["name"] != f"prompt_{length}" or tokens["name"] != case["name"]:
            raise ValueError("Child report and inputs case names differ from requested workload")
        if (case["prompt_tokens"] != length or case["decode_calls"] != args.decode_steps
                or len(tokens["prompt_ids"]) != length or len(tokens["continuation_ids"]) != args.decode_steps):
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
            for phase in ("prefill_seconds", "decode_seconds"):
                if not math.isfinite(trial[phase]) or trial[phase] <= 0:
                    raise ValueError(f"Child report has invalid {phase}")
    return report["inputs"]["sha256"]


def summarize_trials(trials, decode_steps):
    """Aggregate raw measured durations, never per-file summaries or warmups."""
    result = {"measured_trials": len(trials)}
    for phase in ("prefill", "decode"):
        seconds = [trial[f"{phase}_seconds"] for trial in trials]
        median = statistics.median(seconds)
        result[phase] = {
            "median_seconds": median, "median_ms": median * 1000,
            "min_ms": min(seconds) * 1000, "max_ms": max(seconds) * 1000,
        }
    decode = result["decode"]
    decode.update(median_ms_per_token=decode["median_ms"] / decode_steps,
                  tokens_per_second=decode_steps / decode["median_seconds"],
                  min_ms_per_token=decode["min_ms"] / decode_steps,
                  max_ms_per_token=decode["max_ms"] / decode_steps)
    return result


def build_summary(manifest, output_dir):
    """Read validated completed children; failed/pending children remain excluded.

    Also callable on an existing experiment without loading a model. Speedups
    are withheld for partial experiments to avoid comparing different rounds.
    """
    output_dir = Path(output_dir).resolve()
    args = argparse.Namespace(**manifest)
    grouped = {}
    completed = [run for run in manifest["runs"] if run["status"] == "completed"]
    for run in completed:
        digest = validate_report(run, args, Path(manifest["model_path"]))
        if digest != manifest["inputs_sha256"] or digest != run["inputs_sha256"]:
            raise ValueError("Summary input hashes differ across completed children")
        report = json.loads(Path(run["output"]).read_text())
        key = run["configuration"]
        group = grouped.setdefault(key, {"configuration": key, "model": run["model"],
                                        "backends": run["backends"],
                                        "experimental_flag": run["experimental_flag"],
                                        "reports": [], "cases": {}})
        group["reports"].append({"round": run["round"],
                                 "path": str(Path(run["output"]).resolve().relative_to(output_dir))})
        for case in report["cases"]:
            entry = group["cases"].setdefault(case["name"], {
                "name": case["name"], "prompt_tokens": case["prompt_tokens"],
                "decode_calls": case["decode_calls"], "trials": [],
            })
            entry["trials"].extend(case["measured_trials"])

    complete = manifest["complete"] and len(completed) == len(manifest["runs"])
    configurations = []
    for name, *_ in CONFIGURATIONS:
        if name not in grouped:
            continue
        group = grouped[name]
        group["reports"].sort(key=lambda report: report["round"])
        cases = list(group["cases"].values())
        for case in cases:
            trials = case.pop("trials")
            case.update(summarize_trials(trials, case["decode_calls"]))
            case["speedup_vs"] = None
        group["cases"] = cases
        configurations.append(group)

    if complete:
        lookup = {(group["configuration"], case["name"]): case
                  for group in configurations for case in group["cases"]}
        for group in configurations:
            for case in group["cases"]:
                case["speedup_vs"] = {
                    baseline: {phase: lookup[baseline, case["name"]][phase]["median_seconds"]
                               / case[phase]["median_seconds"] for phase in ("prefill", "decode")}
                    for baseline in ("stock_default", "stock_experimental", "vendored_baseline")
                }
    return {
        "summary_version": 1, "status": manifest["status"], "complete": complete,
        **{key: manifest[key] for key in ("created_at", "timezone", "timezone_abbreviation",
                                         "seed", "scheduling_policy", "rounds", "prompt_lengths",
                                         "decode_steps", "warmup_trials", "inputs_sha256")},
        "manifest": "manifest.json",
        "aggregation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "completed_runs": len(completed), "expected_runs": len(manifest["runs"]),
        "measurement": "fixed_token_replay", "warmups_included": False,
        "method": "Median raw measured phase durations; throughput = decode calls / median decode seconds; "
                  "speedup = baseline median / candidate median. Min/max are observed ranges, not confidence intervals.",
        "notice": "All completed measured trials retained. Partial summaries omit speedups. "
                  "Configuration settings are not profiled dispatch or numerical parity evidence.",
        "configurations": configurations,
    }


def save_summary(manifest, output_dir):
    path = Path(output_dir) / "summary.json"
    write_json(path, build_summary(manifest, output_dir))
    return path


def main(argv=None):
    args = parse_args(argv)
    try:
        model_path = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
        started = reports.pacific_now()
        output_dir = args.output_root.expanduser().resolve() / reports.experiment_name(started)
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        runs = build_schedule(args, model_path, output_dir)
        print(f"Scheduling policy: {SCHEDULING_POLICY}; seed: {args.seed}", flush=True)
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
        "manifest_version": 2, "status": "running", "complete": False,
        **reports.timestamp_fields(started),
        "seed": args.seed, "scheduling_policy": SCHEDULING_POLICY,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cwd": str(REPO), "model_path": str(model_path),
        "rounds": args.rounds, "prompt_lengths": args.prompt_lengths,
        "decode_steps": args.decode_steps, "warmup_trials": args.warmup_trials,
        "measured_trials_per_workload": 1, "inputs_sha256": None, "runs": runs,
    }
    current = None
    exit_code = 0
    try:
        write_json(manifest_path, manifest)
        for index, current in enumerate(runs, 1):
            print_run(index, len(runs), current)
            current["status"] = "running"
            write_json(manifest_path, manifest)
            Path(current["output"]).parent.mkdir(parents=True, exist_ok=True)
            current["returncode"] = run_child(current)
            if current["returncode"] != 0:
                raise RuntimeError(f"Child exited with code {current['returncode']}; see {current['log']}")
            digest = validate_report(current, args, model_path)
            if manifest["inputs_sha256"] is not None and manifest["inputs_sha256"] != digest:
                raise ValueError("Child input IDs differ from earlier matrix workloads")
            manifest["inputs_sha256"] = digest
            current["inputs_sha256"] = digest
            current["status"] = "completed"
            write_json(manifest_path, manifest)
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
        write_json(manifest_path, manifest)
        try:
            summary_path = save_summary(manifest, output_dir)
            print(f"Saved {summary_path}", flush=True)
        except Exception as exc:
            # Summary errors must not erase child results or the original failure.
            manifest["summary_error"] = f"{type(exc).__name__}: {exc}"
            if exit_code == 0:
                exit_code = 1
                manifest.update(status="error", complete=False)
            write_json(manifest_path, manifest)
            print(f"Summary failed: {manifest['summary_error']}", file=sys.stderr)
    print(f"Saved {manifest_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
