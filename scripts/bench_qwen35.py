#!/usr/bin/env python
"""Stock or vendored Qwen3.5 fixed-token replay with warmup and measured trials.
Unprofiled teacher-forced forwards, not generation or serving throughput.
Set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL before launching Python.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time
import statistics

import torch

from trkernels.models.model_path import resolve_model_path
from trkernels.models.qwen35 import loading
from trkernels.utils import bench_utils
from trkernels.utils import benchmark_reports as reports


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number

def non_neg_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be positive or zero")
    return number

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["stock", "vendored"], default="stock")
    parser.add_argument("--decode-conv", choices=["causal_conv1d", "fla", "trkernels"], default=None,
                        help="Vendored only; default: causal_conv1d")
    parser.add_argument("--decode-delta", choices=["fla", "trkernels"], default=None,
                        help="Vendored only; default: fla")
    parser.add_argument("--model-path", help="Local checkpoint; otherwise TRKERNELS_QWEN35_MODEL_PATH")
    parser.add_argument("--prompt-lengths", type=positive_int, nargs='+', default=[128],
                        help="Prefill prompt lengths (default: 128)")
    parser.add_argument("--decode-steps", type=positive_int, default=128)
    parser.add_argument("--warmup-trials", type=non_neg_int, default=2)
    parser.add_argument("--trials", type=positive_int, default=5)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.model == "stock" and (args.decode_conv is not None or args.decode_delta is not None):
        parser.error("Backend overrides require --model vendored; omit them for stock")
    return args


def check_vendored_backends(model, expected):
    """Check layer attributes, not executed kernel dispatch. Called before timing."""
    configured = {}
    for index, layer in enumerate(model.model.layers):
        linear = getattr(layer, "linear_attn", None)
        if linear is None:
            continue
        actual = {seam: getattr(linear, f"{seam}_backend", None) for seam in expected}
        if actual != expected:
            raise RuntimeError(f"Vendored layer {index} backend settings {actual}, expected {expected}")
        configured[str(index)] = actual
    if not configured:
        raise RuntimeError("Expected vendored linear-attention layers; none found")
    return configured


def source_hashes(repo, model_name, backends):
    """Hash local implementation files without importing custom GPU kernels."""
    paths = [Path(__file__), Path(loading.__file__), Path(bench_utils.__file__), Path(reports.__file__)]
    if model_name == "vendored":
        paths.extend(Path(loading.__file__).with_name(name)
                     for name in ("modeling_qwen3_5.py", "adapters.py"))
        kernel_dir = repo / "src/trkernels/kernels/deltanet"
        if backends["decode_conv"] == "trkernels":
            paths.append(kernel_dir / "delta_net_fused_conv.py")
        if backends["decode_delta"] == "trkernels":
            paths.append(kernel_dir / "delta_net_recurrent.py")
    return {str(path.resolve().relative_to(repo)): bench_utils.file_hash(path) for path in paths}


def prepare_inputs(case, device):
    """Allocate all input IDs and absolute positions before starting the timer.

    Batch 1 has no padding. None avoids internal all-ones-mask checks. Each
    decode input is one token; the growing prefix lives in the model's cache.
    """
    prompt_length = len(case["prompt_ids"])
    prompt = {
        "input_ids": torch.tensor([case["prompt_ids"]], dtype=torch.long, device=device),
        "position_ids": torch.arange(prompt_length, device=device)[None, :],
        "attention_mask": None,
    }
    decode = [
        {"input_ids": torch.tensor([[token]], dtype=torch.long, device=device),
         "position_ids": torch.tensor([[prompt_length + step]], dtype=torch.long, device=device),
         "attention_mask": None}
        for step, token in enumerate(case["continuation_ids"])
    ]
    return prompt, decode


def run_trial(model, prompt, decode):
    """Time prefill and replay separately, carrying one mutable cache forward.

    Every invocation starts fresh. Synchronization brackets each whole phase;
    no CPU wait, validation, or logging is inserted between decode calls.
    """
    if not decode:
        raise ValueError("At least one decode call is required")

    with torch.inference_mode():
        # None creates a new cache, including convolution and GDN state.
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model(**prompt, past_key_values=None, use_cache=True,
                       logits_to_keep=1, return_dict=True)
        torch.cuda.synchronize()
        prefill_seconds = time.perf_counter() - start
        cache = output.past_key_values
        del output

        torch.cuda.synchronize()
        start = time.perf_counter()
        for step_inputs in decode:
            output = model(**step_inputs, past_key_values=cache, use_cache=True,
                           logits_to_keep=1, return_dict=True)
            cache = output.past_key_values
            # Keep only the most recent logits, never a history of GPU outputs.
            logits = output.logits
            del output
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - start

        # These checks may synchronize; they must remain outside both timers.
        expected_length = prompt["input_ids"].shape[1] + len(decode)
        actual_length = int(cache.get_seq_length())
        if actual_length != expected_length:
            raise ValueError(f"Cache length {actual_length}, expected {expected_length}")
        expected_shape = (1, 1, model.config.vocab_size)
        if tuple(logits.shape) != expected_shape:
            raise ValueError(f"Final logits shape {tuple(logits.shape)}, expected {expected_shape}")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("Nonfinite final logits")

    return {
        "prompt_tokens": prompt["input_ids"].shape[1],
        "decode_calls": len(decode),
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "prefill_ms": 1000 * prefill_seconds,
        "decode_ms_per_token": 1000 * decode_seconds / len(decode),
        "decode_tokens_per_second": len(decode) / decode_seconds,
        "final_cache_length": actual_length,
        "final_logits_shape": list(logits.shape),
        "final_logits_dtype": str(logits.dtype),
        "final_logits_finite": True,
    }


def main(argv=None):
    args = parse_args(argv)
    backends = dict(bench_utils.STOCK_BACKENDS)
    if args.model == "vendored":
        backends.update(decode_conv=args.decode_conv or "causal_conv1d",
                        decode_delta=args.decode_delta or "fla")
    smoke_test = args.warmup_trials == 0
    for path in (args.output, reports.inputs_path(args.output)):
        if path.exists():
            raise FileExistsError(f"Output file already exists: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x"):
        pass
    report = {
        "report_version": 3, "status": "running", "complete": False,
        **reports.timestamp_fields(reports.pacific_now()),
        "measurement": "fixed_token_replay", "model": args.model,
        "smoke_test": smoke_test, "warmup_trials": args.warmup_trials,
        "measured_trials": args.trials, "backends": backends,
        "backend_evidence": "configuration_only",
        "notice": ("No warmup: first-use compilation/initialization may be included; smoke timing only."
                   if smoke_test else "Warmups excluded; fixed-token replay, not generation or serving throughput."),
        "attention_selection": "automatic", "attention_mask": None,
        "dispatch_profiled": False, "cases": [],
    }
    try:
        from transformers import AutoTokenizer

        model_path = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
        repo = Path(__file__).resolve().parents[1]
        report.update(
            environment=bench_utils.environment(model_path),
            git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            git_status=subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True),
            source_sha256=source_hashes(repo, args.model, backends),
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        cases = bench_utils.make_cases(tokenizer, args.prompt_lengths, args.decode_steps)
        report.update(inputs=reports.write_inputs(args.output, cases),
                      tokenizer_class=type(tokenizer).__name__,
                      chat_template_applied=False, add_special_tokens=False)
        bench_utils.write_json(args.output, report)
        print(f"Loading {args.model} model; automatic SDPA selection", flush=True)
        if args.model == "stock":
            model = loading.load_stock_model(model_path)
            report["stock_bindings"] = bench_utils.stock_bindings(model)
        else:
            model = loading.load_vendored_model(model_path, backends)
            report["vendored_layer_backends"] = check_vendored_backends(model, backends)
        report.update(weight_check_passed=True,
                      model_class=f"{type(model).__module__}.{type(model).__qualname__}")
        print("Backend settings (not profiled dispatch):", backends, flush=True)

        for case in cases:
            case_result = {
                "name": case["name"], "prompt_tokens": len(case["prompt_ids"]),
                "decode_calls": len(case["continuation_ids"]),
                "warmup_trials": [],
                "measured_trials": [],
                "summary": None,
            }
            report["cases"].append(case_result)
            prompt, decode = prepare_inputs(case, "cuda:0")
            bench_utils.write_json(args.output, report)
            print("Experimental AOTriton:", report["environment"]["environment"].get(
                "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), flush=True)
            label = "SMOKE TEST" if smoke_test else "WARMED BENCHMARK"
            print(f"{label} ({args.model}): {len(case['prompt_ids'])} prompt tokens, "
                  f"{len(decode)} decode calls; {args.warmup_trials} warmups, {args.trials} measured trials",
                  flush=True)


            for _ in range(args.warmup_trials):
                case_result["warmup_trials"].append(run_trial(model, prompt, decode))
                bench_utils.write_json(args.output, report)

            for _ in range(args.trials):
                case_result["measured_trials"].append(run_trial(model, prompt, decode))
                bench_utils.write_json(args.output, report)

                # report["trials"][f"run_{i}"] = trial
                # print(f"Prefill {trial['prefill_ms']:.3f} ms; decode {trial['decode_seconds']:.6f} s; "
                #     f"{trial['decode_ms_per_token']:.3f} ms/token; "
                #     f"{trial['decode_tokens_per_second']:.3f} tokens/s", flush=True)

            summary = {}
            prefill_seconds = [trial["prefill_seconds"] for trial in case_result["measured_trials"]]
            decode_seconds = [trial["decode_seconds"] for trial in case_result["measured_trials"]]

            prefill_median = statistics.median(prefill_seconds)
            decode_median = statistics.median(decode_seconds)
            prefill_range = max(prefill_seconds) - min(prefill_seconds)
            decode_range = max(decode_seconds) - min(decode_seconds)

            summary["num_measured_trials"] = len(prefill_seconds)
            summary["prefill"] = {"median_duration_s": prefill_median,
                                  "median_duration_ms": prefill_median * 1000,
                                  "max_ms": 1000 * max(prefill_seconds),
                                  "min_ms": 1000 * min(prefill_seconds),
                                  "range_ms": prefill_range * 1000
            }
            summary["decode"] = {"median_duration_s": decode_median,
                                  "median_duration_ms": decode_median * 1000,
                                  "max_ms": 1000 * max(decode_seconds),
                                  "min_ms": 1000 * min(decode_seconds),
                                  "range_ms": decode_range * 1000,
                                  "ms/tok": 1000 * decode_median / args.decode_steps,
                                  "tok/s": args.decode_steps / decode_median
            }
            case_result["summary"] = summary
            bench_utils.write_json(args.output, report)

            print(f"============= Summary for case {case["name"]} ===============")
            print(f"Prefill: {(prefill_median * 1000):.3f} ms")
            print(f"Decode: {(decode_median * 1000):.3f} ms")
            print(f"tok/s: {summary['decode']['tok/s']:.3f}")
            print(f"ms/tok: {summary['decode']['ms/tok']:.3f} ms")

        report.update(status="completed", complete=True)

    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    finally:
        bench_utils.write_json(args.output, report)
    print(f"Saved {args.output}", flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
