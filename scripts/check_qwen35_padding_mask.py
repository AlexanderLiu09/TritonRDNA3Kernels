#!/usr/bin/env python
"""Untimed stock-only check: all-ones versus omitted padding masks.

Run separately from benchmarking. Each path starts with a fresh cache and
profiles prefill plus two teacher-forced decode calls at lengths 128 and 2048.
Exit zero requires exact logits/cache equality and identical attention dispatch.
This narrow equivalence check is not a general numerical acceptance threshold.
"""

import argparse
from pathlib import Path
import sys

import torch

import bench_qwen35 as bench
import verify_qwen35 as verifier
from trkernels.utils import bench_utils
from trkernels.models.model_path import resolve_model_path
from trkernels.models.qwen35 import loading


def capture_steps(model, case, with_mask):
    prompt, decode = bench.prepare_inputs(case, "cuda:0")
    cache = None
    consumed = 0
    snapshots = []
    with torch.inference_mode():
        for step, inputs in enumerate([prompt, *decode]):
            consumed += inputs["input_ids"].shape[1]
            if with_mask:
                inputs["attention_mask"] = torch.ones((1, consumed), dtype=torch.long, device="cuda:0")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                output = model(**inputs, past_key_values=cache, use_cache=True,
                               logits_to_keep=1, return_dict=True)
                torch.cuda.synchronize()
            attention_ops = {e.key: e.count for e in prof.key_averages()
                             if "scaled_dot_product" in e.key or "flash_attention" in e.key}
            value = verifier.snapshot(output, model.config.layer_types, step, consumed)
            # Cache objects are mutated by the next forward. Preserve values on
            # CPU now; no live GPU views may serve as the saved reference.
            value["tensors"] = {name: tensor.detach().cpu().clone()
                                for name, tensor in value["tensors"].items()}
            value["attention_aten_ops"] = attention_ops
            snapshots.append(value)
            cache = output.past_key_values
            del output
    return snapshots


def compare_steps(reference, candidate):
    rows = []
    for ref, actual in zip(reference, candidate, strict=True):
        if ref["layers"] != actual["layers"] or ref["consumed_tokens"] != actual["consumed_tokens"]:
            raise ValueError("Cache metadata differs")
        if ref["tensors"].keys() != actual["tensors"].keys():
            raise ValueError("Cache tensor names differ")
        tensors = []
        for name, expected in ref["tensors"].items():
            tensor = actual["tensors"][name]
            metrics = verifier.compare_cache_tensor(tensor, expected)
            if name == "logits" and metrics["valid"]:
                metrics.update(verifier.compare_logits(tensor[0, 0], expected[0, 0]))
            tensors.append({"name": name, **metrics})
        dispatch_equal = (bool(ref["attention_aten_ops"])
                          and ref["attention_aten_ops"] == actual["attention_aten_ops"])
        rows.append({
            "step": ref["step"], "context_tokens": ref["consumed_tokens"],
            "reference_attention_aten_ops": ref["attention_aten_ops"],
            "candidate_attention_aten_ops": actual["attention_aten_ops"],
            "dispatch_equal": dispatch_equal, "tensors": tensors,
            "passed": dispatch_equal and all(t["valid"] and t.get("exact_equal", False) for t in tensors),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x"):
        pass
    report = {"status": "running", "complete": False, "passed": False, "cases": [],
              "reference_mask": "all_ones", "candidate_mask": None,
              "attention_selection": "automatic", "timing_claim": False}
    try:
        from transformers import AutoTokenizer

        model_path = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
        report.update(environment=bench_utils.environment(model_path),
                      diagnostic_sha256=bench_utils.file_hash(__file__),
                      bench_utils_sha256=bench_utils.file_hash(bench_utils.__file__),
                      runner_sha256=bench_utils.file_hash(bench.__file__),
                      loading_sha256=bench_utils.file_hash(loading.__file__))
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = loading.load_stock_model(model_path)
        report.update(stock_bindings=bench_utils.stock_bindings(model), weight_check_passed=True)
        for case in bench_utils.make_cases(tokenizer, [128, 2048], 2):
            print(f"Checking {case['name']}: prefill and two decode steps", flush=True)
            reference = capture_steps(model, case, with_mask=True)
            candidate = capture_steps(model, case, with_mask=False)
            rows = compare_steps(reference, candidate)
            passed = all(row["passed"] for row in rows)
            report["cases"].append({**case, "steps": rows, "passed": passed})
            bench_utils.write_json(args.output, report)
            del reference, candidate
            print(f"{case['name']}: exact equality and matching dispatch = {passed}", flush=True)
            if not passed:
                raise ValueError("Mask omission changed outputs or dispatch; inspect diagnostics")
        report.update(status="completed", complete=True, passed=True)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    finally:
        bench_utils.write_json(args.output, report)
    print(f"Saved {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
