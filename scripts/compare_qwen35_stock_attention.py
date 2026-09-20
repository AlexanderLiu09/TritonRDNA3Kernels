"""Compare automatic stock SDPA against saved stock logits and caches.

Run in a fresh process with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 to
compare experimental attention against the existing default-environment capture.
Only this environment difference is permitted. No attention backend is forced.
Exit zero means complete, finite diagnostics, not a numerical tolerance pass.
"""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import warnings

import torch

import verify_qwen35 as verifier
from trkernels.utils import bench_utils


FLAG = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"


def check_environment(current, reference):
    """Keep all reference checks; permit only the explicit experimental opt-in."""
    checked = deepcopy(current)
    before = reference["environment"].get(FLAG)
    after = current["environment"].get(FLAG)
    changes = {}
    if before in (None, "0") and after == "1":
        checked["environment"][FLAG] = before
        changes[FLAG] = {"reference": before, "candidate": after}
    verifier.check_environment(checked, reference)
    return changes


class ObservedForward:
    """Explicit callable around the unmodified model, used by the replay loop.

    Profile only the forward, releasing profiler events after each call. No
    monkeypatches, backend overrides, or changes to model state handling.
    """

    def __init__(self, model, dispatch):
        self.model = model
        self.dispatch = dispatch

    def __call__(self, **kwargs):
        row = {
            "phase": "prefill" if kwargs["past_key_values"] is None else "decode",
            "input_tokens": kwargs["input_ids"].shape[1],
            "context_tokens": kwargs["attention_mask"].shape[1],
        }
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            output = self.model(**kwargs)
            torch.cuda.synchronize()
        row["attention_aten_ops"] = {
            e.key: e.count for e in prof.key_averages()
            if "scaled_dot_product" in e.key or "flash_attention" in e.key
        }
        self.dispatch.append(row)
        print("Attention dispatch:", row, flush=True)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.reference_dir.resolve()):
        parser.error("Write reports outside the reference directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new destination without changing any existing reference/report.
    with args.output.open("x"):
        pass
    report = verifier.diagnostic_report()
    report.update(candidate_model="installed_stock_hf", candidate_attention="sdpa_automatic",
                  attention_override=None, attention_dispatch=[],
                  experiment_sha256=bench_utils.file_hash(__file__))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            manifest = verifier.read_reference(args.reference_dir)
            model_path = Path(manifest["environment"]["model_path"])
            current = bench_utils.environment(model_path)
            report.update(environment=current, reference_environment=manifest["environment"],
                          reference_dir=str(args.reference_dir.resolve()), cases=manifest["cases"],
                          reference_backends=manifest["backends"])
            report["allowed_environment_changes"] = check_environment(current, manifest["environment"])
            if manifest["backends"] != bench_utils.STOCK_BACKENDS:
                raise ValueError("Reference must use stock convolution and DeltaNet backends")
            model = verifier.load_stock_model(model_path)
            report.update(stock_bindings=bench_utils.stock_bindings(model),
                          candidate_backends=bench_utils.STOCK_BACKENDS, weight_check_passed=True)
            if list(model.config.layer_types) != manifest["layer_types"]:
                raise ValueError("Candidate layer types differ from reference")
            observed = ObservedForward(model, report["attention_dispatch"])
            verifier.compare_run(observed, manifest, args.reference_dir, "cuda:0", report, args.output)
        except Exception as exc:
            report.update(valid=False, status="error", error=f"{type(exc).__name__}: {exc}")
            print(report["error"], file=sys.stderr)
        finally:
            report["warnings"] = [
                {"category": w.category.__name__, "message": str(w.message)} for w in captured
            ]
            bench_utils.write_json(args.output, report)
    print(report["status"], report["kl_summary"]["by_phase"], flush=True)
    print(f"Saved {args.output}", flush=True)
    return verifier.diagnostic_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
