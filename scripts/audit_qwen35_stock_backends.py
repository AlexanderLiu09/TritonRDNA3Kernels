"""Observe installed HF dispatch on the local Qwen3.5 checkpoint, without patching.

This is a dispatch audit, not a benchmark: Python tracing and the CPU profiler
record calls for one prefill and two cached decode steps. No backend is forced.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import warnings

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as stock

from trkernels.models.model_path import resolve_model_path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/qwen35_stock_backend_audit.json"
PROMPT = (
    "The city library reopened after three years of renovation, and the reading rooms "
    "were full within a week. The architects kept the old stone facade but replaced "
    "the interior with light wood shelving and tall windows. Visitors mostly praised "
    "the change, though some missed the narrow corridors and the smell of the old "
    "archive in the basement."
)


def describe(fn):
    return {
        "callable": f"{fn.__module__}.{fn.__name__}",
        "file": inspect.getsourcefile(inspect.unwrap(fn)),
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help="Local checkpoint directory; defaults to TRKERNELS_QWEN35_MODEL_PATH",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT, help="New JSON report; never overwritten")
    parser.add_argument("--prompt-length", type=positive_int, help="Exact prefill token count")
    return parser.parse_args(argv)


def make_token_ids(tokenizer, prompt_length=None):
    """Preserve the original prompt by default; append two fixed continuation tokens."""
    text = PROMPT
    tokens = tokenizer.encode(text)
    length = len(tokens) if prompt_length is None else prompt_length
    while len(tokens) < length + 2:
        text += " " + PROMPT
        tokens = tokenizer.encode(text)
    return tokens[:length], tokens[length:length + 2]


def run_audit(args, report):
    snapshot = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
    report["snapshot"] = str(snapshot)
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU access is required")
    props = torch.cuda.get_device_properties(0)
    report.update(gpu=props.name, arch=props.gcnArchName)
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    prompt_ids, continuation_ids = make_token_ids(tokenizer, args.prompt_length)
    report.update(prompt=PROMPT, prompt_ids=prompt_ids, continuation_ids=continuation_ids,
                  prefill_tokens=len(prompt_ids), requested_prompt_length=args.prompt_length)
    # Use HF's installed text-only class and automatic checkpoint key conversion.
    # In particular, do not pass attn_implementation or change SDPA backend flags.
    model = stock.Qwen3_5ForCausalLM.from_pretrained(
        snapshot, config=config, dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda:0").eval()
    report.update(model_class=type(model).__module__ + "." + type(model).__name__,
                  resolved_attention=model.config._attn_implementation, dtype=str(model.dtype))
    print("Loaded stock checkpoint", flush=True)

    # Verify the text weights really came from the multimodal checkpoint.
    from safetensors import safe_open
    key = "model.language_model.layers.0.linear_attn.A_log"
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    with safe_open(str(snapshot / index["weight_map"][key]), framework="pt") as handle:
        expected = handle.get_tensor(key)
    assert torch.equal(model.model.layers[0].linear_attn.A_log.detach().cpu(), expected)
    report["weight_check_passed"] = True

    bindings = {}
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "linear_attn"):
            bindings[str(i)] = {
                attr: describe(getattr(layer.linear_attn, attr)) for attr in (
                    "causal_conv1d_fn", "causal_conv1d_update",
                    "chunk_gated_delta_rule", "recurrent_gated_delta_rule",
                ) if getattr(layer.linear_attn, attr) is not None
            }

    report["layer_bindings"] = bindings
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    names = {
        "causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule", "torch_causal_conv1d_update",
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
        "sdpa_attention_forward", "eager_attention_forward",
    }
    phases = report["phases"]
    cache = None
    with torch.inference_mode():
        for step, phase in enumerate(("prefill", "decode_1", "decode_2")):
            report["active_phase"] = phase
            calls = Counter()
            row = {"status": "running", "input_tokens": inputs["input_ids"].shape[1],
                   "context_tokens": inputs["attention_mask"].shape[1], "logits_finite": None}
            phases[phase] = row

            def observe(frame, event, arg):
                if event == "call" and frame.f_code.co_name in names:
                    calls[f"{frame.f_globals.get('__name__')}.{frame.f_code.co_name}"] += 1

            print(f"Tracing {phase}", flush=True)
            prof = None
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    previous_profile = sys.getprofile()
                    sys.setprofile(observe)
                    try:
                        result = model(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
                        torch.cuda.synchronize()
                    finally:
                        sys.setprofile(previous_profile)
                row["logits_finite"] = bool(torch.isfinite(result.logits).all().item())
                if not row["logits_finite"]:
                    raise RuntimeError("Non-finite logits")
                row["status"] = "completed"
            except Exception as exc:
                row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                row["python_calls"] = dict(calls)
                try:
                    row["attention_aten_ops"] = {
                        e.key: e.count for e in prof.key_averages()
                        if "scaled_dot_product" in e.key or "flash_attention" in e.key
                    } if prof is not None else {}
                except Exception as exc:
                    row["profiling_error"] = f"{type(exc).__name__}: {exc}"
                    if row["status"] != "error":
                        raise
                print(json.dumps({phase: row}), flush=True)
            cache = result.past_key_values
            if step < 2:
                token = torch.tensor([[continuation_ids[step]]], dtype=torch.long, device="cuda:0")
                inputs = {"input_ids": token, "attention_mask": torch.cat([
                    inputs["attention_mask"], torch.ones_like(token)
                ], dim=1)}
    report.update(status="completed", active_phase=None)


def initial_report():
    return {
        "status": "running", "phases": {}, "active_phase": None,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "triton", "transformers", "flash-linear-attention", "causal-conv1d"
        )},
        "torch_hip": torch.version.hip,
        "environment": {k: os.environ.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
            "TORCH_ROCM_FA_PREFER_CK", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
            "PYTORCH_ROCM_ARCH",
        )},
        "stock_file": stock.__file__,
        "stock_sha256": hashlib.sha256(Path(stock.__file__).read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dtype": str(torch.bfloat16),
        "batch_size": 1,
        "attention_override": None,
        "sdpa_flags": {name: getattr(torch.backends.cuda, name)() for name in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
        )},
        "rocm_fa_preference": str(torch.backends.cuda.preferred_rocm_fa_library()),
        "fast_path_available": bool(stock.is_fast_path_available),
        "weight_check_passed": False,
        "scope": "Text-only stock HF, BF16, batch 1, one unpadded prompt and two decode steps; no timing claims.",
    }


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation checks overwrite protection before loading the checkpoint.
    with args.output.open("x") as output:
        report = {"status": "running", "phases": {}, "active_phase": None}
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                report.update(initial_report())
                run_audit(args, report)
            except Exception as exc:
                report.update(status="error", error=f"{type(exc).__name__}: {exc}")
                print(report["error"], file=sys.stderr, flush=True)
            finally:
                report["warnings"] = [
                    {"category": w.category.__name__, "message": str(w.message),
                     "filename": w.filename, "lineno": w.lineno}
                    for w in captured
                ]
                output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for warning in report["warnings"]:
            print(f"{warning['category']}: {warning['message']}", file=sys.stderr)
    print(f"Saved {args.output}", flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
