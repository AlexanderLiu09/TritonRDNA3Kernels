#!/usr/bin/env python
"""Capture stock HF once, then compare fixed-token candidate runs against it.

Examples (run from the repository with ~/venvs/trkernels/bin/python):
    scripts/verify_qwen35.py --self-test
    scripts/verify_qwen35.py capture --reference-dir results/qwen35_reference
    scripts/verify_qwen35.py compare --reference-dir results/qwen35_reference

Capture and compare load one full model onto GPU 0. Self-test uses CPU only.
There is no sampling, generation loop, monkeypatching, profiling, or timing.
The existing stock audit establishes SDPA math; capture preserves HF dispatch
and records its settings without claiming to re-observe the selected kernel.
Comparison reports KL(stock || candidate) in nats and cache differences as
diagnostics, without numerical acceptance thresholds. Exit 0 means the run
completed with valid shapes/dtypes and finite values, not numerical equality.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F


STOCK_BACKENDS = {
    "prefill_conv": "causal_conv1d", "decode_conv": "causal_conv1d",
    "prefill_delta": "fla", "decode_delta": "fla",
}
PROMPT_LENGTHS = [1, 3, 4, 17, 65, 256]
PROSE = (
    "The city library reopened after three years of renovation, and the reading rooms "
    "were full within a week. The architects kept the old stone facade but replaced "
    "the interior with light wood shelving and tall windows. Visitors mostly praised "
    "the change, though some missed the narrow corridors and the smell of the old "
    "archive in the basement. A librarian explained how the collection was arranged. "
    "Books about local history stood beside maps, photographs, and handwritten letters. "
    "At a nearby table, a student compared two accounts of the same journey and wrote "
    "down the details on which they disagreed. Outside, the rain stopped, and people "
    "began arriving for an evening discussion about the town and its future. "
)
ENV_KEYS = (
    "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
    "TORCH_ROCM_FA_PREFER_CK", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
    "PYTORCH_ROCM_ARCH",
)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(model_path):
    """Compatibility fields, captured before candidate attention flags change."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as stock

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        raise RuntimeError("Unset HSA_OVERRIDE_GFX_VERSION; this verifier targets native RDNA3")
    if not torch.cuda.is_available():
        raise RuntimeError("Capture/compare require GPU access; --self-test is CPU-only")
    index_path = model_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shards = {}
    for name in sorted(set(index["weight_map"].values())):
        stat = (model_path / name).stat()
        shards[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    props = torch.cuda.get_device_properties(0)
    return {
        "model_path": str(model_path),
        "config_sha256": file_hash(model_path / "config.json"),
        "checkpoint_index_sha256": file_hash(index_path), "checkpoint_shards": shards,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "triton", "transformers", "flash-linear-attention", "causal-conv1d",
        )},
        "torch_hip": torch.version.hip, "stock_sha256": file_hash(stock.__file__),
        "gpu": props.name, "architecture": getattr(props, "gcnArchName", None),
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
        "sdpa_flags": {name: getattr(torch.backends.cuda, name)() for name in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
        )},
        "rocm_fa_preference": str(torch.backends.cuda.preferred_rocm_fa_library()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "dtype": "torch.bfloat16", "batch_size": 1,
    }


def check_loaded_weights(model, model_path, loading_info):
    """Catch failed text-prefix remapping before executing the model."""
    from safetensors import safe_open

    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading_info.get(field):
            raise RuntimeError(f"Checkpoint loading {field}: {loading_info[field]}")
    # Vision and multi-token-prediction weights are intentionally unused by the
    # text-only class. Unconsumed language-model weights indicate a bad remap.
    unexpected = [key for key in loading_info.get("unexpected_keys", [])
                  if not key.startswith(("model.visual.", "visual.", "mtp.", "model.mtp."))]
    if unexpected:
        raise RuntimeError(f"Unexpected text checkpoint keys: {unexpected[:10]}")
    key = "model.language_model.layers.0.linear_attn.A_log"
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    with safe_open(str(model_path / index["weight_map"][key]), framework="pt", device="cpu") as handle:
        expected = handle.get_tensor(key)
    actual = model.model.layers[0].linear_attn.A_log.detach().cpu()
    if not torch.equal(actual, expected.to(actual.dtype)):
        raise RuntimeError("Loaded A_log does not match checkpoint")
    if model.config.tie_word_embeddings:
        if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
            raise RuntimeError("Expected tied embedding/lm_head weights")


def check_environment(current, reference):
    mismatch = [key for key in reference if current.get(key) != reference[key]]
    if mismatch:
        raise ValueError(f"Reference environment differs in {mismatch}; recapture or restore the environment")


def load_stock_model(model_path):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True).get_text_config()
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16,
        local_files_only=True, output_loading_info=True,
    )
    check_loaded_weights(model, model_path, info)
    return model.to("cuda:0").eval()


def load_modified_model(model_path, backends):
    from transformers import AutoConfig
    from trkernels.models.qwen35.adapters import set_backends
    from trkernels.models.qwen35.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True).get_text_config()
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        key_mapping={r"^model\.language_model\.": "model."},
        local_files_only=True, output_loading_info=True,
    )
    check_loaded_weights(model, model_path, info)
    set_backends(model, **backends)
    return model.to("cuda:0").eval()


def stock_bindings(model):
    expected = {
        "causal_conv1d_fn": ("causal_conv1d", "causal_conv1d_fn"),
        "causal_conv1d_update": ("causal_conv1d", "causal_conv1d_update"),
        "chunk_gated_delta_rule": ("fla", "chunk_gated_delta_rule"),
        "recurrent_gated_delta_rule": ("fla", "fused_recurrent_gated_delta_rule"),
    }
    bindings = {}
    for i, layer in enumerate(model.model.layers):
        if not hasattr(layer, "linear_attn"):
            continue
        bindings[str(i)] = {}
        for attr, (module_prefix, name) in expected.items():
            fn = getattr(layer.linear_attn, attr, None)
            if (fn is None or not fn.__module__.startswith(module_prefix + ".")
                    or fn.__name__ != name):
                raise RuntimeError(f"Stock layer {i} {attr} differs from audited Baseline A")
            bindings[str(i)][attr] = f"{fn.__module__}.{fn.__name__}"
    if not bindings or model.config._attn_implementation != "sdpa":
        raise RuntimeError("Expected stock linear-attention layers and SDPA; rerun the stock audit")
    return bindings


def make_cases(tokenizer, prompt_lengths, decode_steps):
    """Repeat a fixed passage as necessary, then save exact token slices."""
    required = max(prompt_lengths) + decode_steps
    text = PROSE
    tokens = tokenizer.encode(text, add_special_tokens=False)
    while len(tokens) < required:
        text += PROSE
        tokens = tokenizer.encode(text, add_special_tokens=False)
    return [{"name": f"prompt_{length}", "prompt_ids": tokens[:length],
             "continuation_ids": tokens[length:length + decode_steps]}
            for length in prompt_lengths]


def run_steps(model, case, device):
    """Yield before the next mutation. The caller must save/compare immediately."""
    chunks = [case["prompt_ids"]] + [[token] for token in case["continuation_ids"]]
    cache = None
    consumed = 0
    with torch.inference_mode():
        for step, tokens in enumerate(chunks):
            ids = torch.tensor([tokens], dtype=torch.long, device=device)
            positions = torch.arange(consumed, consumed + len(tokens), device=device)[None, :]
            consumed += len(tokens)
            output = model(
                input_ids=ids, attention_mask=torch.ones((1, consumed), dtype=torch.long, device=device),
                position_ids=positions, past_key_values=cache, use_cache=True,
                logits_to_keep=0 if step == 0 else 1, return_dict=True,
            )
            yield step, consumed, output
            # Let snapshot validate the output structure before reading the
            # cache for the next forward, including a missing cache attribute.
            cache = output.past_key_values
            del output


def snapshot(output, layer_types, step, consumed):
    """Collect live tensor references, suitable for immediate save or comparison."""
    cache = output.past_key_values
    if len(cache.layers) != len(layer_types):
        raise ValueError("Cache layer count differs from model config")
    tensors = {}
    layers = []
    for i, kind in enumerate(layer_types):
        layer = cache.layers[i]
        prefix = f"layer_{i:02d}"
        row = {"index": i, "type": kind}
        if kind == "linear_attention":
            tensors[f"{prefix}.conv"] = layer.conv_states[0]
            tensors[f"{prefix}.recurrent"] = layer.recurrent_states[0]
            row.update(conv_initialized=bool(layer.is_conv_states_initialized[0]),
                       recurrent_initialized=bool(layer.is_recurrent_states_initialized[0]),
                       has_previous_state=bool(layer.has_previous_state[0]))
        elif kind == "full_attention":
            tensors[f"{prefix}.key"] = layer.keys
            tensors[f"{prefix}.value"] = layer.values
            row["length"] = int(layer.get_seq_length())
        else:
            raise ValueError(f"Unsupported layer type: {kind}")
        layers.append(row)
    tensors["logits"] = output.logits
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            raise ValueError(f"Missing or empty {name}")
    if int(cache.get_seq_length()) != consumed:
        raise ValueError("Cache sequence length differs from consumed token count")
    return {"step": step, "consumed_tokens": consumed, "layers": layers, "tensors": tensors}


def save_snapshot(value, path):
    """Save synchronously; only compact views retaining excess backing storage."""
    tensors = {}
    for name, tensor in value["tensors"].items():
        tensor = tensor.detach()
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Nonfinite reference tensor: {name}")
        if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
            tensor = tensor.clone(memory_format=torch.contiguous_format)
        tensors[name] = tensor
    torch.save({**value, "tensors": tensors}, path)


def validate_tensor_pair(candidate, reference):
    """Validate structure and finiteness, independently of numerical distance."""
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        return {"valid": False, "error": "shape/dtype mismatch",
                "reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape),
                "reference_dtype": str(reference.dtype), "candidate_dtype": str(candidate.dtype)}
    candidate = candidate.detach().cpu()
    reference = reference.detach().cpu()
    if candidate.numel() == 0 or not bool(torch.isfinite(candidate).all() & torch.isfinite(reference).all()):
        return {"valid": False, "error": "empty or nonfinite tensor"}
    return {"valid": True}


def compare_cache_tensor(candidate, reference):
    """Cache differences are diagnostics; these tensors are not distributions."""
    validity = validate_tensor_pair(candidate, reference)
    if not validity["valid"]:
        return validity
    candidate = candidate.detach().cpu()
    reference = reference.detach().cpu()
    a, b = candidate.double(), reference.double()
    difference = a - b
    error_norm = float(torch.linalg.vector_norm(difference))
    ref_norm = float(torch.linalg.vector_norm(b))
    max_abs = float(difference.abs().max())
    relative_l2 = error_norm / max(ref_norm, 1e-12)
    if not math.isfinite(max_abs) or not math.isfinite(relative_l2):
        return {"valid": False, "measurement_error": True, "error": "Nonfinite cache diagnostic"}
    return {"valid": True, "exact_equal": bool(torch.equal(candidate, reference)),
            "max_abs_error": max_abs, "relative_l2_error": relative_l2}


def checked_kl(value):
    """Only tiny negative roundoff is clamped; do not hide measurement errors."""
    if not math.isfinite(value) or value < -1e-12:
        raise ArithmeticError(f"Invalid measured KL: {value}")
    return max(value, 0.0)


def compare_logits(candidate, reference):
    """KL(stock || candidate), summing the complete vocabulary at one position."""
    validity = validate_tensor_pair(candidate, reference)
    if not validity["valid"]:
        return validity
    if candidate.ndim != 1:
        return {"valid": False, "error": "Expected one vocabulary vector"}
    candidate = candidate.detach().cpu()
    reference = reference.detach().cpu()
    reference_log_probs = F.log_softmax(reference.double(), dim=-1)
    candidate_log_probs = F.log_softmax(candidate.double(), dim=-1)
    kl = F.kl_div(
        input=candidate_log_probs,
        target=reference_log_probs,
        log_target=True,
        reduction="none",
    ).sum(dim=-1)
    try:
        kl_nats = checked_kl(float(kl))
    except ArithmeticError as exc:
        return {"valid": False, "measurement_error": True, "error": str(exc)}
    reference_argmax, candidate_argmax = int(reference.argmax()), int(candidate.argmax())
    return {"valid": True, "kl_nats": kl_nats, "exact_equal": bool(torch.equal(candidate, reference)),
            "reference_argmax": reference_argmax, "candidate_argmax": candidate_argmax,
            "argmax_equal": reference_argmax == candidate_argmax}


def compare_snapshot(candidate, reference):
    """Cache tensors are ordered by layer; logits are checked per token position."""
    rows = []
    for field in ("step", "consumed_tokens", "layers"):
        if candidate[field] != reference[field]:
            return {"valid": False, "first_invalid": field,
                    "tensors": [], "error": f"checkpoint metadata mismatch: {field}"}
    if set(candidate["tensors"]) != set(reference["tensors"]):
        return {"valid": False, "first_invalid": "tensor_names",
                "tensors": [], "error": "snapshot tensor names differ"}
    for name, ref in reference["tensors"].items():
        actual = candidate["tensors"][name]
        if name == "logits":
            validity = validate_tensor_pair(actual, ref)
            expected_positions = candidate["consumed_tokens"] if candidate["step"] == 0 else 1
            if validity["valid"] and (actual.ndim != 3 or actual.shape[:2] != (1, expected_positions)):
                validity = {"valid": False, "error": "Expected logits (1, prompt_length, V) or (1, 1, V)"}
            if not validity["valid"]:
                rows.append({"name": name, **validity})
            else:
                for position in range(ref.shape[1]):
                    row = compare_logits(actual[0, position], ref[0, position])
                    rows.append({"name": f"logits.position_{position}", "position": position,
                                 "sequence_position": candidate["consumed_tokens"] - ref.shape[1] + position, **row})
                    if not row["valid"]:
                        break
        else:
            rows.append({"name": name, **compare_cache_tensor(actual, ref)})
        if not rows[-1]["valid"]:
            break
    return {"valid": all(row["valid"] for row in rows),
            "measurement_error": any(row.get("measurement_error", False) for row in rows),
            "first_invalid": next((row["name"] for row in rows if not row["valid"]), None), "tensors": rows}


def summarize_kl(steps):
    """Each position has equal weight within its phase and prompt/phase group."""
    def statistics(entries):
        if not entries:
            return {"positions": 0, "mean_kl_nats": None, "p95_kl_nats": None,
                    "max_kl_nats": None, "max_location": None, "argmax_disagreements": 0}
        values = torch.tensor([row["kl_nats"] for _, row in entries], dtype=torch.float64)
        location, worst = max(entries, key=lambda pair: pair[1]["kl_nats"])
        return {"positions": len(entries), "mean_kl_nats": float(values.mean()),
                "p95_kl_nats": float(torch.quantile(values, 0.95, interpolation="linear")),
                "max_kl_nats": worst["kl_nats"], "max_location": location,
                "argmax_disagreements": sum(not row["argmax_equal"] for _, row in entries)}

    phases = {"prefill": [], "decode": []}
    cases = {}
    for step in steps:
        grouped = cases.setdefault(step["case"], {"prompt_length": step["prompt_length"],
                                                 "prefill": [], "decode": []})
        for row in step["tensors"]:
            if "kl_nats" not in row:
                continue
            location = {"case": step["case"], "phase": step["phase"], "step": step["step"],
                        "position": row["position"], "sequence_position": row["sequence_position"]}
            entry = (location, row)
            phases[step["phase"]].append(entry)
            grouped[step["phase"]].append(entry)
    return {"by_phase": {phase: statistics(entries) for phase, entries in phases.items()},
            "by_prompt": {name: {"prompt_length": group["prompt_length"],
                                 **{phase: statistics(group[phase]) for phase in phases}}
                          for name, group in cases.items()}}


def step_path(root, case, step):
    return root / case["name"] / f"step_{step:04d}.pt"


def capture(args):
    from transformers import AutoTokenizer
    from trkernels.models.model_path import resolve_model_path

    root = args.reference_dir
    if root.exists():
        raise ValueError(f"Reference directory already exists: {root}; choose a new directory")
    model_path = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
    metadata = environment(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    cases = make_cases(tokenizer, args.prompt_lengths, args.decode_steps)
    root.mkdir(parents=True)
    manifest = {"version": 1, "complete": False, "created_utc": datetime.now(timezone.utc).isoformat(),
                "verifier_sha256": file_hash(__file__),
                "environment": metadata, "backends": STOCK_BACKENDS,
                "attention": "sdpa", "math_dispatch_basis": "prior stock audit; not profiled by this script",
                "cases": cases}
    write_json(root / "manifest.json", manifest)
    print("Loading stock HF on GPU 0", flush=True)
    model = load_stock_model(model_path)
    manifest["stock_bindings"] = stock_bindings(model)
    manifest["layer_types"] = list(model.config.layer_types)
    manifest["weight_check_passed"] = True
    write_json(root / "manifest.json", manifest)
    for case in cases:
        (root / case["name"]).mkdir()
        for step, consumed, output in run_steps(model, case, "cuda:0"):
            value = snapshot(output, manifest["layer_types"], step, consumed)
            save_snapshot(value, step_path(root, case, step))
            print(f"Saved {case['name']} {'prefill' if step == 0 else f'decode {step}'}", flush=True)
            del value, output
    manifest["complete"] = True
    write_json(root / "manifest.json", manifest)
    print(f"Reference complete: {root}")
    return 0


def read_reference(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("version") != 1 or not manifest.get("complete"):
        raise ValueError("Reference is incomplete or has an unsupported version")
    if not manifest.get("cases") or not manifest.get("layer_types"):
        raise ValueError("Reference has no cases or layers")
    for case in manifest["cases"]:
        if not case["prompt_ids"] or not case["continuation_ids"]:
            raise ValueError("Reference contains an empty prompt or continuation")
        for step in range(len(case["continuation_ids"]) + 1):
            if not step_path(root, case, step).is_file():
                raise ValueError(f"Missing reference snapshot: {case['name']} step {step}")
    return manifest


def compare_run(model, manifest, root, device, report, report_path=None):
    """Replay any compatible model. This also permits stock/stock diagnostics."""
    for case in manifest["cases"]:
        report["active_checkpoint"] = {"case": case["name"], "step": 0}
        for step, consumed, output in run_steps(model, case, device):
            report["active_checkpoint"] = {"case": case["name"], "step": step}
            try:
                actual = snapshot(output, manifest["layer_types"], step, consumed)
            except (ValueError, AttributeError, KeyError, IndexError, TypeError) as exc:
                comparison = {"valid": False, "first_invalid": "cache_structure",
                              "tensors": [], "error": str(exc)}
            else:
                reference = torch.load(step_path(root, case, step), map_location="cpu", weights_only=True)
                comparison = compare_snapshot(actual, reference)
                del actual, reference
            row = {"case": case["name"], "step": step, "phase": "prefill" if step == 0 else "decode",
                   "prompt_length": len(case["prompt_ids"]), "consumed_tokens": consumed, **comparison}
            report["steps"].append(row)
            if not row["valid"]:
                report["valid"] = False
                report["status"] = "error" if row.get("measurement_error") else "invalid"
                report["first_invalid"] = {"case": case["name"], "step": step, "tensor": row["first_invalid"]}
            report["kl_summary"] = summarize_kl(report["steps"])
            if report_path:
                write_json(report_path, report)
            message = "diagnostics recorded" if row["valid"] else report["status"].upper()
            print(f"{case['name']} {row['phase']} {step}: {message}", flush=True)
            del output
            if not row["valid"]:
                return
            # Set before resuming the generator so forward exceptions identify
            # the attempted step, rather than the last successful step.
            report["active_checkpoint"] = {"case": case["name"], "step": step + 1}
    report["complete"] = True
    report["status"] = "completed"
    report.pop("active_checkpoint", None)


def diagnostic_report():
    return {"report_version": 2, "status": "running", "valid": True, "complete": False,
            "steps": [], "first_invalid": None, "verifier_sha256": file_hash(__file__),
            "logit_metric": {"name": "KL", "direction": "stock || candidate", "units": "nats",
                             "temperature": 1, "measurement_dtype": "float64", "device": "cpu"},
            "kl_summary": summarize_kl([])}


def diagnostic_exit_code(report):
    if report["status"] == "completed" and report["complete"] and report["valid"]:
        return 0
    return 2 if report["status"] == "invalid" else 1


def compare(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from trkernels.models.qwen35.adapters import resolve_backends
    from trkernels.models.model_path import resolve_model_path
    from trkernels.models.qwen35 import adapters, modeling_qwen3_5

    report = diagnostic_report()
    try:
        manifest = read_reference(args.reference_dir)
        model_path = resolve_model_path(
            args.model_path if args.model_path is not None else manifest["environment"]["model_path"]
        )
        current = environment(model_path)
        check_environment(current, manifest["environment"])
        overrides = {key: getattr(args, key) for key in STOCK_BACKENDS if getattr(args, key) is not None}
        backends = resolve_backends(**{**manifest["backends"], **overrides})
        report.update(reference_dir=str(args.reference_dir.resolve()), environment=current,
                      reference_backends=manifest["backends"], candidate_backends=backends,
                      candidate_attention="sdpa_math", candidate_sha256=file_hash(modeling_qwen3_5.__file__),
                      adapters_sha256=file_hash(adapters.__file__), cases=manifest["cases"])
        print("Loading modified model on GPU 0", flush=True)
        model = load_modified_model(model_path, backends)
        if list(model.config.layer_types) != manifest["layer_types"]:
            raise ValueError("Candidate layer types differ from reference")
        report.update(weight_check_passed=True)
        with sdpa_kernel(SDPBackend.MATH):
            compare_run(model, manifest, args.reference_dir, "cuda:0", report, args.output)
    except Exception as exc:
        report.update(valid=False, status="error", error=f"{type(exc).__name__}: {exc}")
        if report.get("first_invalid") is None and "active_checkpoint" in report:
            report["first_invalid"] = {**report["active_checkpoint"], "error": report["error"]}
        write_json(args.output, report)
        raise
    write_json(args.output, report)
    if report["status"] == "completed":
        print(f"COMPLETED: diagnostics recorded in {args.output}")
    else:
        print(f"{report['status'].upper()}: {report['first_invalid']}; report: {args.output}")
    for phase, metrics in report["kl_summary"]["by_phase"].items():
        if metrics["positions"]:
            print(f"{phase}: KL mean={metrics['mean_kl_nats']:.6g}, "
                  f"p95={metrics['p95_kl_nats']:.6g}, max={metrics['max_kl_nats']:.6g} nats; "
                  f"argmax disagreements={metrics['argmax_disagreements']}/{metrics['positions']}")
    return diagnostic_exit_code(report)


def self_test():
    """CPU-only checks; no HF imports, checkpoint loading, or GPU operations."""
    a = torch.tensor([1., 2.])
    identical = compare_logits(a, a.clone())
    assert identical["kl_nats"] == 0 and identical["exact_equal"]
    shifted = compare_logits(a + 8, a)
    assert shifted["valid"] and shifted["kl_nats"] < 1e-12 and not shifted["exact_equal"]
    assert compare_logits(a.flip(0), a)["kl_nats"] > 0
    # An asymmetric example checks direction, explicit formula, and vocabulary
    # summation (a vocabulary mean would be smaller by a factor of two).
    p = torch.tensor([0.8, 0.2], dtype=torch.float64)
    q = torch.tensor([0.5, 0.5], dtype=torch.float64)
    measured = compare_logits(q.log(), p.log())["kl_nats"]
    explicit = float((p * (p.log() - q.log())).sum())
    reverse = compare_logits(p.log(), q.log())["kl_nats"]
    assert math.isclose(measured, explicit, rel_tol=1e-12)
    assert abs(measured - reverse) > 0.01
    assert checked_kl(-1e-12) == checked_kl(-1e-15) == 0
    for value in (-1.01e-12, float("nan"), float("inf")):
        try:
            checked_kl(value)
        except ArithmeticError:
            pass
        else:
            raise AssertionError("Invalid KL accepted")
    assert compare_cache_tensor(a, a.clone())["exact_equal"]
    changed_cache = compare_cache_tensor(a + 1, a)
    assert changed_cache["valid"] and not changed_cache["exact_equal"]
    assert changed_cache["max_abs_error"] == 1
    assert math.isclose(changed_cache["relative_l2_error"], math.sqrt(2 / 5))
    assert compare_cache_tensor(torch.ones(2), torch.zeros(2))["valid"]
    for bad in (a.double(), a[:1], torch.tensor([float("nan"), 0.]), torch.tensor([float("inf"), 0.])):
        assert not compare_logits(bad, a)["valid"]
        assert not compare_cache_tensor(bad, a)["valid"]
    assert not compare_logits(a[:0], a[:0])["valid"]
    assert not compare_cache_tensor(a[:0], a[:0])["valid"]
    assert not compare_logits(a[None], a[None])["valid"]

    def summary_step(case, phase, values):
        return {"case": case, "prompt_length": int(case.removeprefix("prompt_")),
                "phase": phase, "step": int(phase == "decode"),
                "tensors": [{"position": i, "sequence_position": i,
                             "kl_nats": value, "argmax_equal": value == 0}
                            for i, value in enumerate(values)]}

    summary = summarize_kl([summary_step("prompt_1", "prefill", [0.]),
                            summary_step("prompt_3", "prefill", [2., 4., 6.]),
                            summary_step("prompt_3", "decode", [1.])])
    prefill = summary["by_phase"]["prefill"]
    assert prefill["positions"] == 4 and prefill["mean_kl_nats"] == 3
    assert math.isclose(prefill["p95_kl_nats"], 5.7)
    assert prefill["max_kl_nats"] == 6 and prefill["max_location"]["position"] == 2
    assert prefill["max_location"]["case"] == "prompt_3"
    assert prefill["argmax_disagreements"] == 3
    assert summary["by_phase"]["decode"]["mean_kl_nats"] == 1
    assert summary["by_prompt"]["prompt_3"]["prefill"]["mean_kl_nats"] == 4
    assert summary["by_prompt"]["prompt_1"]["decode"]["positions"] == 0
    check_environment({"versions": {"torch": "test"}}, {"versions": {"torch": "test"}})
    try:
        check_environment({"versions": {}}, {"versions": {"torch": "test"}})
    except ValueError:
        pass
    else:
        raise AssertionError("Incompatible environment accepted")

    class FakeModel:
        def __init__(self, prediction):
            self.prediction, self.calls = prediction, []

        def __call__(self, **kw):
            ids = kw["input_ids"]
            cache = kw["past_key_values"]
            start = 0 if cache is None else cache.length
            assert kw["position_ids"].tolist() == [list(range(start, start + ids.shape[1]))]
            assert kw["attention_mask"].shape == (1, start + ids.shape[1])
            assert bool((kw["attention_mask"] == 1).all())
            self.calls.append(ids.tolist())
            if cache is None:
                linear = SimpleNamespace(conv_states={0: torch.zeros(1, 2, 4)},
                    recurrent_states={0: torch.zeros(1, 1, 2, 2)},
                    is_conv_states_initialized={0: True}, is_recurrent_states_initialized={0: True},
                    has_previous_state={0: True})
                attn = SimpleNamespace(keys=torch.empty(1, 1, 0, 2), values=torch.empty(1, 1, 0, 2))
                cache = SimpleNamespace(layers=[linear, attn], length=0)
                cache.get_seq_length = lambda: cache.length
                attn.get_seq_length = lambda: cache.length
            cache.length += ids.shape[1]
            cache.layers[0].conv_states[0].add_(1)
            cache.layers[0].recurrent_states[0].add_(1)
            cache.layers[1].keys = torch.ones(1, 1, cache.length, 2)
            cache.layers[1].values = torch.ones(1, 1, cache.length, 2)
            logits = torch.zeros(1, ids.shape[1], 8)
            logits[..., self.prediction] = 1
            return SimpleNamespace(logits=logits, past_key_values=cache)

    case = {"name": "prompt_3", "prompt_ids": [1, 2, 3], "continuation_ids": [4, 5]}
    layer_types = ["linear_attention", "full_attention"]
    manifest = {"version": 1, "complete": True, "cases": [case], "layer_types": layer_types}
    with tempfile.TemporaryDirectory(prefix="qwen35_verify_") as directory:
        root = Path(directory)
        view = torch.arange(1000.)[100:104]
        save_snapshot({"tensors": {"view": view}}, root / "view.pt")
        saved_view = torch.load(root / "view.pt", weights_only=True, map_location="cpu")["tensors"]["view"]
        assert torch.equal(saved_view, view)
        assert saved_view.untyped_storage().nbytes() == saved_view.numel() * saved_view.element_size()
        (root / case["name"]).mkdir()
        stock = FakeModel(0)
        for step, consumed, output in run_steps(stock, case, "cpu"):
            save_snapshot(snapshot(output, layer_types, step, consumed), step_path(root, case, step))
        write_json(root / "manifest.json", manifest)
        assert read_reference(root) == manifest
        first = torch.load(step_path(root, case, 0), weights_only=True, map_location="cpu")
        assert torch.equal(first["tensors"]["layer_00.conv"], torch.ones(1, 2, 4))
        # Later in-place mutations must not have changed the saved prefill.
        assert first["tensors"]["logits"].shape == (1, 3, 8)
        for prediction in (0, 7):
            candidate = FakeModel(prediction)
            report = diagnostic_report()
            compare_run(candidate, manifest, root, "cpu", report)
            assert candidate.calls == stock.calls == [[[1, 2, 3]], [[4]], [[5]]]
            assert report["complete"] and len(report["steps"]) == 3
            assert report["valid"] and diagnostic_exit_code(report) == 0
            metrics = report["kl_summary"]["by_phase"]["prefill"]
            assert (metrics["mean_kl_nats"] == 0) == (prediction == 0)
            assert metrics["argmax_disagreements"] == (0 if prediction == 0 else 3)
        for name in first["tensors"]:
            altered = {**first, "tensors": {key: value.clone() for key, value in first["tensors"].items()}}
            altered["tensors"][name].add_(2)
            result = compare_snapshot(altered, first)
            assert result["valid"]
            assert any(not row["exact_equal"] for row in result["tensors"])
        bad = {**first, "consumed_tokens": 99}
        assert not compare_snapshot(bad, first)["valid"]
        # An argmax flip between nearly tied logits is diagnostic, not a failure.
        tied = {**first, "tensors": {**first["tensors"], "logits": torch.ones(1, 3, 8)}}
        near = {**tied, "tensors": {**tied["tensors"], "logits": tied["tensors"]["logits"].clone()}}
        near["tensors"]["logits"][..., 7] += 1e-6
        comparison = compare_snapshot(near, tied)
        assert comparison["valid"]
        assert not comparison["tensors"][-1]["argmax_equal"]

        class InvalidModel(FakeModel):
            def __init__(self, fault):
                super().__init__(0)
                self.fault = fault

            def __call__(self, **kw):
                output = super().__call__(**kw)
                if len(self.calls) == 2:
                    cache = output.past_key_values
                    if self.fault == "length":
                        cache.length += 1
                    elif self.fault == "missing_cache":
                        del cache.layers[0].conv_states[0]
                    elif self.fault == "missing_cache_attribute":
                        del output.past_key_values
                    elif self.fault == "empty":
                        output.logits = output.logits[..., :0]
                    elif self.fault == "shape":
                        output.logits = output.logits[..., :4]
                    elif self.fault == "cache_nan":
                        cache.layers[0].conv_states[0].fill_(float("nan"))
                    else:
                        output.logits.fill_(float(self.fault))
                return output

        for fault in ("length", "missing_cache", "missing_cache_attribute", "empty", "shape", "cache_nan", "nan", "inf"):
            candidate = InvalidModel(fault)
            report = diagnostic_report()
            report_path = root / "partial.json"
            compare_run(candidate, manifest, root, "cpu", report, report_path)
            assert not report["valid"] and not report["complete"]
            assert len(candidate.calls) == len(report["steps"]) == 2
            assert report["steps"][0]["valid"] and not report["steps"][1]["valid"]
            assert diagnostic_exit_code(report) == 2
            assert json.loads(report_path.read_text()) == report

        # Force an arithmetic failure to check reporting independently of model
        # invalidity. Real finite BF16 logits should never trigger this path.
        from unittest.mock import patch
        with patch(__name__ + ".checked_kl", side_effect=ArithmeticError("test measurement error")):
            report = diagnostic_report()
            compare_run(FakeModel(0), manifest, root, "cpu", report, report_path)
            assert report["status"] == "error" and diagnostic_exit_code(report) == 1
            assert len(report["steps"]) == 1 and not report["complete"]
            assert json.loads(report_path.read_text()) == report
        manifest["complete"] = False
        write_json(root / "manifest.json", manifest)
        try:
            read_reference(root)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete trace accepted")
    print("CPU self-checks passed; no model loaded or GPU work performed")


def parse_args():
    from trkernels.models.qwen35.adapters import ALLOWED_BACKENDS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only self-checks and exit")
    sub = parser.add_subparsers(dest="command")
    capture_parser = sub.add_parser("capture", help="Run stock HF on GPU and save a reusable reference")
    compare_parser = sub.add_parser("compare", help="Run modified model on GPU against a saved reference")
    for child in (capture_parser, compare_parser):
        child.add_argument("--reference-dir", type=Path, required=True)
        child.add_argument(
            "--model-path", default=None,
            help="Local checkpoint directory; capture defaults to TRKERNELS_QWEN35_MODEL_PATH, "
                 "compare defaults to the reference manifest's model path",
        )
    capture_parser.add_argument("--prompt-lengths", type=int, nargs="+", default=PROMPT_LENGTHS)
    capture_parser.add_argument("--decode-steps", type=int, default=16)
    compare_parser.add_argument("--output", type=Path, default=Path("results/qwen35_matching_kl.json"))
    for seam, choices in ALLOWED_BACKENDS.items():
        compare_parser.add_argument("--" + seam.replace("_", "-"), choices=choices, default=None)
    args = parser.parse_args()
    if args.self_test:
        if args.command:
            parser.error("Use --self-test without capture/compare")
        return args
    if not args.command:
        parser.error("Choose capture, compare, or --self-test")
    if args.command == "capture":
        if args.decode_steps < 1 or any(length < 1 for length in args.prompt_lengths):
            parser.error("Prompt lengths and decode steps must be positive")
        if len(set(args.prompt_lengths)) != len(args.prompt_lengths):
            parser.error("Prompt lengths must be unique")
    else:
        if args.output.resolve().is_relative_to(args.reference_dir.resolve()):
            parser.error("Write reports outside the reference directory")
    return args


def main():
    args = parse_args()
    try:
        if args.self_test:
            self_test()
            return 0
        return capture(args) if args.command == "capture" else compare(args)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
