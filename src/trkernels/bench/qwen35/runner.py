"""Model loading, parity checks, and timing for the vendored Qwen3.5 model."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Any

from .adapters import DEFAULT_BACKENDS, resolve_backends, set_backends


REPO_ROOT = Path(__file__).resolve().parents[4]
AUDIT_ENV_PATH = REPO_ROOT / "results" / "Qwen35_HF_test" / "env.json"

# The transformers release the vendored modeling file was copied from. A different
# installed version still runs, but the helper imports and cache API the vendored
# file leans on are 5.x-era surfaces, so the environment capture flags a mismatch.
VENDORED_TRANSFORMERS = "5.14.1"

PROMPT = (
    "The city library reopened after three years of renovation, and the reading rooms "
    "were full within a week. The architects kept the old stone facade but replaced "
    "the interior with light wood shelving and tall windows. Visitors mostly praised "
    "the change, though some missed the narrow corridors and the smell of the old "
    "archive in the basement."
)

BF16_REL_TOL = 1e-2
FP32_STATE_REL_TOL = 1e-4


class HarnessError(RuntimeError):
    pass


def resolve_model_path(model_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve an explicit path or the pinned audit snapshot without downloading."""

    if model_path is None:
        try:
            audit = json.loads(AUDIT_ENV_PATH.read_text())
            model_path = audit["model"]["snapshot_path"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise HarnessError(
                f"could not read a pinned snapshot from {AUDIT_ENV_PATH}; pass --model-path"
            ) from exc
    resolved = Path(model_path).expanduser().resolve()
    if not resolved.is_dir():
        raise HarnessError(f"local model snapshot does not exist: {resolved}")
    if not (resolved / "config.json").is_file():
        raise HarnessError(f"local model path has no config.json: {resolved}")
    return resolved


def _verify_loaded_weights(model: Any, model_path: Path) -> None:
    """Fail loudly if the language_model key remap did not populate the model.

    The vendored class is custom code to transformers, which therefore skips its
    built-in qwen3_5_text PrefixChange conversion; without the key_mapping passed
    in _load_model every parameter would silently keep its random initialization.
    """

    import torch
    from safetensors import safe_open

    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise HarnessError("lm_head is not tied to embed_tokens; weight loading is suspect")

    checkpoint_key = "model.language_model.layers.0.linear_attn.A_log"
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    shard = index["weight_map"][checkpoint_key]
    with safe_open(str(model_path / shard), framework="pt", device="cpu") as handle:
        reference = handle.get_tensor(checkpoint_key)
    loaded = model.model.layers[0].linear_attn.A_log.detach().cpu()
    if not torch.equal(loaded, reference.to(loaded.dtype)):
        raise HarnessError(
            "model.model.layers[0].linear_attn.A_log does not match the checkpoint; "
            "the model.language_model key remap did not apply"
        )


def _load_model(model_path: Path):
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from .modeling_qwen3_5 import Qwen3_5ForCausalLM

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        raise HarnessError("HSA_OVERRIDE_GFX_VERSION is set; refusing a non-native target")
    if not torch.cuda.is_available():
        raise HarnessError("Qwen3.5 harness requires the configured ROCm device")

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_path,
        config=config.get_text_config(),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        # The checkpoint stores text weights under model.language_model.*; transformers
        # skips its built-in rename for custom-code classes, so supply it explicitly.
        key_mapping={r"^model\.language_model\.": "model."},
    )
    _verify_loaded_weights(model, model_path)
    model.to("cuda:0")
    model.eval()
    return model, tokenizer


def _input_ids(tokenizer: Any):
    return tokenizer(PROMPT, return_tensors="pt").input_ids.to("cuda:0")


def _environment(model_path: Path, model: Any) -> dict[str, Any]:
    import torch
    import transformers
    import triton

    from . import modeling_qwen3_5

    try:
        import fla

        fla_environment = {
            "version": getattr(fla, "__version__", None),
            "file": getattr(fla, "__file__", None),
        }
    except ImportError:
        fla_environment = {"version": None, "file": None}

    revision = model_path.name if len(model_path.name) == 40 else None
    return {
        "captured_at": datetime.now().astimezone().isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "vendored_from_transformers": VENDORED_TRANSFORMERS,
        "vendored_version_mismatch": transformers.__version__ != VENDORED_TRANSFORMERS,
        "transformers_modeling_file": modeling_qwen3_5.__file__,
        "fla": fla_environment,
        "device": torch.cuda.get_device_name(0),
        "architecture": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
        "model_path": str(model_path),
        "model_revision": revision,
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "dtype": "bfloat16",
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
        "HSA_OVERRIDE_GFX_VERSION": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
    }


def _workload(ids: Any, decode_steps: int, warmup_steps: int = 0, rounds: int = 1) -> dict[str, Any]:
    return {
        "prompt": PROMPT,
        "prompt_tokens": int(ids.shape[1]),
        "batch_size": int(ids.shape[0]),
        "seed": 0,
        "greedy": True,
        "use_cache": True,
        "logits_to_keep": 1,
        "decode_steps": decode_steps,
        "warmup_steps": warmup_steps,
        "rounds": rounds,
    }


def _cache_summary(cache: Any, layer_types: list[str]) -> dict[str, Any]:
    linear = []
    attention = []
    for index, layer_type in enumerate(layer_types):
        layer = cache.layers[index]
        if layer_type == "linear_attention":
            conv = layer.conv_states[0]
            recurrent = layer.recurrent_states[0]
            linear.append(
                {
                    "layer_index": index,
                    "conv_shape": list(conv.shape),
                    "conv_dtype": str(conv.dtype),
                    "recurrent_shape": list(recurrent.shape),
                    "recurrent_dtype": str(recurrent.dtype),
                    "has_previous_state": bool(layer.has_previous_state[0]),
                }
            )
        else:
            attention.append(
                {
                    "layer_index": index,
                    "cache_class": f"{type(layer).__module__}.{type(layer).__name__}",
                }
            )
    return {
        "cache_class": f"{type(cache).__module__}.{type(cache).__name__}",
        "linear_attention": linear,
        "full_attention": attention,
    }


def _snapshot_linear_cache(cache: Any, layer_types: list[str]) -> dict[int, tuple[Any, Any]]:
    snapshot = {}
    for index, layer_type in enumerate(layer_types):
        if layer_type == "linear_attention":
            layer = cache.layers[index]
            snapshot[index] = (
                layer.conv_states[0].detach().cpu().clone(),
                layer.recurrent_states[0].detach().cpu().clone(),
            )
    return snapshot


def _relative_error(candidate: Any, reference: Any) -> float:
    import torch

    candidate = candidate.detach().float().cpu()
    reference = reference.detach().float().cpu()
    denominator = torch.linalg.vector_norm(reference)
    numerator = torch.linalg.vector_norm(candidate - reference)
    if float(denominator) == 0.0:
        return float(numerator)
    return float(numerator / denominator)


def _compare_cache(
    candidate_cache: Any,
    reference: dict[int, tuple[Any, Any]],
) -> dict[str, Any]:
    import torch

    layers = []
    for index, (reference_conv, reference_recurrent) in reference.items():
        layer = candidate_cache.layers[index]
        candidate_conv = layer.conv_states[0].detach().cpu()
        candidate_recurrent = layer.recurrent_states[0].detach().cpu()
        conv_equal = bool(torch.equal(candidate_conv, reference_conv))
        convolution_error = _relative_error(candidate_conv, reference_conv)
        recurrent_error = _relative_error(candidate_recurrent, reference_recurrent)
        layers.append(
            {
                "layer_index": index,
                "convolution_bitwise_equal": conv_equal,
                "convolution_relative_frobenius_error": convolution_error,
                "convolution_pass": convolution_error < BF16_REL_TOL,
                "recurrent_relative_frobenius_error": recurrent_error,
                "recurrent_pass": recurrent_error < BF16_REL_TOL,
            }
        )
    return {
        "convolution_all_bitwise_equal": all(x["convolution_bitwise_equal"] for x in layers),
        "convolution_all_within_tolerance": all(x["convolution_pass"] for x in layers),
        "recurrent_all_within_tolerance": all(x["recurrent_pass"] for x in layers),
        "propagated_cache_relative_tolerance": BF16_REL_TOL,
        "same_normalization_recurrent_state_tolerance": FP32_STATE_REL_TOL,
        "tolerance_basis": (
            "Full-model caches receive propagated bf16 activation differences and use the bf16 "
            "relative tolerance. Recurrent implementations receiving identically normalized Q/K "
            "are tested separately at the fp32 tolerance."
        ),
        "layers": layers,
    }


def run_smoke(
    backends: dict[str, str] | None = None,
    *,
    model_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run one prefill and one greedy decode step under the requested backends."""

    import torch

    applied = resolve_backends(**(backends or {}))
    resolved_path = resolve_model_path(model_path)
    model, tokenizer = _load_model(resolved_path)
    set_backends(model, **applied)
    ids = _input_ids(tokenizer)
    with torch.inference_mode():
        output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        next_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        output = model(
            input_ids=next_ids,
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(output.logits).all())
    if not finite:
        raise HarnessError("smoke run produced non-finite logits")
    layer_types = list(model.config.layer_types)
    result = {
        "schema_version": 2,
        "mode": "smoke",
        "backends": applied,
        "environment": _environment(resolved_path, model),
        "workload": _workload(ids, decode_steps=1),
        "smoke": {
            "finite_logits": finite,
            "decode_token_id": int(output.logits[:, -1, :].argmax(dim=-1)[0]),
        },
        "cache": _cache_summary(output.past_key_values, layer_types),
        "correctness": None,
        "timing": None,
    }
    del model
    return result


def run_parity(
    backends: dict[str, str] | None = None,
    *,
    model_path: str | os.PathLike[str] | None = None,
    decode_steps: int = 2,
) -> dict[str, Any]:
    """Compare stock and candidate backends while replaying reference tokens."""

    import torch

    if decode_steps < 1:
        raise ValueError("decode_steps must be at least 1")
    candidate = resolve_backends(**(backends or {}))
    reference = dict(DEFAULT_BACKENDS)
    resolved_path = resolve_model_path(model_path)
    model, tokenizer = _load_model(resolved_path)
    ids = _input_ids(tokenizer)
    layer_types = list(model.config.layer_types)

    set_backends(model, **reference)
    reference_tokens: list[int] = []
    with torch.inference_mode():
        reference_prefill = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        reference_cache = reference_prefill.past_key_values
        reference_prefill_logits = reference_prefill.logits[:, -1, :].detach().cpu().clone()
        next_reference_ids = reference_prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    set_backends(model, **candidate)
    step_results = []
    candidate_tokens = []
    with torch.inference_mode():
        candidate_prefill = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        candidate_cache = candidate_prefill.past_key_values
        prefill_error = _relative_error(
            candidate_prefill.logits[:, -1, :], reference_prefill_logits
        )
        for step in range(decode_steps):
            # Keep both caches live and compare immediately. This avoids retaining
            # roughly 50 MB of recurrent-state snapshots for every requested step.
            set_backends(model, **reference)
            reference_output = model(
                input_ids=next_reference_ids,
                past_key_values=reference_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            reference_cache = reference_output.past_key_values
            reference_logits = reference_output.logits[:, -1, :]
            reference_cache_snapshot = _snapshot_linear_cache(reference_cache, layer_types)
            reference_next_ids = reference_logits.argmax(dim=-1, keepdim=True)
            reference_token = int(reference_next_ids[0, 0])
            reference_tokens.append(reference_token)

            set_backends(model, **candidate)
            candidate_output = model(
                input_ids=next_reference_ids,
                past_key_values=candidate_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            candidate_cache = candidate_output.past_key_values
            logits = candidate_output.logits[:, -1, :]
            token = int(logits.argmax(dim=-1)[0])
            candidate_tokens.append(token)
            error = _relative_error(logits, reference_logits)
            cache_comparison = _compare_cache(candidate_cache, reference_cache_snapshot)
            step_results.append(
                {
                    "step": step,
                    "input_token_id": int(next_reference_ids[0, 0]),
                    "reference_token_id": reference_token,
                    "candidate_token_id": token,
                    "token_match": token == reference_token,
                    "logits_relative_frobenius_error": error,
                    "logits_pass": error < BF16_REL_TOL,
                    "cache": cache_comparison,
                }
            )
            next_reference_ids = reference_next_ids
        torch.cuda.synchronize()

    cache_comparison = step_results[-1]["cache"]
    tokens_match = candidate_tokens == reference_tokens
    logits_pass = prefill_error < BF16_REL_TOL and all(x["logits_pass"] for x in step_results)
    all_convolution_caches_pass = all(
        step["cache"]["convolution_all_within_tolerance"] for step in step_results
    )
    all_recurrent_caches_pass = all(
        step["cache"]["recurrent_all_within_tolerance"] for step in step_results
    )
    passed = (
        tokens_match
        and logits_pass
        and all_convolution_caches_pass
        and all_recurrent_caches_pass
    )
    result = {
        "schema_version": 2,
        "mode": "parity",
        "backends": {
            "reference": reference,
            "candidate": candidate,
        },
        "environment": _environment(resolved_path, model),
        "workload": _workload(ids, decode_steps=decode_steps),
        "correctness": {
            "passed": passed,
            "logits_relative_tolerance": BF16_REL_TOL,
            "prefill_logits_relative_frobenius_error": prefill_error,
            "prefill_logits_pass": prefill_error < BF16_REL_TOL,
            "reference_generated_token_ids": reference_tokens,
            "candidate_generated_token_ids": candidate_tokens,
            "generated_tokens_match": tokens_match,
            "steps": step_results,
            "cache": {
                **cache_comparison,
                "all_steps_convolution_within_tolerance": all_convolution_caches_pass,
                "all_steps_recurrent_within_tolerance": all_recurrent_caches_pass,
            },
        },
        "cache": _cache_summary(candidate_cache, layer_types),
        "timing": None,
    }
    del model
    return result


def run_benchmark(
    backends: dict[str, str] | None = None,
    *,
    model_path: str | os.PathLike[str] | None = None,
    decode_steps: int = 64,
    warmup_steps: int = 8,
    rounds: int = 3,
) -> dict[str, Any]:
    """Measure separate prefill and steady-state decode times using HIP events."""

    import torch

    if decode_steps < 1:
        raise ValueError("decode_steps must be at least 1")
    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    applied = resolve_backends(**(backends or {}))
    resolved_path = resolve_model_path(model_path)
    model, tokenizer = _load_model(resolved_path)
    set_backends(model, **applied)
    ids = _input_ids(tokenizer)

    # Compile and populate library caches before any recorded round.
    with torch.inference_mode():
        warm = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        warm_cache = warm.past_key_values
        next_ids = warm.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(warmup_steps + 1):
            warm = model(
                input_ids=next_ids,
                past_key_values=warm_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            warm_cache = warm.past_key_values
            next_ids = warm.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
    del warm, warm_cache

    round_results = []
    with torch.inference_mode():
        for round_index in range(rounds):
            torch.cuda.synchronize()
            prefill_start = torch.cuda.Event(enable_timing=True)
            prefill_end = torch.cuda.Event(enable_timing=True)
            prefill_wall_start = time.perf_counter()
            prefill_start.record()
            prefill = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            prefill_end.record()
            torch.cuda.synchronize()
            prefill_wall_ms = (time.perf_counter() - prefill_wall_start) * 1000.0
            prefill_hip_ms = float(prefill_start.elapsed_time(prefill_end))

            cache = prefill.past_key_values
            next_ids = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(warmup_steps):
                output = model(
                    input_ids=next_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
                next_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            wall_start = time.perf_counter()
            start_event.record()
            for _ in range(decode_steps):
                output = model(
                    input_ids=next_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
                next_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            end_event.record()
            torch.cuda.synchronize()
            decode_wall_ms = (time.perf_counter() - wall_start) * 1000.0
            decode_hip_ms = float(start_event.elapsed_time(end_event))
            round_results.append(
                {
                    "round": round_index,
                    "prefill_hip_ms": prefill_hip_ms,
                    "prefill_wall_ms": prefill_wall_ms,
                    "decode_total_hip_ms": decode_hip_ms,
                    "decode_total_wall_ms": decode_wall_ms,
                    "decode_per_token_hip_ms": decode_hip_ms / decode_steps,
                    "decode_per_token_wall_ms": decode_wall_ms / decode_steps,
                }
            )

    def median(field: str) -> float:
        return float(statistics.median(row[field] for row in round_results))

    result = {
        "schema_version": 2,
        "mode": "benchmark",
        "backends": applied,
        "environment": _environment(resolved_path, model),
        "workload": _workload(ids, decode_steps, warmup_steps, rounds),
        "correctness": None,
        "timing": {
            "clock": "torch.cuda.Event (HIP) and synchronized wall clock",
            "aggregation": "median across rounds",
            "prefill_hip_ms_median": median("prefill_hip_ms"),
            "prefill_wall_ms_median": median("prefill_wall_ms"),
            "decode_per_token_hip_ms_median": median("decode_per_token_hip_ms"),
            "decode_per_token_wall_ms_median": median("decode_per_token_wall_ms"),
            "rounds": round_results,
        },
    }
    del model
    return result


def write_result(result: dict[str, Any], output: str | os.PathLike[str]) -> Path:
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return path.resolve()


__all__ = [
    "BF16_REL_TOL",
    "FP32_STATE_REL_TOL",
    "HarnessError",
    "PROMPT",
    "VENDORED_TRANSFORMERS",
    "resolve_model_path",
    "run_benchmark",
    "run_parity",
    "run_smoke",
    "write_result",
]
