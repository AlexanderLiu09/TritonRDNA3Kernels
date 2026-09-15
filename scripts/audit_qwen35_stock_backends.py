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

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as stock

from trkernels.models.model_path import resolve_model_path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/qwen35_stock_backend_audit.json"


def describe(fn):
    return {
        "callable": f"{fn.__module__}.{fn.__name__}",
        "file": inspect.getsourcefile(inspect.unwrap(fn)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        help="Local checkpoint directory; defaults to TRKERNELS_QWEN35_MODEL_PATH",
    )
    args = parser.parse_args()
    snapshot = resolve_model_path(args.model_path, env_var="TRKERNELS_QWEN35_MODEL_PATH")
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU access is required")
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    # Use HF's installed text-only class and automatic checkpoint key conversion.
    # In particular, do not pass attn_implementation or change SDPA backend flags.
    model = stock.Qwen3_5ForCausalLM.from_pretrained(
        snapshot, config=config, dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda:0").eval()
    print("Loaded stock checkpoint", flush=True)

    # Verify the text weights really came from the multimodal checkpoint.
    from safetensors import safe_open
    key = "model.language_model.layers.0.linear_attn.A_log"
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    with safe_open(str(snapshot / index["weight_map"][key]), framework="pt") as handle:
        expected = handle.get_tensor(key)
    assert torch.equal(model.model.layers[0].linear_attn.A_log.detach().cpu(), expected)

    bindings = {}
    for i, layer in enumerate(model.model.layers):
        if hasattr(layer, "linear_attn"):
            bindings[str(i)] = {
                attr: describe(getattr(layer.linear_attn, attr)) for attr in (
                    "causal_conv1d_fn", "causal_conv1d_update",
                    "chunk_gated_delta_rule", "recurrent_gated_delta_rule",
                ) if getattr(layer.linear_attn, attr) is not None
            }

    prompt = (
        "The city library reopened after three years of renovation, and the reading rooms "
        "were full within a week. The architects kept the old stone facade but replaced "
        "the interior with light wood shelving and tall windows. Visitors mostly praised "
        "the change, though some missed the narrow corridors and the smell of the old "
        "archive in the basement."
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    names = {
        "causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule", "torch_causal_conv1d_update",
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
        "sdpa_attention_forward", "eager_attention_forward",
    }
    phases = {}
    cache = None
    with torch.inference_mode():
        for phase in ("prefill", "decode_1", "decode_2"):
            calls = Counter()

            def observe(frame, event, arg):
                if event == "call" and frame.f_code.co_name in names:
                    calls[f"{frame.f_globals.get('__name__')}.{frame.f_code.co_name}"] += 1

            print(f"Tracing {phase}", flush=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                sys.setprofile(observe)
                try:
                    result = model(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                finally:
                    sys.setprofile(None)
            assert torch.isfinite(result.logits).all().item()
            phases[phase] = {
                "python_calls": dict(calls),
                "attention_aten_ops": {
                    e.key: e.count for e in prof.key_averages()
                    if "scaled_dot_product" in e.key or "flash_attention" in e.key
                },
                "logits_finite": True,
            }
            cache = result.past_key_values
            token = result.logits[:, -1].argmax(-1, keepdim=True)
            inputs = {"input_ids": token, "attention_mask": torch.cat([
                inputs["attention_mask"], torch.ones_like(token)
            ], dim=1)}

    props = torch.cuda.get_device_properties(0)
    report = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "triton", "transformers", "flash-linear-attention", "causal-conv1d"
        )},
        "torch_hip": torch.version.hip,
        "gpu": props.name, "arch": props.gcnArchName,
        "environment": {k: os.environ.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
            "TORCH_ROCM_FA_PREFER_CK", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
            "PYTORCH_ROCM_ARCH",
        )},
        "snapshot": str(snapshot),
        "stock_file": stock.__file__,
        "stock_sha256": hashlib.sha256(Path(stock.__file__).read_bytes()).hexdigest(),
        "model_class": type(model).__module__ + "." + type(model).__name__,
        "dtype": str(model.dtype),
        "batch_size": 1,
        "prompt": prompt,
        "prefill_tokens": len(tokenizer.encode(prompt)),
        "attention_override": None,
        "resolved_attention": model.config._attn_implementation,
        "sdpa_flags": {name: getattr(torch.backends.cuda, name)() for name in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
        )},
        "rocm_fa_preference": str(torch.backends.cuda.preferred_rocm_fa_library()),
        "fast_path_available": bool(stock.is_fast_path_available),
        "weight_check_passed": True,
        "layer_bindings": bindings,
        "phases": phases,
        "scope": "Text-only stock HF, BF16, batch 1, one unpadded prompt and two decode steps; no timing claims.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "resolved_attention", "rocm_fa_preference", "prefill_tokens", "phases"
    )}, indent=2))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
