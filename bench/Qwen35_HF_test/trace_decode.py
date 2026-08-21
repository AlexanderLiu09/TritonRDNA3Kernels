#!/usr/bin/env python
"""Manual decode loop for the Part 1 kernel audit (E1 resolution snapshots + E2 census).

Contract (QWEN35_HF_KERNEL_AUDIT.md section 5, adapted to transformers 5.14.1):
fixed hardcoded prompt of about 64 tokens, batch 1, greedy argmax kept on the GPU,
single prefill forward with use_cache=True, then exactly --decode-steps single-token
cached forwards. logits_to_keep=1 on every forward so the lm_head sequence is
homogeneous. No attention_mask (batch 1, no padding). No cache_position (this model
family has none in transformers v5). No .item() or other device syncs inside the loop;
one torch.cuda.synchronize() after the loop.

Run protocol (see the audit report):
  1. untraced warm-up:  trace_decode.py --decode-steps 24 --e1-json ...e1_warmup.json
     (warms MIOpen find-db and the Triton JIT/autotune disk caches so the two traced
     runs contain no cross-run-asymmetric one-time work)
  2. rocprofv3 --kernel-trace --memory-copy-trace --stats --output-format csv \
       -d results/Qwen35_HF_test/raw/run8 -- python ... --decode-steps 8
  3. same with --decode-steps 24 into raw/run24

Anchor arithmetic for parse_trace.py: the argmax after prefill plus one argmax per
decode step gives decode_steps + 1 anchor events and decode_steps inter-anchor periods.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "Qwen35_HF_test"

# 64-token-scale fixed prompt (exact token count is measured and recorded).
PROMPT = (
    "The city library reopened after three years of renovation, and the reading rooms "
    "were full within a week. The architects kept the old stone facade but replaced "
    "the interior with light wood shelving and tall windows. Visitors mostly praised "
    "the change, though some missed the narrow corridors and the smell of the old "
    "archive in the basement."
)

GLOBAL_SYMBOLS = [
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "FusedRMSNormGated",
    "is_fast_path_available",
    "torch_causal_conv1d_update",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
]

GDN_ATTRS = [
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
]


def describe(obj):
    if obj is None:
        return {"repr": "None"}
    return {
        "repr": repr(obj),
        "module": getattr(obj, "__module__", None),
        "qualname": getattr(obj, "__qualname__", None),
    }


def triton_cache_state():
    cache_dir = os.environ.get(
        "TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache")
    )
    p = Path(cache_dir)
    autotune_files = sorted(str(f) for f in p.rglob("*autotune*")) if p.exists() else []
    n_entries = sum(1 for _ in p.iterdir()) if p.exists() else 0
    return {
        "cache_dir": cache_dir,
        "exists": p.exists(),
        "n_top_level_entries": n_entries,
        "n_autotune_files": len(autotune_files),
        "autotune_files": autotune_files,
    }


def snapshot_bindings(model):
    import transformers.models.qwen3_5.modeling_qwen3_5 as m
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    snap = {"module_globals": {}, "gdn_layer": {}, "attention": {}, "class_evidence": {}}
    for name in GLOBAL_SYMBOLS:
        snap["module_globals"][name] = describe(getattr(m, name, "<absent>"))

    layers = model.model.layers
    layer_types = list(model.config.layer_types)
    gdn_idx = layer_types.index("linear_attention")
    attn_idx = layer_types.index("full_attention")

    gdn = layers[gdn_idx].linear_attn
    snap["gdn_layer"]["layer_idx"] = gdn_idx
    for attr in GDN_ATTRS:
        snap["gdn_layer"][attr] = describe(getattr(gdn, attr, "<absent>"))
    snap["gdn_layer"]["norm_class"] = f"{type(gdn.norm).__module__}.{type(gdn.norm).__name__}"
    snap["gdn_layer"]["conv1d_class"] = f"{type(gdn.conv1d).__module__}.{type(gdn.conv1d).__name__}"

    snap["attention"]["layer_idx"] = attn_idx
    snap["attention"]["self_attn_class"] = type(layers[attn_idx].self_attn).__name__
    snap["attention"]["_attn_implementation"] = model.config._attn_implementation
    try:
        sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
        snap["attention"]["sdpa_interface"] = describe(sdpa_fn)
    except Exception as e:  # noqa: BLE001 - evidence capture, record rather than die
        snap["attention"]["sdpa_interface"] = {"error": repr(e)}

    cls = m.Qwen3_5GatedDeltaNet
    snap["class_evidence"]["forward_qualname"] = cls.forward.__qualname__
    snap["class_evidence"]["forward_module"] = cls.forward.__module__
    snap["class_evidence"]["kernel_layer_name"] = getattr(cls, "kernel_layer_name", None)
    snap["class_evidence"]["is_fast_path_available"] = bool(m.is_fast_path_available)
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-steps", type=int, required=True)
    ap.add_argument("--e1-json", default=None)
    ap.add_argument(
        "--model-path",
        default=None,
        help="local snapshot path; default: read from env.json",
    )
    args = ap.parse_args()

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        sys.exit("HSA_OVERRIDE_GFX_VERSION is set; aborting per audit rules.")

    e1_path = Path(
        args.e1_json or RESULTS_DIR / f"e1_run{args.decode_steps}.json"
    )
    model_path = args.model_path
    if model_path is None:
        env = json.loads((RESULTS_DIR / "env.json").read_text())
        model_path = env["model"]["snapshot_path"]

    # Capture transformers warnings (the misleading "fast path" warning is evidence).
    captured_warnings = []

    class _Collector(logging.Handler):
        def emit(self, record):
            captured_warnings.append(record.getMessage())

    logging.getLogger("transformers").addHandler(_Collector())

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = {
        "decode_steps": args.decode_steps,
        "model_path": model_path,
        "seed": 0,
        "env": {
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
        },
        "triton_cache_before": triton_cache_state(),
    }

    free_b, total_b = torch.cuda.mem_get_info(0)
    meta["vram_before_load_gb"] = {"free": free_b / 1e9, "total": total_b / 1e9}
    if free_b < 9.5e9:
        meta["vram_warning"] = (
            f"free VRAM {free_b / 1e9:.2f} GB is below the 9.5 GB guard; "
            "risk of OOM per audit stop condition 9.4"
        )
        print(meta["vram_warning"], file=sys.stderr)

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.to("cuda:0")
    model.eval()

    meta["model_class"] = type(model).__name__
    meta["attn_implementation"] = model.config._attn_implementation
    meta["layer_types"] = list(model.config.layer_types)
    free_a, _ = torch.cuda.mem_get_info(0)
    meta["vram_after_load_gb"] = {"free": free_a / 1e9}

    before = snapshot_bindings(model)

    ids = tok(PROMPT, return_tensors="pt").input_ids.to("cuda:0")
    meta["prompt_token_count"] = int(ids.shape[1])

    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        next_ids = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_ids]
        for _ in range(args.decode_steps):
            out = model(
                input_ids=next_ids,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_ids = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_ids)
        torch.cuda.synchronize()

    after = snapshot_bindings(model)

    gen_ids = [int(t) for t in torch.cat(generated, dim=1)[0].cpu()]
    meta["generated_ids"] = gen_ids
    meta["generated_text"] = tok.decode(gen_ids)
    meta["cache_class"] = type(past).__name__
    try:
        meta["cache_layer_classes"] = [type(l).__name__ for l in past.layers]
    except AttributeError:
        meta["cache_layer_classes"] = None
    meta["triton_cache_after"] = triton_cache_state()

    result = {
        "meta": meta,
        "e1_before_prefill": before,
        "e1_after_decode": after,
        "e1_snapshots_equal": before == after,
        "transformers_warnings": captured_warnings,
    }
    e1_path.parent.mkdir(parents=True, exist_ok=True)
    e1_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {e1_path}")
    print(f"prompt tokens: {meta['prompt_token_count']}")
    print(f"snapshots equal: {result['e1_snapshots_equal']}")
    print(f"generated: {meta['generated_text']!r}")


if __name__ == "__main__":
    main()
