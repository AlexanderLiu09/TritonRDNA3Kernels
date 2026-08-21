#!/usr/bin/env python
"""Environment capture for the Part 1 kernel audit (QWEN35_HF_KERNEL_AUDIT.md, section 4).

Run with ~/venvs/trkernels/bin/python. Produces results/Qwen35_HF_test/env.json.
Performs the one-time snapshot_download of the model and records the revision.
Does not load the model onto the GPU and launches no kernels.
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FLA_REPO = Path.home() / "projects" / "flash-linear-attention"

# Markers located in the INSTALLED modeling file. The first one is the decorator the
# task brief assumed; recording its zero hits is premise-correction evidence.
MODELING_MARKERS = {
    "spec_assumed_decorator": "use_kernel_func_from_hub_with_fallback",
    "hub_class_decorator": "use_kernel_forward_from_hub",
    "import_guard_conv": "is_causal_conv1d_available",
    "import_guard_fla": "is_flash_linear_attention_available",
    "fast_path_flag": "is_fast_path_available",
    "torch_conv_update_def": "def torch_causal_conv1d_update",
    "torch_chunk_def": "def torch_chunk_gated_delta_rule",
    "torch_recurrent_def": "def torch_recurrent_gated_delta_rule",
    "instance_binding_conv_update": "self.causal_conv1d_update =",
    "instance_binding_recurrent": "self.recurrent_gated_delta_rule =",
    "prefill_conv_fallback": "F.silu(self.conv1d(",
    "decode_fused_call": "use_qk_l2norm_in_kernel",
    "mtp_weight_drop": "_keys_to_ignore_on_load_unexpected",
}

TEXT_CONFIG_FIELDS = [
    "model_type",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "max_position_embeddings",
]


def run_cmd(argv, timeout=60):
    rec = {"cmd": " ".join(argv)}
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        rec["rc"] = p.returncode
        rec["stdout"] = p.stdout
        rec["stderr"] = p.stderr
    except FileNotFoundError:
        rec["rc"] = None
        rec["error"] = "not installed (FileNotFoundError)"
    except subprocess.TimeoutExpired:
        rec["rc"] = None
        rec["error"] = f"timeout after {timeout}s"
    return rec


def capture_versions():
    import torch
    import triton
    import transformers
    import huggingface_hub

    out = {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "cuda_device_name": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "device_count": torch.cuda.device_count(),
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
    }
    try:
        import fla

        out["fla_version"] = getattr(fla, "__version__", None)
        out["fla_file"] = fla.__file__
        out["fla_git_head"] = run_cmd(["git", "-C", str(FLA_REPO), "rev-parse", "HEAD"])["stdout"].strip()
        out["fla_git_describe"] = run_cmd(["git", "-C", str(FLA_REPO), "describe", "--tags", "--always"])["stdout"].strip()
        out["fla_git_dirty"] = bool(run_cmd(["git", "-C", str(FLA_REPO), "status", "--porcelain"])["stdout"].strip())
    except ImportError as e:
        out["fla_error"] = repr(e)
    return out


def capture_importability():
    from transformers.utils.import_utils import (
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
        is_kernels_available,
    )

    return {
        "find_spec": {
            name: importlib.util.find_spec(name) is not None
            for name in ["kernels", "causal_conv1d", "mamba_ssm", "fla"]
        },
        # The gates the modeling file actually consults at import time.
        "is_causal_conv1d_available": bool(is_causal_conv1d_available()),
        "is_flash_linear_attention_available": bool(is_flash_linear_attention_available()),
        "is_kernels_available": bool(is_kernels_available()),
    }


def capture_rocm():
    rocminfo = run_cmd(["rocminfo"])
    gfx_targets = sorted(
        {m.group(0) for m in re.finditer(r"gfx[0-9a-z-]+", rocminfo.get("stdout", ""))}
    )
    return {
        "rocminfo_gfx_targets": gfx_targets,
        "rocm_smi_concise": run_cmd(["rocm-smi"]),
        "rocm_smi_vram": run_cmd(["rocm-smi", "--showmeminfo", "vram"]),
        "rocm_smi_use": run_cmd(["rocm-smi", "--showuse"]),
        "rocm_smi_temp": run_cmd(["rocm-smi", "--showtemp"]),
        "rocm_smi_clocks": run_cmd(["rocm-smi", "--showclocks"]),
        "env": {
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "HSA_OVERRIDE_GFX_VERSION": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        },
    }


def capture_desktop_state():
    return {
        "glxinfo": run_cmd(["glxinfo", "-B"]),
        "XDG_SESSION_TYPE": os.environ.get("XDG_SESSION_TYPE"),
        "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"),
        "DISPLAY": os.environ.get("DISPLAY"),
        "loginctl_sessions": run_cmd(["loginctl", "list-sessions", "--no-legend"]),
        "note": (
            "Non-idle desktop: an active graphical session (Wayland) was running during "
            "all measurements. glxinfo is not installed and was not installed for this "
            "task, so the desktop renderer is not directly proven; rocm-smi VRAM "
            "residency on GPU 0 (the RX 7800 XT) implies it is the compositor's render "
            "device. Provisional E3 durations are subject to this contention."
        ),
    }


def capture_modeling_evidence():
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    path = Path(m.__file__)
    lines = path.read_text().splitlines()
    hits = {}
    for key, needle in MODELING_MARKERS.items():
        found = [
            {"line": i + 1, "text": line.strip()}
            for i, line in enumerate(lines)
            if needle in line
        ]
        hits[key] = {"needle": needle, "count": len(found), "hits": found}
    return {"file": str(path), "n_lines": len(lines), "markers": hits}


def capture_model_artifacts(model_id, skip_download):
    from huggingface_hub import snapshot_download

    out = {"model_id": model_id}
    out["disk_free_gb_before"] = shutil.disk_usage(Path.home()).free / 1e9
    local_path = snapshot_download(
        repo_id=model_id, local_files_only=skip_download
    )
    out["snapshot_path"] = local_path
    m = re.search(r"snapshots/([0-9a-f]+)", local_path)
    out["revision"] = m.group(1) if m else None
    out["disk_free_gb_after"] = shutil.disk_usage(Path.home()).free / 1e9

    raw_cfg = json.loads((Path(local_path) / "config.json").read_text())
    out["raw_config_top_level_keys"] = sorted(raw_cfg.keys())
    suspicious = [
        k
        for k in raw_cfg
        if any(s in k.lower() for s in ("mtp", "draft", "nextn", "multi_token"))
    ]
    out["mtp_like_config_keys"] = suspicious

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(local_path)
    text_cfg = getattr(cfg, "text_config", cfg)
    out["config_class"] = type(cfg).__name__
    out["text_config_fields"] = {
        f: getattr(text_cfg, f, None) for f in TEXT_CONFIG_FIELDS
    }
    layer_types = list(getattr(text_cfg, "layer_types", []) or [])
    out["layer_types"] = layer_types
    out["layer_type_set"] = sorted(set(layer_types))
    out["n_layers"] = len(layer_types)
    out["n_linear_attention"] = layer_types.count("linear_attention")
    out["n_full_attention"] = layer_types.count("full_attention")
    out["full_attention_indices"] = [
        i for i, t in enumerate(layer_types) if t == "full_attention"
    ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument(
        "--out", default=str(REPO_ROOT / "results" / "Qwen35_HF_test" / "env.json")
    )
    ap.add_argument(
        "--skip-download",
        action="store_true",
        help="use local_files_only; fails if the snapshot is absent",
    )
    args = ap.parse_args()

    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        sys.exit(
            "HSA_OVERRIDE_GFX_VERSION is set; the audit requires the native gfx1101 "
            "target with no override. Aborting."
        )

    env = {
        "capture_date": run_cmd(["date", "-Is"])["stdout"].strip(),
        "hostname": run_cmd(["hostname"])["stdout"].strip(),
        "kernel": run_cmd(["uname", "-r"])["stdout"].strip(),
        "versions": capture_versions(),
        "importability": capture_importability(),
        "rocm": capture_rocm(),
        "desktop_state": capture_desktop_state(),
        "modeling_evidence": capture_modeling_evidence(),
        "model": capture_model_artifacts(args.model_id, args.skip_download),
        "notes": [
            "Premise correction: transformers 5.14.1 contains no "
            "use_kernel_func_from_hub_with_fallback decorator (see "
            "modeling_evidence.markers.spec_assumed_decorator, 0 hits). Kernel "
            "selection is import-time availability plus __init__-time or-binding.",
            "Optional E1.3 step (pip install kernels --no-deps) skipped per user "
            "decision and repo install rules; with the kernels package absent, hub "
            "resolution is impossible by construction.",
            "This venv carries editable FLA 0.5.2, so the delta rule binds to FLA "
            "Triton kernels; the conv path falls back to torch.",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(env, indent=2))
    print(f"wrote {out_path}")
    print(f"model snapshot: {env['model']['snapshot_path']}")
    print(f"revision: {env['model']['revision']}")
    print(
        f"layers: {env['model']['n_layers']} "
        f"({env['model']['n_linear_attention']} linear_attention, "
        f"{env['model']['n_full_attention']} full_attention)"
    )


if __name__ == "__main__":
    main()
