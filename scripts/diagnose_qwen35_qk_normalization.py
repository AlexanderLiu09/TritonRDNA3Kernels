"""Diagnose Q/K L2-normalization numerics at Qwen3.5 decode dimensions.

This is a diagnostic, not a pass/fail test.  It separates three effects that a
full recurrent parity test otherwise mixes together:

1. normalization in the incoming activation dtype, matching Hugging Face;
2. normalization in fp32 followed by a cast back to the activation dtype;
3. normalization held in fp32 registers inside FLA's and this repository's
   recurrent Triton kernels.

The Q probe starts from an identity state with beta=0 and scale=1, so its fp32
output is exactly normalized Q.  The K probe starts from a zero state and
writes an all-ones value with beta=1, so every final-state column is normalized
K.  Both probes use the exact Qwen3.5 grouped-head shape.  Values are fp32 only
for these synthetic probes, allowing Q to be observed before a bf16/fp16 output
store would hide small differences.

The final section runs a normal bf16/fp16 decode step and reports the effect of
switching only the normalization location within each recurrent backend.

Run:
    ~/venvs/trkernels/bin/python scripts/diagnose_qwen35_qk_normalization.py
    ~/venvs/trkernels/bin/python scripts/diagnose_qwen35_qk_normalization.py \
        --dtype bf16 fp16 --seeds 0 1 2 3 --warps 1 2 4 8
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

from trkernels.kernels.deltanet.delta_net_recurrent import delta_net_recurrent
from trkernels.utils.qwen35 import D_K, D_V, HEAD_GROUP_SIZE, N_K_HEADS, N_V_HEADS


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
EPS = 1e-6


@dataclass(frozen=True)
class Error:
    """Numerical error for one result relative to one reference."""

    rel_l2: float
    max_abs: float


def fp32_l2norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize after promoting every operation to fp32."""

    x = x.float()
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + EPS)


def error(actual: torch.Tensor, reference: torch.Tensor) -> Error:
    """Return relative L2 and maximum absolute error, both evaluated in fp32."""

    diff = actual.float() - reference.float()
    denominator = torch.linalg.vector_norm(reference.float()).clamp_min(1e-30)
    return Error(
        rel_l2=float(torch.linalg.vector_norm(diff) / denominator),
        max_abs=float(diff.abs().max()),
    )


def repeat_qk_heads(x: torch.Tensor) -> torch.Tensor:
    """Expand 16 Q/K heads to the model's 32 value heads."""

    return torch.repeat_interleave(x, HEAD_GROUP_SIZE, dim=2)


def make_raw_qk(dtype: torch.dtype, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create raw one-token Q and K activations at the exact model shape."""

    torch.manual_seed(seed)
    shape = (1, 1, N_K_HEADS, D_K)
    q = torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype)
    k = torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype)
    return q.contiguous(), k.contiguous()


def run_fla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    normalize_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FLA with neutral gating and an explicit unit query scale."""

    g = torch.zeros_like(beta)
    return fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=1.0,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=normalize_in_kernel,
    )


def run_ours(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    normalize_in_kernel: bool,
    num_warps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run this repository's recurrence with matched probe settings."""

    g = torch.zeros_like(beta)
    return delta_net_recurrent(
        q,
        k,
        v,
        beta,
        g=g,
        initial_state=initial_state,
        scale=1.0,
        NORMALIZE_QK=normalize_in_kernel,
        num_warps=num_warps,
    )


def extract_q(
    runner: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k: torch.Tensor,
    **runner_kwargs: object,
) -> torch.Tensor:
    """Recover normalized Q using an identity state and a disabled write."""

    eye = torch.eye(D_K, device="cuda", dtype=torch.float32)
    state = eye.expand(1, N_V_HEADS, D_K, D_V).contiguous()
    v = torch.zeros((1, 1, N_V_HEADS, D_V), device="cuda", dtype=torch.float32)
    beta = torch.zeros((1, 1, N_V_HEADS), device="cuda", dtype=torch.float32)
    output, _ = runner(q, k, v, beta, state, **runner_kwargs)
    return output


def extract_k(
    runner: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k: torch.Tensor,
    **runner_kwargs: object,
) -> torch.Tensor:
    """Recover normalized K from one column of an all-ones outer-product write."""

    state = torch.zeros((1, N_V_HEADS, D_K, D_V), device="cuda", dtype=torch.float32)
    v = torch.ones((1, 1, N_V_HEADS, D_V), device="cuda", dtype=torch.float32)
    beta = torch.ones((1, 1, N_V_HEADS), device="cuda", dtype=torch.float32)
    _, final_state = runner(q, k, v, beta, state, **runner_kwargs)
    return final_state[..., 0]


def worst(errors: list[Error]) -> Error:
    """Summarize independent seeds conservatively."""

    return Error(
        rel_l2=max(item.rel_l2 for item in errors),
        max_abs=max(item.max_abs for item in errors),
    )


def print_vector_table(
    title: str,
    rows: dict[str, tuple[list[Error], list[Error]]],
    left_name: str = "Q",
    right_name: str = "K",
) -> None:
    """Print two related error measurements with explicit column names."""

    print(f"\n{title}")
    print(f"{'method':<32} {f'{left_name} rel L2':>14} {f'{left_name} max abs':>14} "
          f"{f'{right_name} rel L2':>14} {f'{right_name} max abs':>14}")
    for label, (q_errors, k_errors) in rows.items():
        q_error = worst(q_errors)
        k_error = worst(k_errors)
        print(
            f"{label:<32} {q_error.rel_l2:14.4e} {q_error.max_abs:14.4e} "
            f"{k_error.rel_l2:14.4e} {k_error.max_abs:14.4e}"
        )


def make_decode_inputs(
    dtype: torch.dtype,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    """Create one realistic production-dtype decode step."""

    torch.manual_seed(seed + 10_000)
    q_shape = (1, 1, N_K_HEADS, D_K)
    v_shape = (1, 1, N_V_HEADS, D_V)
    q = torch.randn(q_shape, device="cuda", dtype=torch.float32).to(dtype).contiguous()
    k = torch.randn(q_shape, device="cuda", dtype=torch.float32).to(dtype).contiguous()
    v = torch.randn(v_shape, device="cuda", dtype=torch.float32).to(dtype).contiguous()
    beta = torch.randn((1, 1, N_V_HEADS), device="cuda").sigmoid().contiguous()
    g = F.logsigmoid(torch.rand((1, 1, N_V_HEADS), device="cuda")).contiguous()
    state = torch.randn(
        (1, N_V_HEADS, D_K, D_V), device="cuda", dtype=torch.float32
    ).contiguous()
    return q, k, v, beta, g, state


def fla_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    normalize_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FLA production-shaped decode call."""

    return fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=normalize_in_kernel,
    )


def ours_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    normalize_in_kernel: bool,
    num_warps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This repository's production-shaped decode call."""

    return delta_net_recurrent(
        q,
        k,
        v,
        beta,
        g=g,
        initial_state=state,
        NORMALIZE_QK=normalize_in_kernel,
        num_warps=num_warps,
    )


def diagnose_dtype(dtype_name: str, seeds: list[int], warps: list[int]) -> None:
    """Run isolated and production-shaped diagnostics for one activation dtype."""

    dtype = DTYPES[dtype_name]
    vector_rows: dict[str, tuple[list[Error], list[Error]]] = {
        "HF native external": ([], []),
        "fp32 then cast": ([], []),
        "FLA in-kernel w1": ([], []),
    }
    for num_warps in warps:
        vector_rows[f"ours in-kernel w{num_warps}"] = ([], [])

    normalization_switch: dict[str, tuple[list[Error], list[Error]]] = {
        "FLA internal vs HF ext": ([], []),
    }
    internal_pairwise: dict[str, tuple[list[Error], list[Error]]] = {}
    for num_warps in warps:
        normalization_switch[f"ours w{num_warps} internal vs ext"] = ([], [])
        internal_pairwise[f"ours w{num_warps} vs FLA internal"] = ([], [])

    for seed in seeds:
        q, k = make_raw_qk(dtype, seed)
        q_reference = repeat_qk_heads(fp32_l2norm(q))
        k_reference = repeat_qk_heads(fp32_l2norm(k)).squeeze(1)

        q_hf = l2norm(q, dim=-1, eps=EPS)
        k_hf = l2norm(k, dim=-1, eps=EPS)
        q_cast = fp32_l2norm(q).to(dtype)
        k_cast = fp32_l2norm(k).to(dtype)

        for label, q_value, k_value in (
            ("HF native external", repeat_qk_heads(q_hf), repeat_qk_heads(k_hf).squeeze(1)),
            ("fp32 then cast", repeat_qk_heads(q_cast), repeat_qk_heads(k_cast).squeeze(1)),
        ):
            vector_rows[label][0].append(error(q_value, q_reference))
            vector_rows[label][1].append(error(k_value, k_reference))

        q_fla = extract_q(run_fla, q, k, normalize_in_kernel=True)
        k_fla = extract_k(run_fla, q, k, normalize_in_kernel=True)
        vector_rows["FLA in-kernel w1"][0].append(error(q_fla, q_reference))
        vector_rows["FLA in-kernel w1"][1].append(error(k_fla, k_reference))

        for num_warps in warps:
            q_ours = extract_q(
                run_ours, q, k, normalize_in_kernel=True, num_warps=num_warps
            )
            k_ours = extract_k(
                run_ours, q, k, normalize_in_kernel=True, num_warps=num_warps
            )
            vector_rows[f"ours in-kernel w{num_warps}"][0].append(
                error(q_ours, q_reference)
            )
            vector_rows[f"ours in-kernel w{num_warps}"][1].append(
                error(k_ours, k_reference)
            )

        q, k, v, beta, g, state = make_decode_inputs(dtype, seed)
        q_hf = l2norm(q, dim=-1, eps=EPS).contiguous()
        k_hf = l2norm(k, dim=-1, eps=EPS).contiguous()

        fla_external = fla_decode(q_hf, k_hf, v, beta, g, state, False)
        fla_internal = fla_decode(q, k, v, beta, g, state, True)
        normalization_switch["FLA internal vs HF ext"][0].append(
            error(fla_internal[0], fla_external[0])
        )
        normalization_switch["FLA internal vs HF ext"][1].append(
            error(fla_internal[1], fla_external[1])
        )

        for num_warps in warps:
            ours_external = ours_decode(
                q_hf, k_hf, v, beta, g, state, False, num_warps
            )
            ours_internal = ours_decode(
                q, k, v, beta, g, state, True, num_warps
            )
            label = f"ours w{num_warps} internal vs ext"
            normalization_switch[label][0].append(
                error(ours_internal[0], ours_external[0])
            )
            normalization_switch[label][1].append(
                error(ours_internal[1], ours_external[1])
            )

            label = f"ours w{num_warps} vs FLA internal"
            internal_pairwise[label][0].append(error(ours_internal[0], fla_internal[0]))
            internal_pairwise[label][1].append(error(ours_internal[1], fla_internal[1]))

    print(f"\n{'=' * 76}\n{dtype_name}: Qwen3.5 B=1, T=1, H/HV=16/32, K/V=128/128")
    print(f"reported values are worst across seeds {seeds}")
    print_vector_table("1. Extracted normalization vs ideal fp32", vector_rows)
    print_vector_table(
        "2. Production decode: internal norm vs same backend with HF external norm",
        normalization_switch,
        left_name="output",
        right_name="state",
    )
    print_vector_table(
        "3. Production decode: our internal norm vs FLA internal norm",
        internal_pairwise,
        left_name="output",
        right_name="state",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", nargs="+", choices=DTYPES, default=["bf16"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--warps", nargs="+", type=int, default=[1, 2, 4, 8])
    return parser.parse_args()


def main() -> None:
    """Run the requested normalization comparisons."""

    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No ROCm/CUDA device is visible")
    print(f"device: {torch.cuda.get_device_name(0)}")
    for dtype_name in args.dtype:
        diagnose_dtype(dtype_name, args.seeds, args.warps)


if __name__ == "__main__":
    main()
