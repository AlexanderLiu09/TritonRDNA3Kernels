"""Phase 1 sanity bench: delta_net_recurrent vs FLA's fused_recurrent decode.

The Phase 1 exit criterion (`deltanet_plan.md`) is "at or near FLA's
fused_recurrent at Qwen3.5-4B dims". This script measures that, reusing the
Phase 0 machinery (`bench_gdn_baseline.py`) so every number is directly
comparable to the recorded baselines in `results/phase0_native_rerun.md`:
same input builder, same byte model, same dispatch-floor measurement, same
do_bench settings.

This is an op-level microbenchmark. Latency and achieved GB/s against the
624 GB/s anchor are the metrics; decode moves ~4.2 MB of state against
~3.7 MFLOP, under one FLOP per byte, so bandwidth is the honest headline.
Tokens per second appears only as the GDN-only ceiling, which is context,
not a claim; the end-to-end number belongs to Phase 3.

Methodology notes, in the order they were settled:

1. **Correctness gates timing.** Before anything is timed, our kernel is
   checked against FLA on the same inputs at both l2norm settings. A
   benchmark that has not just verified semantic equivalence is timing an
   assumption.
2. **Matched flags.** FLA's kernel is constexpr-specialized: called with
   post-activation beta/g and `A_log=None` it contains no sigmoid/softplus
   code, so feeding both kernels identical post-activation inputs compares
   identical tasks. The one flag matched explicitly is the in-kernel q/k
   L2 norm. The primary table runs with the norm OFF on both sides, the
   configuration of the recorded Phase 0 tables; a secondary section runs
   it ON on both sides (the production Qwen shape) to show the delta is
   noise.
3. **State convention is now symmetric.** Both kernels read an untouched
   initial state and write a separate final state, so neither wrapper
   copies anything and both api rows allocate outputs per call. The raw
   rows reuse buffers on both sides and carry the occupancy telemetry.
4. **The work column** subtracts the measured dispatch floor, per Phase 0:
   judge the kernel body on it at batch 8 and up. At batch 1 the floor and
   the ~4.2 MB byte floor leave at most ~1.3x on the table for any rewrite.

Run:
    ~/venvs/trkernels/bin/python scripts/bench_delta_net_recurrent.py
    ~/venvs/trkernels/bin/python scripts/bench_delta_net_recurrent.py --batch 1 32 --dtype bf16
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_gdn_baseline as base  # noqa: E402

from trkernels.bench.harness import PEAK_BANDWIDTH_GB_S, benchmark  # noqa: E402
from trkernels.kernels.deltanet.delta_net_recurrent import (  # noqa: E402
    _delta_net_recurrent_kernel,
    delta_net_recurrent,
)
from trkernels.utils import qwen35  # noqa: E402
from trkernels.utils.utils import _frobenius_err, _frobenius_tol  # noqa: E402

DEVICE = "cuda"
# Both kernels accumulate fp32 state from the same rounded inputs, so only
# summation order separates them; 1e-4 matches the parity-suite bound.
STATE_TOL = 1e-4


def launch_ours(x, BLOCK_COL=8, num_warps=4, normalize_qk=False, out=None):
    """Launch our kernel directly, bypassing the wrapper.

    Mirrors `bench_gdn_baseline.launch_fused_recurrent`: reuses buffers so a
    timing loop does not allocate, and returns the compiled kernel so the
    harness can read occupancy off it. `x["initial_state"]` is passed as
    S_in and never written; S_out is overwritten every call.

    Args:
        x: Input dict from `bench_gdn_baseline.make_gdn_inputs`.
        BLOCK_COL: Value-tile width (our BV analog; 8 matches FLA).
        num_warps: Waves per workgroup. 4 is our default and Phase 0's winner.
        normalize_qk: Whether the kernel L2-normalizes q and k.
        out: Optional ``(o, S_out)`` pair to reuse across calls.

    Returns:
        A tuple ``(o, S_out, compiled)``.
    """
    q, k, v = x["q"], x["k"], x["v"]
    b, t, h, d_k = q.shape
    hv, d_v = v.shape[2], v.shape[-1]

    if out is None:
        o = torch.empty_like(v)
        s_out = torch.empty_like(x["initial_state"])
    else:
        o, s_out = out

    grid = (d_v // BLOCK_COL, b * hv)
    compiled = _delta_net_recurrent_kernel[grid](
        q, k, v, x["beta"], x["g"], x["initial_state"], o, s_out,
        t, d_k ** -0.5,
        H_QK=h, H_V=hv, d_k=d_k, d_v=d_v,
        BLOCK_COL=BLOCK_COL,
        USE_GATE=x["g"] is not None,
        NORMALIZE_QK=normalize_qk,
        num_warps=num_warps,
    )
    return o, s_out, compiled


def check_parity(batch, dtype, normalize_qk):
    """Run ours and FLA once on identical inputs and compare outputs.

    Returns:
        A tuple ``(o_err, s_err)`` of relative Frobenius errors.

    Raises:
        SystemExit: If either error exceeds its tolerance. Timing a kernel
            that computes something else is worse than not timing it.
    """
    x = base.make_gdn_inputs(batch, 1, dtype, seed=0)
    o_ours, s_ours = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=normalize_qk)
    o_fla, s_fla, _ = base.launch_fused_recurrent(
        x, use_qk_l2norm_in_kernel=normalize_qk)

    o_err = float(_frobenius_err(o_ours.float(), o_fla.float()))
    s_err = float(_frobenius_err(s_ours.float(), s_fla.float()))
    o_tol = _frobenius_tol(dtype)
    if not (o_err < o_tol and s_err < STATE_TOL):
        raise SystemExit(
            f"PARITY FAILURE at B={batch} l2norm={normalize_qk}: "
            f"o_err={o_err:.3e} (tol {o_tol:.1e}), "
            f"s_err={s_err:.3e} (tol {STATE_TOL:.1e}). Not timing a kernel "
            "that disagrees with the baseline.")
    return o_err, s_err


def bench_ours(batch, dtype, normalize_qk, num_warps=4, BLOCK_COL=8,
               warmup=50, rep=200):
    """Time our kernel through the wrapper (api) and directly (raw).

    Returns:
        A pair of BenchResult, ``(api, raw)``. Only raw carries occupancy.
    """
    x = base.make_gdn_inputs(batch, 1, dtype, seed=0)
    nbytes = base.decode_bytes(batch, dtype)
    flops = base.decode_flops(batch)

    api = benchmark(
        lambda: delta_net_recurrent(
            x["q"], x["k"], x["v"], x["beta"], g=x["g"],
            initial_state=x["initial_state"], NORMALIZE_QK=normalize_qk,
            num_warps=num_warps, BLOCK_COL=BLOCK_COL),
        bytes_moved=nbytes, flops=flops, warmup=warmup, rep=rep,
    )
    out = (torch.empty_like(x["v"]), torch.empty_like(x["initial_state"]))
    raw = benchmark(
        lambda: launch_ours(x, BLOCK_COL=BLOCK_COL, num_warps=num_warps,
                            normalize_qk=normalize_qk, out=out)[2],
        bytes_moved=nbytes, flops=flops, kernel="auto", warmup=warmup, rep=rep,
    )
    return api, raw


def bench_fla(batch, dtype, normalize_qk, num_warps, warmup=50, rep=200):
    """Time FLA's kernel via direct launch at the given num_warps."""
    x = base.make_gdn_inputs(batch, 1, dtype, seed=0)
    out = (torch.empty_like(x["v"]),
           x["q"].new_empty(batch, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V,
                            dtype=torch.float32))
    return benchmark(
        lambda: base.launch_fused_recurrent(
            x, num_warps=num_warps, use_qk_l2norm_in_kernel=normalize_qk,
            out=out)[2],
        bytes_moved=base.decode_bytes(batch, dtype),
        flops=base.decode_flops(batch),
        kernel="auto", warmup=warmup, rep=rep,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, nargs="+",
                        default=[1, 2, 4, 8, 32, 64])
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rep", type=int, default=200)
    parser.add_argument("--block-col", type=int, default=8)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    bc = args.block_col

    props = torch.cuda.get_device_properties(0)
    print(f"device : {props.name} ({props.gcnArchName}), "
          f"{props.multi_processor_count} WGPs, peak {PEAK_BANDWIDTH_GB_S:.0f} GB/s")
    print(f"model  : Qwen3.5 GDN decode (T=1), d_k=d_v={qwen35.D_K}, "
          f"{qwen35.N_K_HEADS} K heads / {qwen35.N_V_HEADS} V heads, {args.dtype}")
    print(f"ours   : BLOCK_COL={bc}, num_warps=4 unless labeled; "
          "FLA: BV=8, num_stages=3, num_warps as labeled")
    print("inputs : post-activation beta/g on both sides (matched task; "
          "FLA's activation branches compile away)")
    print()

    print("=" * 100)
    print("CORRECTNESS GATE   ours vs FLA on identical inputs, both l2norm settings")
    print("=" * 100)
    for norm in (False, True):
        for batch in (1, 4):
            o_err, s_err = check_parity(batch, dtype, norm)
            print(f"  B={batch}  l2norm={'on ' if norm else 'off'}  "
                  f"o_err={o_err:.3e}  s_err={s_err:.3e}  PASS")
    print()

    overhead_ms = base.measure_launch_overhead(
        grid=512, warmup=args.warmup, rep=args.rep)
    print(f"dispatch floor (grid=512): {overhead_ms * 1000:.2f} us; "
          "the work column subtracts it")
    print()

    print("=" * 100)
    print("DECODE, l2norm OFF on both sides (the Phase 0 recorded configuration)")
    print("=" * 100)
    for batch in args.batch:
        fla_w1 = bench_fla(batch, dtype, False, 1, args.warmup, args.rep)
        fla_w4 = bench_fla(batch, dtype, False, 4, args.warmup, args.rep)
        ours_api, ours_raw = bench_ours(batch, dtype, False, BLOCK_COL=bc,
                                        warmup=args.warmup, rep=args.rep)
        work_ms = max(ours_raw.ms - overhead_ms, 1e-9)
        work_gb = base.decode_bytes(batch, dtype) / (work_ms / 1e3) / 1e9
        ceiling = base.gdn_decode_ceiling_tok_s(ours_api.ms)
        print(f"B={batch:<3d} fla w=1   {base._fmt(fla_w1)}")
        print(f"     fla w=4   {base._fmt(fla_w4)}")
        print(f"     ours api  {base._fmt(ours_api)}")
        print(f"     ours raw  {base._fmt(ours_raw)}")
        print(f"     ours      vs fla w=1: {fla_w1.ms / ours_raw.ms:5.3f}x, "
              f"vs fla w=4: {fla_w4.ms / ours_raw.ms:5.3f}x (raw/raw); "
              f"work {work_ms * 1000:7.2f} us, {work_gb:6.1f} GB/s "
              f"({100 * work_gb / PEAK_BANDWIDTH_GB_S:4.1f}% of peak); "
              f"GDN-only ceiling {ceiling:7.1f} tok/s")
    print()

    print("=" * 100)
    print("DECODE, l2norm ON on both sides (the production Qwen configuration)")
    print("=" * 100)
    for batch in (1, 32):
        fla_w4 = bench_fla(batch, dtype, True, 4, args.warmup, args.rep)
        _, ours_raw = bench_ours(batch, dtype, True, BLOCK_COL=bc,
                                 warmup=args.warmup, rep=args.rep)
        print(f"B={batch:<3d} fla w=4   {base._fmt(fla_w4)}")
        print(f"     ours raw  {base._fmt(ours_raw)}"
              f" | vs fla w=4: {fla_w4.ms / ours_raw.ms:5.3f}x")
    print()

    print("=" * 100)
    print("num_warps SWEEP per batch (raw launch, l2norm off)")
    print("  ours at w in {1, 2, 4, 8}; FLA's w=1 and w=4 are in the main table,")
    print("  so only its w=8 row is added here for reference")
    print("=" * 100)
    for batch in args.batch:
        for w in (1, 2, 4, 8):
            _, raw = bench_ours(batch, dtype, False, num_warps=w, BLOCK_COL=bc,
                                warmup=args.warmup, rep=args.rep)
            print(f"B={batch:<3d} ours w={w}  {base._fmt(raw)}")
        fla_w8 = bench_fla(batch, dtype, False, 8, args.warmup, args.rep)
        print(f"     fla  w=8  {base._fmt(fla_w8)}")


if __name__ == "__main__":
    main()
