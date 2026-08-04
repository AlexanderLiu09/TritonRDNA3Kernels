"""Sweep the launch constants FLA hardcodes into its Gated DeltaNet decode kernel.

``fla/ops/gated_delta_rule/fused_recurrent.py`` picks its launch configuration
with three fixed values and no device check::

    BV = min(8, triton.next_power_of_2(V))   # 8 at Qwen3.5's V = 128
    num_warps = 1
    num_stages = 3

It is the one Gated DeltaNet module that never calls ``triton.autotune``, so
these are not tuned defaults that happened to land badly. They are constants
chosen on NVIDIA hardware and applied to every backend. FLA's only AMD signal is
``IS_AMD = (device_platform == 'hip')``, which does not distinguish CDNA
(matrix cores, wave64) from RDNA3 (WMMA, wave32), and nothing in this path
branches on it.

``deltanet_plan.md`` section 4c predicts ``num_stages`` is the leak, because
NVIDIA-tuned pipelining depths are often counterproductive on RDNA3. This script
measures that instead of assuming it, and measures ``BV`` and ``num_warps``
alongside, since the three interact through register pressure and occupancy.

FLA's source is never modified. The kernel is a plain ``@triton.jit``, so it can
be relaunched with different constants directly, which is what
``bench_gdn_baseline.launch_fused_recurrent`` does.

Every row is correctness-guarded
--------------------------------
Changing ``BV`` changes how the value dimension is tiled across programs, and
changing ``num_warps`` changes how Triton vectorizes, both of which are exactly
the kind of change that can produce a fast wrong answer. Each configuration's
output and final state are compared against the default configuration's before
its timing is reported, and a mismatch prints as ``WRONG`` instead of a speedup.

The two tensors get different tolerances, and the reason matters. The final
state is fp32 and the arithmetic is identical across configurations, so it must
agree to near machine precision; observed agreement is 2.4e-7. The output is
16-bit, so two configurations that compute the identical value can still store
it one unit in the last place apart. At bf16 one ULP near 1.0 is about 7.8e-3,
so an absolute tolerance tight enough to be meaningful for the state flags
correct configurations as broken, and does so more often at larger batch simply
because there are more elements to land on a rounding boundary. Both are
therefore compared by relative Frobenius error, the output against the same
dtype-scaled bound the test suite uses. A genuinely wrong tiling produces zeros
or garbage in whole value columns, which is a relative error of order 1, so this
bound still separates the two cases decisively.

Run:
    python scripts/bench_fla_gdn_sweep.py
    python scripts/bench_fla_gdn_sweep.py --batch 1 --dtype bf16
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_gdn_baseline import (  # noqa: E402
    decode_bytes,
    fla_launch_config,
    launch_fused_recurrent,
    make_gdn_inputs,
)
from trkernels.bench.harness import benchmark  # noqa: E402
from trkernels.utils import qwen35  # noqa: E402
from trkernels.utils.utils import _frobenius_err, _frobenius_tol  # noqa: E402

# FLA's own configuration, the baseline every row is compared against.
DEFAULT = fla_launch_config()
NUM_STAGES = [1, 2, 3, 4]
NUM_WARPS = [1, 2, 4]
BVS = [8, 16, 32, 64, 128]

# The state is fp32 on both sides and the arithmetic is identical across launch
# configurations, so a correct retiling agrees to near machine precision.
# Observed: 2.4e-7. The output is 16-bit and gets the dtype-scaled bound instead;
# see the module docstring for why an absolute bound is wrong there.
STATE_TOL = 1e-5


def reference_outputs(x):
    """Run the default configuration once to get the answer everything else must match.

    Args:
        x: Input dict from :func:`bench_gdn_baseline.make_gdn_inputs`.

    Returns:
        A pair ``(o, final_state)`` of detached reference tensors.
    """
    o, ht, _ = launch_fused_recurrent(
        x, BV=DEFAULT["BV"], num_warps=DEFAULT["num_warps"], num_stages=DEFAULT["num_stages"]
    )
    return o.clone(), ht.clone()


def measure(x, ref, BV, num_warps, num_stages, nbytes, warmup, rep):
    """Time one launch configuration and check that it still computes the right thing.

    Args:
        x: Input dict.
        ref: ``(o, final_state)`` from :func:`reference_outputs`.
        BV: Value-tile width.
        num_warps: Waves per workgroup.
        num_stages: Software-pipelining depth.
        nbytes: Bytes moved, for the GB/s column.
        warmup: do_bench warmup iterations.
        rep: do_bench measured iterations.

    Returns:
        A tuple ``(result, ok, note)``. ``result`` is a
        :class:`~trkernels.bench.harness.BenchResult` or ``None`` if the launch
        raised. ``ok`` is whether the output matched the reference. ``note``
        carries the failure text when something went wrong.
    """
    try:
        o, ht, _ = launch_fused_recurrent(x, BV=BV, num_warps=num_warps, num_stages=num_stages)
    except Exception as exc:  # compilation or LDS-capacity failures are data, not crashes
        return None, False, f"launch failed: {type(exc).__name__}: {exc}"

    o_tol = _frobenius_tol(o.dtype)
    o_err = float(_frobenius_err(o.float(), ref[0].float()))
    h_err = float(_frobenius_err(ht, ref[1]))
    if o_err >= o_tol or h_err >= STATE_TOL:
        return None, False, (
            f"WRONG (rel Frobenius err: o {o_err:.2e} vs tol {o_tol:.1e}, "
            f"state {h_err:.2e} vs tol {STATE_TOL:.1e})"
        )

    out = (o, ht)
    result = benchmark(
        lambda: launch_fused_recurrent(
            x, BV=BV, num_warps=num_warps, num_stages=num_stages, out=out
        )[2],
        bytes_moved=nbytes, kernel="auto", warmup=warmup, rep=rep,
    )
    return result, True, ""


def report(title, rows, baseline_key):
    """Print one sweep as an aligned table with speedups against the FLA default.

    Args:
        title: Table heading.
        rows: List of ``(label, result, ok, note)`` tuples.
        baseline_key: The label whose timing is FLA's own configuration.
    """
    print()
    print(title)
    print("-" * len(title))
    base_ms = next(
        (r.ms for label, r, ok, _ in rows if label == baseline_key and ok and r is not None),
        None,
    )
    header = f"{'config':>22} {'ms':>10} {'GB/s':>9} {'% peak':>8} {'regs':>6} {'spills':>7} {'LDS':>7} {'vs FLA':>9}"
    print(header)
    print("-" * len(header))
    for label, result, ok, note in rows:
        if not ok or result is None:
            print(f"{label:>22} {note}")
            continue
        speedup = f"{base_ms / result.ms:8.3f}x" if base_ms else "        -"
        mark = "  <- FLA default" if label == baseline_key else ""
        print(
            f"{label:>22} {result.ms:10.4f} {result.gb_s:9.1f} {result.pct_peak:7.1f}% "
            f"{result.n_regs if result.n_regs is not None else -1:6d} "
            f"{result.n_spills if result.n_spills is not None else -1:7d} "
            f"{result.lds_bytes if result.lds_bytes is not None else -1:7d} {speedup}{mark}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rep", type=int, default=200)
    parser.add_argument("--grid", action="store_true",
                        help="also run the full BV x num_warps x num_stages grid")
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    props = torch.cuda.get_device_properties(0)
    print(f"device : {props.name} ({props.gcnArchName}), {props.multi_processor_count} WGPs")
    print(f"shape  : Qwen3.5 GDN decode, T=1, d_k=d_v={qwen35.D_K}, "
          f"{qwen35.N_K_HEADS} K heads / {qwen35.N_V_HEADS} V heads, {args.dtype}")
    print(f"FLA default: BV={DEFAULT['BV']} num_warps={DEFAULT['num_warps']} "
          f"num_stages={DEFAULT['num_stages']}")

    for batch in args.batch:
        x = make_gdn_inputs(batch, 1, dtype, seed=0)
        ref = reference_outputs(x)
        nbytes = decode_bytes(batch, dtype)
        print()
        print("=" * 96)
        print(f"BATCH {batch}   grid = (NV, {batch} * {qwen35.N_V_HEADS}) "
              f"-> {DEFAULT['NV'] * batch * qwen35.N_V_HEADS} workgroups at the default BV")
        print("=" * 96)

        rows = []
        for ns in NUM_STAGES:
            res, ok, note = measure(x, ref, DEFAULT["BV"], DEFAULT["num_warps"], ns,
                                    nbytes, args.warmup, args.rep)
            rows.append((f"num_stages={ns}", res, ok, note))
        report(f"1. num_stages sweep (BV={DEFAULT['BV']}, num_warps={DEFAULT['num_warps']})",
               rows, f"num_stages={DEFAULT['num_stages']}")

        rows = []
        for nw in NUM_WARPS:
            res, ok, note = measure(x, ref, DEFAULT["BV"], nw, DEFAULT["num_stages"],
                                    nbytes, args.warmup, args.rep)
            rows.append((f"num_warps={nw}", res, ok, note))
        report(f"2. num_warps sweep (BV={DEFAULT['BV']}, num_stages={DEFAULT['num_stages']})",
               rows, f"num_warps={DEFAULT['num_warps']}")

        rows = []
        for bv in BVS:
            res, ok, note = measure(x, ref, bv, DEFAULT["num_warps"], DEFAULT["num_stages"],
                                    nbytes, args.warmup, args.rep)
            nv = qwen35.D_V // bv
            rows.append((f"BV={bv} (NV={nv})", res, ok, note))
        report(f"3. BV sweep (num_warps={DEFAULT['num_warps']}, "
               f"num_stages={DEFAULT['num_stages']})",
               rows, f"BV={DEFAULT['BV']} (NV={DEFAULT['NV']})")

        if args.grid:
            rows = []
            for bv in BVS:
                for nw in NUM_WARPS:
                    for ns in NUM_STAGES:
                        res, ok, note = measure(x, ref, bv, nw, ns, nbytes, args.warmup, args.rep)
                        rows.append((f"BV={bv} w={nw} s={ns}", res, ok, note))
            rows.sort(key=lambda r: r[1].ms if (r[2] and r[1] is not None) else float("inf"))
            report("4. full grid, fastest first", rows[:15],
                   f"BV={DEFAULT['BV']} w={DEFAULT['num_warps']} s={DEFAULT['num_stages']}")

    print()
    print("Every row above was checked against the FLA default configuration's output "
          "and final state before being timed.")
    print()
    print("Interpreting a flat sweep: at batch 1 a large fraction of the wall time in")
    print("every row is kernel dispatch, not kernel work, so differences between launch")
    print("configurations are compressed toward 1.00x. Run bench_gdn_baseline.py for the")
    print("dispatch floor on this system and the work-only bandwidth, and read the larger")
    print("batches here, where dispatch is amortized and real differences can show.")


if __name__ == "__main__":
    main()
