"""Phase 0 baseline: what FLA's Gated DeltaNet kernels do on this card.

``deltanet_plan.md`` Phase 0 asks for "a harness reporting tok/s and numeric
parity for FLA's kernels at Qwen3.5 dims on your card". Numeric parity is
``tests/test_fla_parity.py``. This is the timing half.

It measures two things and reports the launch configuration behind them:

1. **Decode**, ``fused_recurrent_gated_delta_rule`` at ``T = 1``. This is the
   kernel that owns the headline tokens-per-second number, because Hugging
   Face's Qwen Gated DeltaNet decode path is exactly this function.
2. **Prefill**, ``chunk_gated_delta_rule`` over a prompt-length sweep.

Why decode is reported as bandwidth, not FLOP/s
-----------------------------------------------
At ``T = 1`` the kernel does about ``7 * d_k * d_v`` arithmetic per value head
while moving the entire ``d_k x d_v`` state twice, once in and once out. At
Qwen3.5's dimensions that is roughly 3.7 MFLOP against 4.2 MB of state traffic,
a ratio of under one FLOP per byte. Decode is bound by moving the state, so the
honest headline is achieved bandwidth as a fraction of the 624 GB/s anchor.
FLOP/s is printed only as context, and TFLOP/s is reserved for prefill.

Reading the byte counts
-----------------------
``bytes_moved`` counts each logical tensor once. FLA splits the value dimension
across ``NV`` programs and every one of them re-reads the full ``q`` and ``k``
row for its token, so the true instruction-level load count for ``q`` and ``k``
is ``NV`` times higher. That redundancy is left out because at these shapes it
is kilobytes against megabytes of state traffic, and because those re-reads hit
L2 rather than DRAM. The state term, which dominates, is exact: each element is
touched by exactly one program.

Occupancy numbers come from launching FLA's ``@triton.jit`` kernel directly
rather than through its Python wrapper, because the wrapper returns
``(o, final_state)`` and the harness needs the compiled kernel object to read
``n_regs`` / ``n_spills`` / ``lds_bytes`` off. The direct launch replicates FLA's
own wrapper exactly, so it measures the same thing.

Run:
    python scripts/bench_gdn_baseline.py
    python scripts/bench_gdn_baseline.py --batch 1 4 --dtype bf16
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from trkernels.bench.harness import PEAK_BANDWIDTH_GB_S, benchmark
from trkernels.utils import qwen35

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        f"flash-linear-attention is not importable ({exc}).\n"
        "This script needs the `trkernels` venv: ~/venvs/trkernels/bin/python"
    ) from exc

DEVICE = "cuda"


@triton.jit
def _noop_kernel(x_ptr):
    """Store one integer. The cheapest kernel that cannot be optimized away."""
    tl.store(x_ptr + tl.program_id(0), 0)


def measure_launch_overhead(grid=512, warmup=50, rep=200):
    """Measure the fixed cost of launching any kernel at all on this system.

    This is the single most important number for interpreting a decode
    benchmark. A decode step moves about 4 MB and should take microseconds, so
    if dispatch costs a comparable number of microseconds then a large fraction
    of the measured time is not the kernel at all. The floor is set by the
    driver path and so differs per boot: under WSL2 a driver shim sits between
    the runtime and the GPU and makes dispatch far more expensive than on
    native Linux. It must be measured on the current boot, not assumed.

    Args:
        grid: Workgroup count. Swept in the caller to show the floor is
            dispatch, not work.
        warmup: do_bench warmup iterations.
        rep: do_bench measured iterations.

    Returns:
        Milliseconds for one empty launch.
    """
    buf = torch.zeros(max(grid, 1), device=DEVICE, dtype=torch.int32)
    return benchmark(lambda: _noop_kernel[(grid,)](buf), warmup=warmup, rep=rep).ms


def make_gdn_inputs(batch, seq_len, dtype, seed=0, gated=True, device=DEVICE):
    """Build a GDN input set at the given shape, in the ``(B, T, H, d)`` layout.

    ``k`` is L2-normalized and ``beta`` passes through a sigmoid so the erase
    matrix is a contraction, which is what the trained model produces and what
    keeps a long prefill from diverging.

    Args:
        batch: Number of sequences.
        seq_len: Tokens per sequence. ``1`` is the decode case.
        dtype: Activation dtype for ``q``, ``k``, ``v``.
        seed: Manual seed, so a run is reproducible.
        gated: Whether to build a log-decay ``g``. ``False`` gives ungated
            DeltaNet.
        device: Torch device.

    Returns:
        A dict of tensors keyed ``q``, ``k``, ``v``, ``beta``, ``g``,
        ``initial_state``.
    """
    torch.manual_seed(seed)
    h, hv, d_k, d_v = qwen35.N_K_HEADS, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V
    q = torch.randn(batch, seq_len, h, d_k, device=device, dtype=torch.float32)
    k = F.normalize(torch.randn(batch, seq_len, h, d_k, device=device), p=2, dim=-1)
    v = torch.randn(batch, seq_len, hv, d_v, device=device, dtype=torch.float32)
    return {
        "q": q.to(dtype),
        "k": k.to(dtype),
        "v": v.to(dtype),
        "beta": torch.randn(batch, seq_len, hv, device=device).sigmoid(),
        "g": F.logsigmoid(torch.rand(batch, seq_len, hv, device=device)) if gated else None,
        "initial_state": torch.randn(
            batch, hv, d_k, d_v, device=device, dtype=torch.float32
        ),
    }


def fla_launch_config(d_k=qwen35.D_K, d_v=qwen35.D_V):
    """Reproduce the launch constants FLA picks for the decode kernel.

    These are not autotuned. ``fused_recurrent.py`` is the one Gated DeltaNet
    module that never calls ``triton.autotune``, so ``BV``, ``num_warps``, and
    ``num_stages`` are fixed values chosen on NVIDIA hardware and applied
    unconditionally. Surfacing them next to the timing is the point of this
    function: the tuning gap should be visible in the output, not buried in
    someone else's source.

    Args:
        d_k: Key head dimension.
        d_v: Value head dimension.

    Returns:
        A dict with ``BK``, ``BV``, ``NV``, ``num_warps``, ``num_stages``.
    """
    bk = triton.next_power_of_2(d_k)
    bv = min(8, triton.next_power_of_2(d_v))
    return {
        "BK": bk,
        "BV": bv,
        "NV": triton.cdiv(d_v, bv),
        "num_warps": 1,
        "num_stages": 3,
    }


def launch_fused_recurrent(
    x,
    BV=None,
    num_warps=1,
    num_stages=3,
    use_qk_l2norm_in_kernel=False,
    out=None,
):
    """Launch FLA's decode kernel directly, bypassing its Python wrapper.

    Replicates ``fused_recurrent_gated_delta_rule_fwd`` exactly, but exposes the
    launch constants so they can be swept, and returns the compiled kernel so
    the harness can read occupancy off it. FLA's source is never modified.

    Args:
        x: Input dict from :func:`make_gdn_inputs`.
        BV: Value-tile width. ``None`` uses FLA's own ``min(8, next_pow2(V))``.
        num_warps: Waves per workgroup. FLA hardcodes 1.
        num_stages: Software-pipelining depth. FLA hardcodes 3.
        use_qk_l2norm_in_kernel: Whether the kernel normalizes q and k.
        out: Optional ``(o, final_state)`` pair to write into, so a benchmark
            loop does not allocate on every call.

    Returns:
        A tuple ``(o, final_state, compiled)``.
    """
    q, k, v = x["q"], x["k"], x["v"]
    b, t, h, d_k = q.shape
    hv, d_v = v.shape[2], v.shape[-1]

    bk = triton.next_power_of_2(d_k)
    bv = BV if BV is not None else min(8, triton.next_power_of_2(d_v))
    nv = triton.cdiv(d_v, bv)

    if out is None:
        o = torch.empty_like(v)
        final_state = q.new_empty(b, hv, d_k, d_v, dtype=torch.float32)
    else:
        o, final_state = out

    compiled = fused_recurrent_gated_delta_rule_fwd_kernel[(nv, b * hv)](
        q=q, k=k, v=v,
        g=x["g"], gk=None, gv=None,
        beta=x["beta"], A_log=None, dt_bias=None,
        o=o, h0=x["initial_state"], ht=final_state,
        cu_seqlens=None,
        scale=d_k ** -0.5,
        T=t, H=h, HV=hv, K=d_k, V=d_v, BK=bk, BV=bv,
        IS_BETA_HEADWISE=x["beta"].ndim != v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        APPLY_BETA_SIGMOID=False,
        ALLOW_NEG_EIGVAL=False,
        STATE_V_FIRST=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, final_state, compiled


def decode_bytes(batch, dtype):
    """Bytes moved by one decode step across all heads of one GDN layer.

    The state term is exact and dominant: the incoming state is read once and
    the outgoing state written once, both fp32. The activation terms are the
    single token's ``q``, ``k``, ``v``, ``o``, ``beta``, and ``g``.

    Args:
        batch: Number of sequences.
        dtype: Activation dtype.

    Returns:
        Total bytes read plus written.
    """
    act = torch.empty((), dtype=dtype).element_size()
    fp32 = 4
    h, hv, d_k, d_v = qwen35.N_K_HEADS, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V

    state = 2 * batch * hv * d_k * d_v * fp32          # read h0, write ht
    qk = 2 * batch * h * d_k * act                     # read q, read k
    vo = 2 * batch * hv * d_v * act                    # read v, write o
    gates = 2 * batch * hv * fp32                      # read beta, read g
    return state + qk + vo + gates


def decode_flops(batch):
    """Arithmetic in one decode step, for the compute-intensity comparison.

    Per value head: read the current prediction ``k S`` (``2 d_k d_v``), apply
    the decay (``d_k d_v``), write the rank-1 correction (``2 d_k d_v``), and
    read out ``q S`` (``2 d_k d_v``). Seven multiply-adds worth of traffic per
    state element, against 8 bytes of state moved per element, which is why this
    kernel is bandwidth bound.

    Args:
        batch: Number of sequences.

    Returns:
        Approximate floating-point operations per decode step.
    """
    return 7 * batch * qwen35.N_V_HEADS * qwen35.D_K * qwen35.D_V


def prefill_bytes(batch, seq_len, dtype):
    """Bytes moved by a chunkwise prefill of ``seq_len`` tokens.

    Counts the activation streams, which grow with ``seq_len``, plus the two
    state touches, which do not. Intermediate ``W`` and ``U`` traffic between
    FLA's staged kernels is not counted, so this is a lower bound and the
    reported GB/s is correspondingly conservative.

    Args:
        batch: Number of sequences.
        seq_len: Tokens per sequence.
        dtype: Activation dtype.

    Returns:
        Total bytes read plus written, as a lower bound.
    """
    act = torch.empty((), dtype=dtype).element_size()
    fp32 = 4
    h, hv, d_k, d_v = qwen35.N_K_HEADS, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V

    qk = 2 * batch * seq_len * h * d_k * act
    vo = 2 * batch * seq_len * hv * d_v * act
    gates = 2 * batch * seq_len * hv * fp32
    state = 2 * batch * hv * d_k * d_v * fp32
    return qk + vo + gates + state


def prefill_matmul_flops(batch, seq_len, chunk=64):
    """Dominant matmul FLOPs in a chunkwise prefill.

    Counts the six large matmuls of the chunkwise algorithm and nothing else,
    so it under-reports slightly. With ``C`` the chunk size and ``NC`` the
    number of chunks, per batch and value head:

    1. ``A = tril(diag(beta) K K^T)``    ``NC * 2 C^2 d_k``
    2. ``W = T_wy diag(beta) K``         ``NC * 2 C^2 d_k``
    3. ``U = T_wy diag(beta) V``         ``NC * 2 C^2 d_v``
    4. ``tril(Q K^T)``                   ``NC * 2 C^2 d_k``
    5. ``tril(Q K^T) U'``                ``NC * 2 C^2 d_v``
    6. ``Q S`` and ``K^T U'``            ``2 * T * 2 d_k d_v``

    The triangular solve itself is not a matmul and is excluded.

    Args:
        batch: Number of sequences.
        seq_len: Tokens per sequence.
        chunk: Chunk size FLA uses. 64 is its default.

    Returns:
        Approximate floating-point operations for the prefill.
    """
    hv, d_k, d_v = qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V
    nc = triton.cdiv(seq_len, chunk)
    per_head = nc * 2 * chunk * chunk * (3 * d_k + 2 * d_v)
    per_head += 2 * seq_len * 2 * d_k * d_v
    return batch * hv * per_head


def gdn_decode_ceiling_tok_s(ms_per_layer, n_layers=qwen35.N_GDN_LAYERS):
    """Convert one layer's decode latency into a whole-model upper bound.

    This is a **ceiling**, not a prediction. It accounts only for the Gated
    DeltaNet layers and assumes everything else in the model is free: the eight
    softmax attention layers, all the weight matmuls, the width-4 causal
    convolution, normalization, and sampling. Real decode throughput will be
    well below it. Its use is as a target: no kernel-level improvement can push
    end-to-end tokens per second past this number.

    Args:
        ms_per_layer: Measured milliseconds for one GDN layer's decode step.
        n_layers: Number of Gated DeltaNet layers. 24 for Qwen3.5.

    Returns:
        Tokens per second.
    """
    return 1000.0 / (ms_per_layer * n_layers)


def _fmt(result, extra=""):
    """Format a BenchResult as one aligned table row."""
    parts = [f"{result.ms:9.4f} ms"]
    if result.gb_s is not None:
        parts.append(f"{result.gb_s:8.1f} GB/s ({result.pct_peak:5.1f}% of peak)")
    if result.tflop_s is not None:
        parts.append(f"{result.tflop_s:7.2f} TFLOP/s")
    if result.n_regs is not None:
        spill = "" if not result.n_spills else f"  SPILLS={result.n_spills}"
        parts.append(f"{result.n_regs:3d} regs, {result.lds_bytes:5d} B LDS{spill}")
    if extra:
        parts.append(extra)
    return " | ".join(parts)


def bench_decode(batch, dtype, warmup=50, rep=200):
    """Time one decode step through FLA's public API and its raw kernel.

    Both are measured. The public API is what Hugging Face actually calls, so it
    is the honest baseline. The raw launch is what carries the occupancy
    numbers, and comparing the two exposes FLA's Python wrapper overhead, which
    at ``T = 1`` is not negligible.

    Args:
        batch: Number of sequences.
        dtype: Activation dtype.
        warmup: do_bench warmup iterations.
        rep: do_bench measured iterations.

    Returns:
        A pair of :class:`BenchResult`, ``(via_api, via_raw_launch)``.
    """
    x = make_gdn_inputs(batch, 1, dtype, seed=0)
    nbytes = decode_bytes(batch, dtype)
    flops = decode_flops(batch)

    api = benchmark(
        lambda: fused_recurrent_gated_delta_rule(
            q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
            initial_state=x["initial_state"], output_final_state=True,
        ),
        bytes_moved=nbytes, flops=flops, warmup=warmup, rep=rep,
    )

    out = (torch.empty_like(x["v"]),
           x["q"].new_empty(batch, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V, dtype=torch.float32))
    raw = benchmark(
        lambda: launch_fused_recurrent(x, out=out)[2],
        bytes_moved=nbytes, flops=flops, kernel="auto", warmup=warmup, rep=rep,
    )
    return api, raw


def bench_prefill(batch, seq_len, dtype, warmup=25, rep=100):
    """Time a chunkwise prefill of ``seq_len`` tokens.

    Args:
        batch: Number of sequences.
        seq_len: Prompt length.
        dtype: Activation dtype.
        warmup: do_bench warmup iterations.
        rep: do_bench measured iterations.

    Returns:
        A :class:`BenchResult`.
    """
    x = make_gdn_inputs(batch, seq_len, dtype, seed=1)
    return benchmark(
        lambda: chunk_gated_delta_rule(
            q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
            initial_state=x["initial_state"], output_final_state=True,
        ),
        bytes_moved=prefill_bytes(batch, seq_len, dtype),
        flops=prefill_matmul_flops(batch, seq_len),
        warmup=warmup, rep=rep,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--prompt", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rep", type=int, default=200)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    props = torch.cuda.get_device_properties(0)
    cfg = fla_launch_config()
    print(f"device : {props.name} ({props.gcnArchName}), "
          f"{props.multi_processor_count} WGPs, peak {PEAK_BANDWIDTH_GB_S:.0f} GB/s")
    print(f"model  : Qwen3.5 GDN, d_k=d_v={qwen35.D_K}, "
          f"{qwen35.N_K_HEADS} K heads / {qwen35.N_V_HEADS} V heads, "
          f"{qwen35.N_GDN_LAYERS} GDN layers of {qwen35.N_LAYERS}")
    print(f"dtype  : {args.dtype}, state fp32 "
          f"({qwen35.gdn_state_bytes(1) / 1e6:.2f} MB per layer per sequence)")
    print()
    print("FLA decode launch constants (hardcoded, never autotuned):")
    print(f"  BK={cfg['BK']}  BV={cfg['BV']}  NV={cfg['NV']}  "
          f"num_warps={cfg['num_warps']}  num_stages={cfg['num_stages']}")
    print(f"  grid = (NV, B * HV) = ({cfg['NV']}, B * {qwen35.N_V_HEADS}), "
          f"so batch 1 launches {cfg['NV'] * qwen35.N_V_HEADS} workgroups "
          f"across {props.multi_processor_count} WGPs")
    print()

    print("=" * 100)
    print("LAUNCH OVERHEAD FLOOR   the cost of dispatching ANY kernel on this system")
    print("=" * 100)
    overhead_ms = measure_launch_overhead(grid=512, warmup=args.warmup, rep=args.rep)
    for grid in (1, 512, 4096):
        ms = measure_launch_overhead(grid=grid, warmup=args.warmup, rep=args.rep)
        print(f"  empty kernel, grid={grid:<6d} {ms * 1000:7.2f} us")
    print(f"  -> every decode number below carries roughly {overhead_ms * 1000:.1f} us of")
    print("     dispatch cost that no kernel body can remove. The floor is set by the")
    print("     driver path of the current boot (WSL2's shim is several times native")
    print("     Linux). Judge a decode kernel on the work column, and judge end-to-end")
    print("     decode on how few launches it needs.")
    print()

    print("=" * 100)
    print("DECODE  (T=1, one GDN layer)   bandwidth-bound: GB/s is the headline")
    print("=" * 100)
    for batch in args.batch:
        api, raw = bench_decode(batch, dtype, args.warmup, args.rep)
        ceiling = gdn_decode_ceiling_tok_s(api.ms)
        work_ms = max(api.ms - overhead_ms, 1e-9)
        work_gb_s = decode_bytes(batch, dtype) / (work_ms / 1000.0) / 1e9
        print(f"B={batch:<3d} api  {_fmt(api)}")
        print(f"     raw  {_fmt(raw)}")
        print(f"     work {work_ms * 1000:7.2f} us after subtracting dispatch "
              f"({100 * overhead_ms / api.ms:4.1f}% of wall time was dispatch), "
              f"{work_gb_s:6.1f} GB/s ({100 * work_gb_s / PEAK_BANDWIDTH_GB_S:4.1f}% of peak)")
        print(f"     -> GDN-only decode ceiling: {ceiling:8.1f} tok/s "
              f"({qwen35.N_GDN_LAYERS} layers x {api.ms:.4f} ms), of which "
              f"{qwen35.N_GDN_LAYERS * overhead_ms * 1000:.0f} us/token is dispatch")
    print()

    print("=" * 100)
    print("PREFILL (chunk_gated_delta_rule)   compute-bound: TFLOP/s is the headline")
    print("=" * 100)
    for batch in args.batch[:2]:
        for seq_len in args.prompt:
            res = bench_prefill(batch, seq_len, dtype)
            tok_s = batch * seq_len / (res.ms / 1000.0)
            print(f"B={batch:<3d} T={seq_len:<6d} {_fmt(res, f'{tok_s/1e6:6.2f} Mtok/s/layer')}")


if __name__ == "__main__":
    main()
