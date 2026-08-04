"""Benchmark harness for RDNA3 Triton kernels.

A thin, reviewable wrapper around ``triton.testing.do_bench``. The two facts
that this module exists to get right (see CLAUDE.md and plan.md section 4.3):

1. ``do_bench`` returns MILLISECONDS, not seconds.
2. Decimal units only: GB is 1e9 bytes, TFLOP is 1e12 flops. No powers of two.

Throughput is derived, never timed differently from the latency: GB/s and
TFLOP/s are computed from the same single ``ms`` number, so they cannot drift.

The ~624 GB/s peak is COMPUTED from the GDDR6 spec of the RX 7800 XT (Navi 32),
not hardcoded, so the anchor is auditable. See ``PEAK_BANDWIDTH_GB_S`` below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# --------------------------------------------------------------------------- #
# Peak HBM bandwidth anchor, derived from the GDDR6 spec (plan.md section 1.6).
#
#   bandwidth = per_pin_data_rate * bus_width / 8
#
# RX 7800 XT: GDDR6 at 19.5 Gbps effective per pin on a 256-bit bus, giving
#   19.5e9 bits/s/pin * 256 pins / 8 bits/byte = 6.24e11 bytes/s = 624 GB/s.
# Memory-bound kernels are reported as a fraction of this (plan.md section 1.6,
# section 3 Phase 0). Decimal GB (1e9) per the benchmark conventions.
# --------------------------------------------------------------------------- #
GDDR6_DATA_RATE_GBPS = 19.5          # effective gigabits/s per pin
MEMORY_BUS_WIDTH_BITS = 256          # Navi 32 / RX 7800 XT memory bus

PEAK_BANDWIDTH_BYTES_S = GDDR6_DATA_RATE_GBPS * 1e9 * MEMORY_BUS_WIDTH_BITS / 8
PEAK_BANDWIDTH_GB_S = PEAK_BANDWIDTH_BYTES_S / 1e9   # ~= 624.0


@dataclass
class BenchResult:
    """One benchmark measurement.

    Attributes that do not apply to a given kernel are ``None``: a memory-bound
    kernel passes ``bytes_moved`` and gets ``gb_s`` / ``pct_peak``; a
    compute-bound kernel passes ``flops`` and gets ``tflop_s``; the occupancy
    fields are populated only when ``benchmark`` is given a ``kernel`` to read
    them from.
    """

    ms: float
    gb_s: Optional[float] = None
    pct_peak: Optional[float] = None
    tflop_s: Optional[float] = None
    n_regs: Optional[int] = None
    n_spills: Optional[int] = None
    lds_bytes: Optional[int] = None

    @property
    def spilling(self) -> bool:
        """True when the compiler spilled registers to scratch memory.

        On RDNA3 wave32 a nonzero spill count dominates every other effect worth
        tuning, so this is the first thing to check before attributing a
        slowdown to anything else (results/transpose_study.md section 1).
        """
        return bool(self.n_spills)

    def __str__(self) -> str:
        parts = [f"{self.ms:.4f} ms"]
        if self.gb_s is not None:
            parts.append(f"{self.gb_s:.1f} GB/s ({self.pct_peak:.1f}% of peak)")
        if self.tflop_s is not None:
            parts.append(f"{self.tflop_s:.2f} TFLOP/s")
        if self.n_regs is not None or self.n_spills is not None:
            occ = []
            if self.n_regs is not None:
                occ.append(f"{self.n_regs} regs")
            if self.n_spills is not None:
                occ.append(f"{self.n_spills} spills")
            if self.lds_bytes is not None:
                occ.append(f"{self.lds_bytes} B LDS")
            parts.append(", ".join(occ))
        return " | ".join(parts)


def gb_s_from_ms(bytes_moved: float, ms: float) -> float:
    """Bytes moved over a run of ``ms`` milliseconds, in decimal GB/s."""
    seconds = ms * 1e-3
    return bytes_moved / seconds / 1e9


def tflop_s_from_ms(flops: float, ms: float) -> float:
    """Flops over a run of ``ms`` milliseconds, in decimal TFLOP/s."""
    seconds = ms * 1e-3
    return flops / seconds / 1e12


def pct_of_peak(gb_s: float) -> float:
    """A GB/s figure as a percentage of the derived GDDR6 peak."""
    return 100.0 * gb_s / PEAK_BANDWIDTH_GB_S


def kernel_stats(compiled: object) -> Optional[dict]:
    """Pull register/spill/LDS counts off a Triton ``CompiledKernel``.

    These come from the compiler, not from a run, so they are exact rather than
    sampled. ``n_spills`` is the one to watch: it counts 32-bit scratch slots
    the register allocator could not keep in VGPRs, and on RDNA3 wave32 any
    nonzero value swamps the effects you would otherwise be tuning.

    Args:
        compiled: the object a Triton launch returns, i.e. the value of
            ``my_kernel[grid](...)``.

    Returns:
        ``{"n_regs", "n_spills", "lds_bytes"}``, or ``None`` if the object is
        not a compiled Triton kernel. Returning ``None`` rather than raising
        keeps this usable on a ``fn`` that wraps a torch op or a Triton
        autotuner, where there is no single kernel to report on.
    """
    if compiled is None:
        return None
    n_regs = getattr(compiled, "n_regs", None)
    n_spills = getattr(compiled, "n_spills", None)
    if n_regs is None and n_spills is None:
        return None
    metadata = getattr(compiled, "metadata", None)
    lds_bytes = getattr(metadata, "shared", None) if metadata is not None else None
    return {"n_regs": n_regs, "n_spills": n_spills, "lds_bytes": lds_bytes}


def benchmark(
    fn: Callable[[], object],
    *,
    bytes_moved: Optional[float] = None,
    flops: Optional[float] = None,
    kernel: object = None,
    **do_bench_kwargs,
) -> BenchResult:
    """Time ``fn`` and report latency plus the throughput that applies.

    Args:
        fn: a zero-arg callable that launches the kernel/op once.
        bytes_moved: total bytes read+written by one call. If given, the result
            carries ``gb_s`` and ``pct_peak``. Count every load and store
            (e.g. vector_add over n fp32 elements moves ``3 * n * 4`` bytes:
            read x, read y, write out -- plan.md Phase 0 metric).
        flops: total floating-point ops per call. If given, the result carries
            ``tflop_s`` (e.g. a matmul does ``2 * M * N * K``).
        kernel: where to read ``n_regs`` / ``n_spills`` / ``lds_bytes`` from.
            Leave as ``None`` to skip. Pass a compiled kernel (the value a
            Triton launch returns) to read them off it, or the string
            ``"auto"`` to call ``fn()`` once and read them off its return
            value. ``"auto"`` works when ``fn`` is the usual
            ``lambda: my_kernel[grid](...)``, since that lambda returns the
            compiled kernel; it costs one extra launch, and silently reports
            nothing when ``fn`` returns something else.
        **do_bench_kwargs: passed through to ``triton.testing.do_bench``
            (e.g. ``warmup``, ``rep``, ``quantiles``, ``return_mode``).

    The L2 flush is left at ``do_bench``'s default (on), which is what the
    benchmark conventions want for memory-bound GB/s: it measures cold DRAM,
    not a warm L2. Do not disable it for a ``bytes_moved`` run.

    Returns:
        A :class:`BenchResult`. ``ms`` is always present; throughput fields are
        present only for the metric(s) whose inputs were supplied, and the
        occupancy fields only when ``kernel`` was given.
    """
    # Imported lazily so importing the harness (and running the unit-conversion
    # tests) does not require a GPU / the ROCm Triton wheel.
    import triton

    stats = None
    if kernel is not None:
        stats = kernel_stats(fn() if kernel == "auto" else kernel)

    ms = triton.testing.do_bench(fn, **do_bench_kwargs)

    # do_bench returns a tuple/list when `quantiles` is requested; take the
    # first quantile (the median, by do_bench's convention).
    if isinstance(ms, (tuple, list)):
        ms = ms[0]

    return _make_result(float(ms), bytes_moved=bytes_moved, flops=flops,
                        **(stats or {}))


def _make_result(
    ms: float,
    *,
    bytes_moved: Optional[float] = None,
    flops: Optional[float] = None,
    n_regs: Optional[int] = None,
    n_spills: Optional[int] = None,
    lds_bytes: Optional[int] = None,
) -> BenchResult:
    """Assemble a :class:`BenchResult` from a measured ``ms`` and the counts.

    Split out from :func:`benchmark` so the unit conversions are testable
    without a GPU (tests/test_harness.py drives this directly).
    """
    gb_s = pct = tflop_s = None
    if bytes_moved is not None:
        gb_s = gb_s_from_ms(bytes_moved, ms)
        pct = pct_of_peak(gb_s)
    if flops is not None:
        tflop_s = tflop_s_from_ms(flops, ms)
    return BenchResult(ms=ms, gb_s=gb_s, pct_peak=pct, tflop_s=tflop_s,
                       n_regs=n_regs, n_spills=n_spills, lds_bytes=lds_bytes)


# --------------------------------------------------------------------------- #
# Plotting helper
# --------------------------------------------------------------------------- #
def _results_dir() -> str:
    import os

    # repo_root/results, with repo_root = three levels up from this file
    # (.../src/trkernels/bench/harness.py -> repo root).
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    return os.path.join(root, "results")


def plot_lines(
    x: Sequence[float],
    series: dict,
    *,
    filename: str,
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
    xlog2: bool = False,
    out_dir: Optional[str] = None,
) -> str:
    """Write a line plot to ``results/`` and return the path.

    Args:
        x: shared x values (e.g. sizes or sequence lengths).
        series: ``{label: y_values}``; each ``y_values`` aligns with ``x``.
        filename: output file name (``.png`` appended if absent).
        xlabel, ylabel, title: axis labels and optional title.
        xlog2: log-scale x axis in base 2 (natural for power-of-two sweeps).
        out_dir: override the destination directory (defaults to ``results/``).

    Matplotlib is imported lazily and uses the non-interactive ``Agg`` backend,
    so this is safe to call headless (WSL2, CI).
    """
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = out_dir or _results_dir()
    os.makedirs(out_dir, exist_ok=True)
    if not filename.endswith((".png", ".pdf", ".svg")):
        filename += ".png"
    path = os.path.join(out_dir, filename)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, ys in series.items():
        ax.plot(x, ys, marker="o", label=label)
    if xlog2:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
