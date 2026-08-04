"""Unit-conversion checks for the benchmark harness.

These are the numbers plan.md section 4.3 says to review by hand: the
ms-to-seconds conversion, the decimal-unit constants (1e9, 1e12), and the peak
bandwidth anchor. They run on CPU; no GPU or Triton wheel required.
"""

import math

import pytest

from trkernels.bench import harness


# --------------------------------------------------------------------------- #
# Peak bandwidth is derived from the GDDR6 spec, not hardcoded.
# --------------------------------------------------------------------------- #
def test_peak_bandwidth_matches_gddr6_spec():
    # 19.5 Gbps/pin * 256-bit bus / 8 bits/byte = 624 GB/s (decimal GB).
    assert harness.GDDR6_DATA_RATE_GBPS == 19.5
    assert harness.MEMORY_BUS_WIDTH_BITS == 256
    assert harness.PEAK_BANDWIDTH_BYTES_S == 19.5e9 * 256 / 8
    assert math.isclose(harness.PEAK_BANDWIDTH_GB_S, 624.0, rel_tol=1e-9)


# --------------------------------------------------------------------------- #
# GB/s: ms -> seconds, then decimal GB (1e9).
# --------------------------------------------------------------------------- #
def test_gb_s_from_ms_known_input():
    # Move 1 GB (1e9 bytes) in exactly 1 ms -> 1000 GB/s.
    assert math.isclose(harness.gb_s_from_ms(1e9, 1.0), 1000.0, rel_tol=1e-12)
    # Move 6e8 bytes in 1 ms -> 600 GB/s (vector_add of 5e7 fp32: 3*5e7*4).
    assert math.isclose(harness.gb_s_from_ms(3 * 5e7 * 4, 1.0), 600.0, rel_tol=1e-12)


def test_gb_s_ms_scaling_is_inverse():
    # Halving the time doubles the bandwidth for the same bytes.
    a = harness.gb_s_from_ms(1e9, 2.0)
    b = harness.gb_s_from_ms(1e9, 1.0)
    assert math.isclose(b, 2 * a, rel_tol=1e-12)


# --------------------------------------------------------------------------- #
# TFLOP/s: ms -> seconds, then decimal TFLOP (1e12).
# --------------------------------------------------------------------------- #
def test_tflop_s_from_ms_known_input():
    # 1e12 flops in 1 ms -> 1000 TFLOP/s.
    assert math.isclose(harness.tflop_s_from_ms(1e12, 1.0), 1000.0, rel_tol=1e-12)
    # A 1024^3 matmul (2*M*N*K flops) in 1 ms.
    n = 1024
    flops = 2 * n * n * n
    expected = flops / 1e-3 / 1e12  # seconds = 1e-3
    assert math.isclose(harness.tflop_s_from_ms(flops, 1.0), expected, rel_tol=1e-12)


# --------------------------------------------------------------------------- #
# pct_of_peak ties GB/s back to the derived anchor.
# --------------------------------------------------------------------------- #
def test_pct_of_peak():
    assert math.isclose(harness.pct_of_peak(harness.PEAK_BANDWIDTH_GB_S), 100.0, rel_tol=1e-12)
    assert math.isclose(harness.pct_of_peak(harness.PEAK_BANDWIDTH_GB_S / 2), 50.0, rel_tol=1e-12)


# --------------------------------------------------------------------------- #
# Result assembly: only the supplied metric(s) are populated.
# --------------------------------------------------------------------------- #
def test_make_result_memory_bound_only():
    r = harness._make_result(1.0, bytes_moved=1e9)
    assert math.isclose(r.gb_s, 1000.0, rel_tol=1e-12)
    assert math.isclose(r.pct_peak, harness.pct_of_peak(1000.0), rel_tol=1e-12)
    assert r.tflop_s is None


def test_make_result_compute_bound_only():
    r = harness._make_result(1.0, flops=1e12)
    assert math.isclose(r.tflop_s, 1000.0, rel_tol=1e-12)
    assert r.gb_s is None
    assert r.pct_peak is None


def test_make_result_both_metrics():
    r = harness._make_result(2.0, bytes_moved=1e9, flops=1e12)
    assert math.isclose(r.gb_s, 500.0, rel_tol=1e-12)
    assert math.isclose(r.tflop_s, 500.0, rel_tol=1e-12)


def test_benchresult_str_is_readable():
    r = harness._make_result(0.5, bytes_moved=1e9, flops=1e12)
    s = str(r)
    assert "ms" in s and "GB/s" in s and "TFLOP/s" in s and "peak" in s


# --------------------------------------------------------------------------- #
# Occupancy fields: extracted from the compiler, not measured. These run on CPU
# against a stand-in for a Triton CompiledKernel.
# --------------------------------------------------------------------------- #
class _FakeMetadata:
    shared = 16384


class _FakeCompiled:
    n_regs = 201
    n_spills = 0
    metadata = _FakeMetadata()


def test_kernel_stats_extracts_all_three():
    stats = harness.kernel_stats(_FakeCompiled())
    assert stats == {"n_regs": 201, "n_spills": 0, "lds_bytes": 16384}


def test_kernel_stats_returns_none_for_non_kernels():
    # A torch op or an autotuner has no single kernel to report on; the harness
    # must degrade to "no data" rather than raising.
    assert harness.kernel_stats(None) is None
    assert harness.kernel_stats(object()) is None
    assert harness.kernel_stats("not a kernel") is None


def test_kernel_stats_tolerates_missing_metadata():
    class NoMetadata:
        n_regs = 128
        n_spills = 4

    assert harness.kernel_stats(NoMetadata()) == {
        "n_regs": 128, "n_spills": 4, "lds_bytes": None
    }


def test_make_result_carries_occupancy_fields():
    r = harness._make_result(1.0, **harness.kernel_stats(_FakeCompiled()))
    assert r.n_regs == 201 and r.n_spills == 0 and r.lds_bytes == 16384
    assert r.gb_s is None and r.tflop_s is None


def test_spilling_property():
    assert harness._make_result(1.0, n_spills=42).spilling is True
    assert harness._make_result(1.0, n_spills=0).spilling is False
    # Unknown is not the same as zero, but it must not read as spilling.
    assert harness._make_result(1.0).spilling is False


def test_benchresult_str_includes_occupancy_only_when_known():
    plain = str(harness._make_result(0.5, bytes_moved=1e9))
    assert "regs" not in plain and "spills" not in plain

    full = str(harness._make_result(0.5, bytes_moved=1e9, n_regs=254,
                                    n_spills=42, lds_bytes=16384))
    assert "254 regs" in full and "42 spills" in full and "16384 B LDS" in full
    assert "GB/s" in full


# --------------------------------------------------------------------------- #
# Plotting helper writes a file into a destination of our choosing.
# --------------------------------------------------------------------------- #
def test_plot_lines_writes_file(tmp_path):
    pytest.importorskip("matplotlib")
    x = [1, 2, 4, 8]
    series = {"triton": [10, 20, 40, 80], "eager": [5, 9, 18, 35]}
    path = harness.plot_lines(
        x,
        series,
        filename="unit_test_plot",
        xlabel="size",
        ylabel="GB/s",
        title="harness self-test",
        xlog2=True,
        out_dir=str(tmp_path),
    )
    import os

    assert os.path.isfile(path)
    assert path.endswith(".png")
    assert os.path.getsize(path) > 0
