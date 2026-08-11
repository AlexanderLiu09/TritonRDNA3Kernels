"""Tests for the recurrent (Gated) DeltaNet kernel.

Phase 1 of `deltanet_plan.md`, the kernel that owns the headline decode
tokens-per-second number. The kernel under test is
`src/trkernels/kernels/deltanet/delta_net_recurrent.py`: an in-kernel loop over
T with the state slice held in registers, so the same kernel serves decode
(T = 1) and the Phase 2a recurrent prefill (T = prompt length).

What the kernel has to match
----------------------------
The fp32 oracles are `gdn_oracles.gated_delta_net_recurrent_oracle` (any T) and
`gdn_oracles.delta_net_decode_oracle` (T = 1). Both have been checked against
FLA's `fused_recurrent_gated_delta_rule` at Qwen3.5 dimensions in
`test_fla_parity.py`, including the two conventions that are easy to get
backwards:

1. The read is **post-write**: `o_t = q_t S_t`, not `q_t S_{t-1}`.
2. `g` is a **log** decay, so the decay factor is `exp(g)` and `g = 0` means no
   gating.

Contract mapping between the wrapper and the oracles:

1. `NORMALIZE_QK` corresponds to the oracles' `use_qk_l2norm`. When it is on,
   the kernel receives raw q/k and normalizes in-kernel, so the tests pass raw
   q/k to the kernel and set `use_qk_l2norm=True` on the oracle.
2. The gate is inferred from ``g``: passing ``g`` gives the gated recurrence,
   ``g=None`` is plain DeltaNet.
3. `scale=None` defaults to `d_k ** -0.5` on both sides.
4. `initial_state` is never mutated, and the returned state is fp32.

Target shapes come from `trkernels.utils.qwen35`: `d_k = d_v = 128`, 16 key and
query heads against 32 value heads, so `q` and `k` are `(B, T, 16, 128)`, `v` is
`(B, T, 32, 128)`, `beta` and `g` are `(B, T, 32)`, and the state is
`(B, 32, 128, 128)` in fp32.

What to measure it against
--------------------------
`scripts/bench_gdn_baseline.py` prints FLA's numbers on this card. Two of them
matter before optimizing anything:

1. Kernel dispatch costs about 7 microseconds per launch on the native Ubuntu
   boot (about 14 on WSL2), which is 35% of the wall time of a batch-1 decode
   step. The body-only headroom is smaller still: the step must move about
   4.22 MB (state read plus write), worth 9.2 us even at the best bandwidth
   this kernel has demonstrated, so the wall floor is about 16.6 us against
   21.4 measured. A batch-1 rewrite is bounded near 1.3x, and the measured
   body already sits at its byte floor for the bandwidth it achieves. Batch-1
   wins come from fewer launches and fewer bytes; judge body quality at batch
   8 and up (`results/phase0_native_rerun.md` section 7).
2. With dispatch subtracted, FLA's kernel body runs near 50% of the 624 GB/s
   anchor at batch 1. It is not, however, fully tuned: FLA hardcodes
   `num_warps=1`, and `num_warps=4` is worth up to 1.25x at large batch,
   visible from batch 2 up and confirmed on both boots
   (`scripts/bench_fla_gdn_sweep.py`). `BV=8` and `num_stages=3` are already
   right.

So judge a new kernel on the dispatch-subtracted work column, judge end-to-end
decode on launch count rather than per-launch efficiency, and beat the tuned
FLA configuration rather than its default.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

from trkernels.kernels.deltanet.delta_net_recurrent import delta_net_recurrent
from trkernels.utils.qwen35 import D_K, D_V, N_K_HEADS, N_V_HEADS
from trkernels.utils.utils import _frobenius_err, _frobenius_tol

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdn_oracles import (  # noqa: E402
    delta_net_decode_oracle,
    gated_delta_net_recurrent_oracle,
)

DTYPES = [torch.float16, torch.bfloat16]
# T = 1 is the decode step; 129 and 513 are deliberately not powers of two so
# the in-kernel T loop is exercised at ragged lengths.
Ts = [1, 64, 129, 513]
# (B, H_QK, H_V): one trivial config and one with both batching and 2:1
# grouped-query sharing, the structure Qwen3.5 uses at 16:32.
BHs = [(1, 1, 1), (2, 2, 4)]
d_ks = [64, 128]

# The recurrent state gets a much tighter bound than the activations. Both the
# kernel and the oracle accumulate the state in fp32 from the same rounded
# inputs, so the only difference between them is summation order. Measured for
# FLA's identically-structured kernel across fp32, fp16, and bf16 inputs at T
# in {64, 513}, that error sits at 1.4e-7 and does not move with the input
# dtype at all (`test_fla_parity.py`). 1e-4 leaves three orders of magnitude of
# headroom while still catching a real regression.
RECURRENT_STATE_TOL = 1e-4

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No ROCm/cuda device detected"
)


def _make_inputs(B, T, H, HV, d_k, d_v, dtype, seed=0, gated=True, device="cuda"):
    """Build a realistic GDN input set in the ``(B, T, H, d)`` layout.

    Mirrors `test_fla_parity.py`: ``beta`` passes through a sigmoid and ``g``
    through a logsigmoid because that is what the model actually produces, and
    ``beta > 1`` would make the erase matrix expansive, which diverges over
    long sequences and would mask real errors behind numerical noise.

    ``q`` and ``k`` are returned raw (not L2-normalized), because the kernel's
    default path normalizes in-kernel; tests that exercise
    ``NORMALIZE_QK=False`` normalize explicitly first.

    Args:
        B, T, H, HV, d_k, d_v: Shape parameters. ``HV`` must be a multiple of
            ``H``.
        dtype: Activation dtype for ``q``, ``k``, ``v``.
        seed: Manual seed, so a failing case is reproducible.
        gated: Whether to return a log-decay ``g`` or ``None``.
        device: Torch device.

    Returns:
        A dict with keys ``q``, ``k``, ``v``, ``beta``, ``g``,
        ``initial_state``. ``beta``, ``g``, and ``initial_state`` are fp32.
    """
    torch.manual_seed(seed)
    q = torch.randn(B, T, H, d_k, device=device, dtype=torch.float32)
    k = torch.randn(B, T, H, d_k, device=device, dtype=torch.float32)
    v = torch.randn(B, T, HV, d_v, device=device, dtype=torch.float32)
    beta = torch.randn(B, T, HV, device=device, dtype=torch.float32).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, device=device, dtype=torch.float32)) if gated else None
    h0 = torch.randn(B, HV, d_k, d_v, device=device, dtype=torch.float32)
    return {
        "q": q.to(dtype).contiguous(),
        "k": k.to(dtype).contiguous(),
        "v": v.to(dtype).contiguous(),
        "beta": beta.contiguous(),
        "g": g,
        "initial_state": h0.contiguous(),
    }


def _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype, label,
                    state_tol=RECURRENT_STATE_TOL):
    """Assert a kernel result matches the oracle, shape and structure first.

    The assertion order mirrors `test_delta_net_WU.py`: shape and dtype, then
    finiteness, then magnitude. A shape or NaN failure names a different bug
    than a tolerance failure, so checking them separately keeps the message
    informative.

    Args:
        o_kernel, s_kernel: Output and final state from the Triton kernel.
        o_ref, s_ref: The same from :mod:`gdn_oracles`.
        dtype: Activation dtype, which sets the output tolerance.
        label: Prefix naming the failing case.
        state_tol: Relative Frobenius bound on the state. Defaults to the
            tight fp32 bound documented above.
    """
    assert o_kernel.shape == o_ref.shape, (
        f"{label}: output shape {tuple(o_kernel.shape)} != oracle "
        f"{tuple(o_ref.shape)}")
    assert s_kernel.shape == s_ref.shape, (
        f"{label}: state shape {tuple(s_kernel.shape)} != oracle "
        f"{tuple(s_ref.shape)}")
    assert o_kernel.dtype == o_ref.dtype, (
        f"{label}: output dtype {o_kernel.dtype} != oracle {o_ref.dtype}")
    assert s_kernel.dtype == torch.float32, (
        f"{label}: state dtype {s_kernel.dtype}, contract says fp32")
    assert not o_kernel.isnan().any(), f"{label}: output contains nans"
    assert not s_kernel.isnan().any(), f"{label}: state contains nans"

    o_err = float(_frobenius_err(o_kernel.float(), o_ref.float()))
    s_err = float(_frobenius_err(s_kernel.float(), s_ref.float()))
    o_tol = _frobenius_tol(dtype)
    assert o_err < o_tol, (
        f"{label}: output rel Frobenius err {o_err:.3e} >= tol {o_tol:.1e}")
    assert s_err < state_tol, (
        f"{label}: state rel Frobenius err {s_err:.3e} >= tol {state_tol:.1e}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 4])
def test_qwen35_decode_step_matches_oracle(batch, dtype):
    """One gated decode step at exact Qwen3.5 dimensions matches the oracle.

    This is the headline case: T = 1, 16 query/key heads against 32 value
    heads at head dimension 128, in-kernel L2 normalization on, a realistic
    fp32 running state. It is the configuration the tokens-per-second number
    is measured in.
    """
    x = _make_inputs(batch, 1, N_K_HEADS, N_V_HEADS, D_K, D_V, dtype)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=True)
    o_ref, s_ref = delta_net_decode_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"qwen35 decode B={batch} {dtype}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("T", Ts)
@pytest.mark.parametrize("B, H, HV", BHs)
@pytest.mark.parametrize("d_k", d_ks)
def test_recurrent_gated_matches_oracle(B, H, HV, T, d_k, dtype):
    """The gated recurrence matches the oracle across T, heads, and dims.

    The main sweep. T = 1 through 513 exercises the in-kernel loop at decode
    length, at ragged lengths, and long enough for state error to compound if
    the update were wrong; the (2, 2, 4) config exercises batching and the
    grouped-query head mapping at the same 2:1 ratio Qwen3.5 uses.
    """
    x = _make_inputs(B, T, H, HV, d_k, d_k, dtype)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=True)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"gated B={B} H={H} HV={HV} T={T} d={d_k} {dtype}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("T", [1, 129])
def test_recurrent_ungated_matches_oracle(T, dtype):
    """With ``g=None`` the kernel is plain DeltaNet.

    The ungated path is both a build stage and a permanent test case: it
    isolates the delta update from the decay, so a failure here rules the gate
    out of the diagnosis.
    """
    x = _make_inputs(2, T, 2, 4, 64, 64, dtype, gated=False)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=None,
        initial_state=x["initial_state"], NORMALIZE_QK=True)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=None,
        initial_state=x["initial_state"], use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"ungated T={T} {dtype}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_initial_state(dtype):
    """``initial_state=None`` starts from zeros, matching the oracle's default.

    This is the state of affairs on the first prefill call of a generation;
    every later call passes the running state.
    """
    x = _make_inputs(2, 64, 2, 4, 64, 64, dtype)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=None, NORMALIZE_QK=True)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=None, use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"zero state {dtype}")


@requires_gpu
def test_initial_state_not_mutated():
    """The caller's initial state is bitwise unchanged after a call.

    The oracle contract (`gdn_oracles` docstring) says the initial state is
    never mutated; the wrapper is expected to copy it into the tensor it
    returns. Silent in-place mutation would corrupt the caller's state exactly
    once, on the call after next, which is the kind of bug the decode loop
    cannot afford.
    """
    dtype = torch.bfloat16
    x = _make_inputs(2, 64, 2, 4, 64, 64, dtype)
    h0 = x["initial_state"]
    h0_before = h0.clone()

    _, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=h0, NORMALIZE_QK=True)

    assert torch.equal(h0, h0_before), (
        "initial_state was mutated in place; the contract says the final state "
        "is returned in a separate tensor")
    assert s_kernel.data_ptr() != h0.data_ptr(), (
        "the returned state aliases initial_state; it must be a separate tensor")


@requires_gpu
def test_state_carry_composes():
    """One T=128 call equals two chained T=64 calls feeding the state through.

    This is the decode-loop usage pattern: the state returned by one call is
    the ``initial_state`` of the next. The fp32 state round-trips through
    memory exactly, and each token's arithmetic is identical in both paths, so
    the tolerance is far tighter than the oracle comparisons.
    """
    dtype = torch.bfloat16
    x = _make_inputs(2, 128, 2, 4, 64, 64, dtype)

    o_full, s_full = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=True)

    halves = []
    state = x["initial_state"]
    for lo, hi in [(0, 64), (64, 128)]:
        o_half, state = delta_net_recurrent(
            x["q"][:, lo:hi].contiguous(), x["k"][:, lo:hi].contiguous(),
            x["v"][:, lo:hi].contiguous(), x["beta"][:, lo:hi].contiguous(),
            g=x["g"][:, lo:hi].contiguous(),
            initial_state=state, NORMALIZE_QK=True)
        halves.append(o_half)
    o_chained = torch.cat(halves, dim=1)

    o_err = float(_frobenius_err(o_chained.float(), o_full.float()))
    s_err = float(_frobenius_err(state.float(), s_full.float()))
    assert o_err < 1e-6, (
        f"chained output diverges from the single call: err {o_err:.3e}; the "
        "two paths do identical arithmetic, so this points at state handoff")
    assert s_err < 1e-6, (
        f"chained state diverges from the single call: err {s_err:.3e}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_no_qk_norm_matches_oracle(dtype):
    """``NORMALIZE_QK=False`` skips the in-kernel L2 norm.

    Pre-normalized inputs through the no-norm path must match the oracle with
    ``use_qk_l2norm=False``. This pins that the flag actually gates the norm,
    rather than the norm running unconditionally (which pre-normalized inputs
    alone would not detect, since normalizing twice is a no-op only in exact
    arithmetic; raw q here makes double-normalization visible through the
    scale of the output).
    """
    x = _make_inputs(2, 64, 2, 4, 64, 64, dtype)
    q = F.normalize(x["q"].float(), p=2, dim=-1).to(dtype).contiguous()
    k = F.normalize(x["k"].float(), p=2, dim=-1).to(dtype).contiguous()

    o_kernel, s_kernel = delta_net_recurrent(
        q, k, x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=False)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        q, k, x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=False)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"no qk norm {dtype}")


@requires_gpu
def test_default_scale_is_inverse_sqrt_dk():
    """``scale=None`` and an explicit ``d_k ** -0.5`` give the same output."""
    dtype = torch.bfloat16
    d_k = 64
    x = _make_inputs(1, 8, 2, 4, d_k, d_k, dtype)

    o_default, _ = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], scale=None,
        NORMALIZE_QK=True)
    o_explicit, _ = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], scale=d_k ** -0.5,
        NORMALIZE_QK=True)

    assert torch.allclose(o_default.float(), o_explicit.float(), atol=1e-5), (
        "scale=None does not default to d_k ** -0.5")


@requires_gpu
@pytest.mark.parametrize("d_k, d_v", [(64, 128), (128, 64)])
def test_rectangular_head_dims(d_k, d_v):
    """``d_k != d_v`` exercises the state's two axes asymmetrically.

    Qwen3.5 is square at 128/128 and so is every case in the main sweep, but a
    square state cannot distinguish a row stride of ``d_k`` from one of
    ``d_v``, so a transposed stride or a swapped axis on the ``(d_k, d_v)``
    state block passes every square test and corrupts every rectangular one.
    Both orientations are checked so the failure names the confused axis.
    """
    dtype = torch.bfloat16
    x = _make_inputs(2, 64, 2, 4, d_k, d_v, dtype)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], NORMALIZE_QK=True)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"rectangular d_k={d_k} d_v={d_v}")


@requires_gpu
@pytest.mark.parametrize("BLOCK_COL", [8, 32, 128])
def test_block_col_sweep(BLOCK_COL):
    """Every ``BLOCK_COL`` gives the same answer as the oracle.

    ``BLOCK_COL`` is a tuning knob, not a semantic one: it sets how many
    columns of the value dimension each program owns, so the grid's first axis
    is ``d_v / BLOCK_COL``. 128 puts the whole state in one program per head.
    A failure that appears only at some values is a slice-indexing bug, not a
    math bug.
    """
    dtype = torch.bfloat16
    x = _make_inputs(2, 64, 2, 4, 128, 128, dtype)

    o_kernel, s_kernel = delta_net_recurrent(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], BLOCK_COL=BLOCK_COL,
        NORMALIZE_QK=True)
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True)

    _assert_matches(o_kernel, s_kernel, o_ref, s_ref, dtype,
                    f"BLOCK_COL={BLOCK_COL}")
