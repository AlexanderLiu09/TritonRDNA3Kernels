"""Pin down exactly what FLA's Gated DeltaNet kernels compute.

This is the gate for Phase 0 of ``deltanet_plan.md``. The headline claim of that
plan is "beat FLA's ``fused_recurrent_gated_delta_rule`` on RDNA3". That claim is
only meaningful if our kernel computes the *same function* FLA does, so before
measuring anything we establish that our fp32 reference in ``gdn_oracles.py`` and
FLA's Triton kernels agree.

Every convention below is resolved by direct comparison against a running kernel,
not by reading FLA's source and trusting it:

1. Whether the output read is post-write, ``o_t = q_t S_t``, or pre-write,
   ``o_t = q_t S_{t-1}``. :func:`test_read_convention_is_post_write` decides this
   with a hand-built case whose answer differs between the two.
2. That ``g`` is a **log** decay, applied as ``exp(g)``, so ``g = 0`` is the
   ungated case.
3. What ``use_qk_l2norm_in_kernel`` normalizes, and whether ``scale`` is applied
   before or after that normalization.
4. That ``scale=None`` defaults to ``d_k ** -0.5``.
5. What ``state_v_first`` does to the state's axis order.
6. How grouped-query sharing maps 16 key heads onto 32 value heads.

A failure in this file means our understanding of the target is wrong, and every
downstream benchmark is measuring the wrong thing. It is deliberately the first
thing to run.

FLA is an optional dependency here. It is installed in the ``trkernels`` venv but
not in ``sam-poc``, so every test skips cleanly when it is absent.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

from trkernels.utils.utils import _frobenius_err, _frobenius_tol
from trkernels.utils import qwen35

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdn_oracles import (  # noqa: E402
    delta_net_decode_oracle,
    gated_delta_net_recurrent_oracle,
    gdn_recurrent_prefill_oracle,
)

DTYPES = [torch.float16, torch.bfloat16]
Ts = [1, 64, 129, 513]
BHs = [(1, 1), (2, 3)]
d_ks = [64, 128]

# The recurrent state gets a much tighter bound than the activations. Both FLA's
# fused_recurrent kernel and the oracle accumulate the state in fp32 from the
# same rounded inputs, so the only difference between them is summation order.
# Measured across fp32, fp16, and bf16 inputs at T in {64, 513}, that error sits
# at 1.4e-7 and does not move with the input dtype at all. 1e-4 leaves three
# orders of magnitude of headroom while still catching a real regression.
RECURRENT_STATE_TOL = 1e-4

# The chunkwise path is the documented exception. It downcasts the WY factors to
# 16 bits for its matmuls, so unlike the recurrent path its state error does
# track the input dtype: measured 7e-7 at fp32, 3e-4 at fp16, and 3e-3 at bf16,
# roughly 100x the recurrent path at the same dtype. That is precision, not a
# different function, which the fp32 row proves. It is also why
# deltanet_plan.md's warning about error compounding across 24 GDN layers is
# aimed at the prefill path rather than at decode.

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No ROCm/cuda device detected"
)


def _fla_or_skip():
    """Import FLA's gated delta rule entry points, or skip the test.

    Returns:
        A tuple ``(fused_recurrent_gated, fused_recurrent, chunk_gated)``.
    """
    try:
        from fla.ops.delta_rule import fused_recurrent_delta_rule
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )
    except ImportError as exc:
        pytest.skip(
            "flash-linear-attention is not importable in this interpreter "
            f"({exc}). It is installed in the `trkernels` venv; `sam-poc` does "
            "not have it."
        )
    return fused_recurrent_gated_delta_rule, fused_recurrent_delta_rule, chunk_gated_delta_rule


def _make_inputs(B, T, H, HV, d_k, d_v, dtype, seed=0, gated=True, device="cuda"):
    """Build a realistic GDN input set in the ``(B, T, H, d)`` layout.

    ``k`` is L2-normalized and ``beta`` passes through a sigmoid because that is
    what the model actually produces, and an unnormalized ``k`` with ``beta > 1``
    makes the erase matrix expansive, which diverges over long sequences and
    would mask real errors behind numerical noise.

    Args:
        B, T, H, HV, d_k, d_v: Shape parameters. ``HV`` must be a multiple of ``H``.
        dtype: Activation dtype for ``q``, ``k``, ``v``.
        seed: Manual seed, so a failing case is reproducible.
        gated: Whether to return a log-decay ``g`` or ``None``.
        device: Torch device.

    Returns:
        A dict with keys ``q``, ``k``, ``v``, ``beta``, ``g``, ``initial_state``.
    """
    torch.manual_seed(seed)
    q = torch.randn(B, T, H, d_k, device=device, dtype=torch.float32)
    k = F.normalize(torch.randn(B, T, H, d_k, device=device, dtype=torch.float32), p=2, dim=-1)
    v = torch.randn(B, T, HV, d_v, device=device, dtype=torch.float32)
    beta = torch.randn(B, T, HV, device=device, dtype=torch.float32).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, device=device, dtype=torch.float32)) if gated else None
    h0 = torch.randn(B, HV, d_k, d_v, device=device, dtype=torch.float32)
    return {
        "q": q.to(dtype),
        "k": k.to(dtype),
        "v": v.to(dtype),
        "beta": beta,
        "g": g,
        "initial_state": h0,
    }


def _assert_matches(o_fla, s_fla, o_ref, s_ref, dtype, label, state_tol=RECURRENT_STATE_TOL):
    """Assert an FLA result matches the oracle, shape and structure first.

    The assertion order mirrors ``test_delta_net_WU.py``: shape, then finiteness,
    then magnitude. A shape or NaN failure names a different bug than a tolerance
    failure, so checking them separately keeps the message informative.

    Args:
        o_fla, s_fla: Output and final state from an FLA kernel.
        o_ref, s_ref: The same from :mod:`gdn_oracles`.
        dtype: Activation dtype, which sets the output tolerance.
        label: Prefix for failure messages, naming the case.
        state_tol: Relative Frobenius bound on the state. Defaults to the tight
            recurrent bound; the chunkwise path must pass a looser, dtype-scaled
            value and say why.
    """
    assert o_fla.shape == o_ref.shape, f"{label}: o shape {o_fla.shape} != {o_ref.shape}"
    assert s_fla.shape == s_ref.shape, f"{label}: S shape {s_fla.shape} != {s_ref.shape}"
    assert torch.isfinite(o_fla).all(), f"{label}: FLA produced non-finite outputs"
    assert torch.isfinite(s_fla).all(), f"{label}: FLA produced a non-finite state"

    o_err = float(_frobenius_err(o_fla.float(), o_ref.float()))
    s_err = float(_frobenius_err(s_fla.float(), s_ref.float()))
    o_tol = _frobenius_tol(dtype)
    assert o_err < o_tol, f"{label}: output rel Frobenius err {o_err:.3e} >= tol {o_tol:.1e}"
    assert s_err < state_tol, f"{label}: state rel Frobenius err {s_err:.3e} >= tol {state_tol:.1e}"


@requires_gpu
def test_read_convention_is_post_write():
    """FLA reads the state *after* the current token's write.

    Built so the two conventions give provably different answers. With
    ``beta = 1``, no decay, ``k = e_0`` and ``q = e_0``:

    1. The erase term ``I - k^T k`` zeroes row 0 of the incoming state.
    2. The write term ``k^T v`` puts ``v`` into row 0.
    3. So row 0 of ``S_t`` is exactly ``v``, while row 0 of ``S_{t-1}`` is
       whatever the initial state held there.

    Reading with ``q = e_0`` therefore returns ``v`` under the post-write
    convention and the initial state's row 0 under the pre-write convention. The
    two are made unequal by construction.
    """
    fused_recurrent_gated, _, _ = _fla_or_skip()
    dev, d = "cuda", 4

    q = torch.zeros(1, 1, 1, d, device=dev, dtype=torch.float32)
    k = torch.zeros(1, 1, 1, d, device=dev, dtype=torch.float32)
    q[0, 0, 0, 0] = 1.0
    k[0, 0, 0, 0] = 1.0
    v = torch.tensor([[[[10.0, 20.0, 30.0, 40.0]]]], device=dev)
    beta = torch.ones(1, 1, 1, device=dev, dtype=torch.float32)
    g = torch.zeros(1, 1, 1, device=dev, dtype=torch.float32)

    h0 = torch.zeros(1, 1, d, d, device=dev, dtype=torch.float32)
    h0[0, 0, 0] = torch.tensor([-1.0, -2.0, -3.0, -4.0], device=dev)

    post_write = v[0, 0, 0]
    pre_write = h0[0, 0, 0]
    assert not torch.allclose(post_write, pre_write), "test case failed to separate the conventions"

    o, _ = fused_recurrent_gated(
        q=q, k=k, v=v, g=g, beta=beta, scale=1.0,
        initial_state=h0, output_final_state=True,
    )
    got = o[0, 0, 0].float()

    assert torch.allclose(got, post_write, atol=1e-4), (
        f"FLA returned {got.tolist()}. Expected the post-write read "
        f"{post_write.tolist()}; the pre-write read would be {pre_write.tolist()}. "
        "If this fails, gdn_oracles.py and deltanet_plan.md section 3 both have "
        "the convention backwards and the chunkwise tril must become strict."
    )


@requires_gpu
def test_zero_gate_equals_ungated():
    """``g = 0`` reproduces ungated DeltaNet, confirming ``g`` is a log decay.

    If ``g`` were the decay factor itself rather than its logarithm, ``g = 0``
    would annihilate the state on every step instead of leaving it untouched.
    """
    fused_recurrent_gated, fused_recurrent, _ = _fla_or_skip()
    x = _make_inputs(2, 32, 2, 2, 64, 64, torch.float32, seed=3, gated=False)
    zero_g = torch.zeros(2, 32, 2, device="cuda", dtype=torch.float32)

    o_gated, s_gated = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=zero_g, beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_plain, s_plain = fused_recurrent(
        q=x["q"], k=x["k"], v=x["v"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    assert float(_frobenius_err(o_gated.float(), o_plain.float())) < 1e-4
    assert float(_frobenius_err(s_gated.float(), s_plain.float())) < 1e-4


@requires_gpu
def test_default_scale_is_inverse_sqrt_dk():
    """``scale=None`` means ``d_k ** -0.5``."""
    fused_recurrent_gated, _, _ = _fla_or_skip()
    d_k = 64
    x = _make_inputs(1, 16, 2, 2, d_k, 64, torch.float32, seed=5)

    o_default, _ = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"], scale=None,
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_explicit, _ = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"], scale=d_k ** -0.5,
        initial_state=x["initial_state"], output_final_state=True,
    )
    assert torch.allclose(o_default.float(), o_explicit.float(), atol=1e-5)


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("T", Ts)
@pytest.mark.parametrize("B,H", BHs)
def test_fused_recurrent_gated_matches_oracle(B, H, T, d_k, dtype):
    """FLA's gated decode kernel matches our fp32 reference."""
    fused_recurrent_gated, _, _ = _fla_or_skip()
    x = _make_inputs(B, T, H, H, d_k, d_k, dtype, seed=T + d_k)

    o_fla, s_fla = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"], initial_state=x["initial_state"],
    )
    _assert_matches(o_fla, s_fla, o_ref, s_ref, dtype, f"gated B{B} H{H} T{T} d{d_k}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("T", Ts)
def test_fused_recurrent_ungated_matches_oracle(T, dtype):
    """FLA's ungated DeltaNet decode kernel matches the ``g=None`` oracle."""
    _, fused_recurrent, _ = _fla_or_skip()
    x = _make_inputs(2, T, 3, 3, 64, 64, dtype, seed=T, gated=False)

    o_fla, s_fla = fused_recurrent(
        q=x["q"], k=x["k"], v=x["v"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=None, initial_state=x["initial_state"],
    )
    _assert_matches(o_fla, s_fla, o_ref, s_ref, dtype, f"ungated T{T}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_l2norm_in_kernel_matches_oracle(dtype):
    """``use_qk_l2norm_in_kernel`` normalizes q and k, and the scale lands after.

    Also checks the ordering explicitly: normalizing outside the kernel and
    passing the already-normalized tensors must give the same answer as asking
    the kernel to do it, which is only true if the scale is applied to the
    normalized query rather than the raw one.
    """
    fused_recurrent_gated, _, _ = _fla_or_skip()
    x = _make_inputs(2, 64, 2, 2, 64, 64, dtype, seed=11)
    # Deliberately un-normalize k so the flag has something to do.
    k_raw = (x["k"].float() * 3.0).to(dtype)

    o_in, s_in = fused_recurrent_gated(
        q=x["q"], k=k_raw, v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], k_raw, x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True,
    )
    _assert_matches(o_in, s_in, o_ref, s_ref, dtype, "l2norm-in-kernel")

    o_out, _ = fused_recurrent_gated(
        q=F.normalize(x["q"].float(), p=2, dim=-1).to(dtype),
        k=F.normalize(k_raw.float(), p=2, dim=-1).to(dtype),
        v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    err = float(_frobenius_err(o_in.float(), o_out.float()))
    assert err < _frobenius_tol(dtype), (
        f"normalizing inside vs outside the kernel disagree (err {err:.3e}), so "
        "`scale` is not applied to the normalized query"
    )


@requires_gpu
def test_state_v_first_transposes_the_state():
    """``state_v_first`` stores the state as ``(V, K)`` instead of ``(K, V)``."""
    fused_recurrent_gated, _, _ = _fla_or_skip()
    x = _make_inputs(2, 32, 2, 2, 64, 32, torch.float32, seed=17)

    _, s_kv = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
        state_v_first=False,
    )
    _, s_vk = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"].transpose(-1, -2).contiguous(),
        output_final_state=True, state_v_first=True,
    )
    assert s_kv.shape[-2:] == (64, 32), f"expected (K, V) got {tuple(s_kv.shape[-2:])}"
    assert s_vk.shape[-2:] == (32, 64), f"expected (V, K) got {tuple(s_vk.shape[-2:])}"
    err = float(_frobenius_err(s_vk.transpose(-1, -2).float(), s_kv.float()))
    assert err < 1e-4, f"state_v_first is not a plain transpose (err {err:.3e})"


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_gqa_head_sharing_matches_oracle(dtype):
    """16 key heads feeding 32 value heads, the real Qwen3.5 configuration.

    Confirms that FLA expands key heads by contiguous repetition, which is what
    :func:`gdn_oracles.repeat_kv_heads` assumes. An interleaved expansion would
    fail here.
    """
    fused_recurrent_gated, _, _ = _fla_or_skip()
    H, HV = qwen35.N_K_HEADS, qwen35.N_V_HEADS
    x = _make_inputs(1, 32, H, HV, qwen35.D_K, qwen35.D_V, dtype, seed=23)

    o_fla, s_fla = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"], initial_state=x["initial_state"],
    )
    _assert_matches(o_fla, s_fla, o_ref, s_ref, dtype, f"gqa H{H} HV{HV}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 4])
def test_qwen35_decode_step_matches_oracle(batch, dtype):
    """A single decode step at the exact Qwen3.5 dimensions.

    This is the shape the Phase 1 kernel has to get right, so it gets its own
    test rather than living inside a parametrized sweep.
    """
    fused_recurrent_gated, _, _ = _fla_or_skip()
    x = _make_inputs(
        batch, 1, qwen35.N_K_HEADS, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V, dtype, seed=29
    )

    o_fla, s_fla = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    o_ref, s_ref = delta_net_decode_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"],
        initial_state=x["initial_state"], use_qk_l2norm=True,
    )
    assert o_fla.shape == (batch, 1, qwen35.N_V_HEADS, qwen35.D_V)
    assert s_fla.shape == (batch, qwen35.N_V_HEADS, qwen35.D_K, qwen35.D_V)
    _assert_matches(o_fla, s_fla, o_ref, s_ref, dtype, f"qwen decode B{batch}")


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("T", [64, 129, 513])
def test_chunk_matches_fused_recurrent(T, dtype):
    """FLA's prefill and decode paths agree with each other and with the oracle.

    This is the property ``deltanet_plan.md`` Phase 2 relies on: a chunkwise
    prefill and a looped recurrent prefill compute the same function, so a naive
    prefill can be swapped in without changing results.

    The chunkwise path is held to a looser, dtype-scaled state tolerance than the
    recurrent path. See the comment on :data:`RECURRENT_STATE_TOL` for the
    measurements behind that, and note the fp32 case there is what establishes
    the two paths really are the same function rather than merely close.
    """
    fused_recurrent_gated, _, chunk_gated = _fla_or_skip()
    x = _make_inputs(2, T, 2, 2, 64, 64, dtype, seed=T * 2)

    o_rec, s_rec = fused_recurrent_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_chunk, s_chunk = chunk_gated(
        q=x["q"], k=x["k"], v=x["v"], g=x["g"], beta=x["beta"],
        initial_state=x["initial_state"], output_final_state=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"], initial_state=x["initial_state"],
    )
    _assert_matches(o_rec, s_rec, o_ref, s_ref, dtype, f"recurrent T{T}")
    _assert_matches(
        o_chunk, s_chunk, o_ref, s_ref, dtype, f"chunk T{T}",
        state_tol=_frobenius_tol(dtype),
    )


@requires_gpu
@pytest.mark.parametrize("T", [1, 8, 64])
def test_oracle_prefill_loop_matches_batched(T):
    """Our own two oracle paths agree, independent of FLA.

    Looping the single-step decode oracle over a prompt must reproduce the
    batched recurrence exactly. This has no FLA dependency, so it still guards
    the oracle if FLA is unavailable or broken on this card.
    """
    x = _make_inputs(2, T, 2, 4, 32, 32, torch.float32, seed=31)
    o_batched, s_batched = gated_delta_net_recurrent_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"], initial_state=x["initial_state"],
    )
    o_loop, s_loop = gdn_recurrent_prefill_oracle(
        x["q"], x["k"], x["v"], x["beta"], g=x["g"], initial_state=x["initial_state"],
    )
    assert torch.equal(o_batched, o_loop), "prefill-by-decode-loop diverged from the recurrence"
    assert torch.equal(s_batched, s_loop), "prefill-by-decode-loop state diverged"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FLA parity summary at Qwen3.5 dims")
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--T", type=int, default=1)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    fused_recurrent_gated, _, chunk_gated = _fla_or_skip()

    inputs = _make_inputs(
        args.B, args.T, qwen35.N_K_HEADS, qwen35.N_V_HEADS,
        qwen35.D_K, qwen35.D_V, dtype, seed=0,
    )
    o_fla, s_fla = fused_recurrent_gated(
        q=inputs["q"], k=inputs["k"], v=inputs["v"], g=inputs["g"], beta=inputs["beta"],
        initial_state=inputs["initial_state"], output_final_state=True,
    )
    o_ref, s_ref = gated_delta_net_recurrent_oracle(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"],
        g=inputs["g"], initial_state=inputs["initial_state"],
    )
    print(f"shapes: o {tuple(o_fla.shape)}  S {tuple(s_fla.shape)}")
    print(f"o rel Frobenius err : {float(_frobenius_err(o_fla.float(), o_ref.float())):.3e} "
          f"(tol {_frobenius_tol(dtype):.1e})")
    print(f"S rel Frobenius err : {float(_frobenius_err(s_fla.float(), s_ref.float())):.3e} "
          f"(tol {RECURRENT_STATE_TOL:.1e})")
