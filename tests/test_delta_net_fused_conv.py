"""Tests for the QKV-fused width-4 causal conv kernels.

The kernels under test live in
``src/trkernels/kernels/deltanet/delta_net_fused_conv.py``: a prefill kernel
(time-tiled, stateless, zero left padding) and a decode kernel (single step
against a rolling cache). Design reference: ``conv_kernel_math.md`` at the
repo root. The model-side ground truth is the Transformers Qwen3.5 GDN layer,
which runs one depthwise causal conv over the fused ``[q | k | v]`` channel
block; this file's parity classes compare against FLA's Triton conv kernels
and Transformers' eager fallback directly.

Contract pinned by this file
----------------------------
1. Input is the fused projection output ``(B, T, HD)``, where
   ``HD = 2 * key_dim + value_dim`` (8192 at Qwen3.5 dimensions). The conv is
   depthwise: channels never mix.
2. Weight is ``(HD, W)`` with ``W = 4``, checkpoint-native layout
   (``conv1d.weight.squeeze(1)``). Tap ``W - 1`` multiplies the current
   token, tap 0 the oldest. There is no bias (Qwen3.5: ``conv_bias=False``).
3. ``USE_SILU`` applies ``y * sigmoid(y)`` in fp32 before the single rtne
   downcast, on all channels (q, k, and v alike, matching the model).
4. The cache is ``(B, HD, W)``, taps fastest, slot 0 oldest: the last ``W``
   **raw** (pre-SiLU) inputs including the most recent token. The cache is
   only ever moved, never computed, so every cache comparison here is
   bitwise (``torch.equal``); activation outputs get ``_frobenius_tol``.
5. Decode takes 2D ``(B, HD)`` input and writes into caller-provided
   ``qkv_out`` / ``cache_out``; ``cache_out`` may alias ``cache_in`` for the
   in-place update the HF cache wiring wants.
6. Prefill seeds the decode cache via ``return_cache=True`` (wrapper-side
   slice of the raw input).

The handoff invariant, prefill-then-decode equals one long prefill, is the
central test: it is what guarantees the two kernels implement one op and
that the cache seeding, tap order, and raw-vs-activated conventions all
agree end to end.
"""

import os
import sys

import pytest
import torch

from trkernels.kernels.deltanet.delta_net_fused_conv import (
    causal_conv_decode,
    causal_conv_prefill,
)
from trkernels.utils.qwen35 import D_K, D_V, N_K_HEADS, N_V_HEADS
from trkernels.utils.utils import _frobenius_err, _frobenius_tol

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdn_oracles import (  # noqa: E402
    causal_conv_decode_oracle,
    causal_conv_prefill_oracle,
    conv_cache_oracle,
)

DTYPES = [torch.float16, torch.bfloat16]
W = 4
# 2 * (16 * 128) + 32 * 128 = 8192, derived rather than retyped (qwen35.py's
# no-retyping rule): q and k each carry the key channels, v the value channels.
QWEN_HD = 2 * N_K_HEADS * D_K + N_V_HEADS * D_V

# T cells: {1, 2, 3} are shorter than the filter (window is mostly padding and
# the seeded cache is mostly zeros), 4 and 5 straddle W, 7 is ragged against
# the tiny BLOCK_T=4 tiling, 64/65/130 exercise exact-fit, one-past, and
# multi-tile-plus-ragged-tail against both tilings.
PREFILL_TS = [1, 2, 3, 4, 5, 7, 64, 65, 130]

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No ROCm/cuda device detected"
)


def _make_prefill_inputs(B, T, HD, dtype, seed=0, device="cuda"):
    """Random fused-QKV prefill inputs.

    Weights are scaled down so post-conv values stay in SiLU's interesting
    range rather than saturating, where an activation bug could hide.
    """
    torch.manual_seed(seed)
    x = torch.randn(B, T, HD, device=device, dtype=dtype)
    weight = 0.5 * torch.randn(HD, W, device=device, dtype=dtype)
    return x, weight


def _make_decode_inputs(B, HD, dtype, seed=0, device="cuda"):
    """Random decode-step inputs: one new token plus a full rolling cache."""
    torch.manual_seed(seed)
    x_t = torch.randn(B, HD, device=device, dtype=dtype)
    weight = 0.5 * torch.randn(HD, W, device=device, dtype=dtype)
    cache = torch.randn(B, HD, W, device=device, dtype=dtype)
    return x_t, weight, cache


def _decode(qkv_in, weight, cache_in, inplace=False, **kwargs):
    """Run the decode wrapper with allocated outputs.

    The decode contract is write-into-provided-buffers, so this helper
    allocates them and returns ``(qkv_out, cache_out)``. ``inplace=True``
    passes ``cache_in`` itself as ``cache_out``, the aliased form the HF
    cache wiring uses.
    """
    qkv_out = torch.empty_like(qkv_in)
    cache_out = cache_in if inplace else torch.empty_like(cache_in)
    causal_conv_decode(qkv_in, weight, cache_in, qkv_out, cache_out, **kwargs)
    return qkv_out, cache_out


# ---------------------------------------------------------------------------
# Prefill vs the fp32 oracle
# ---------------------------------------------------------------------------


@requires_gpu
@pytest.mark.parametrize("use_silu", [True, False])
@pytest.mark.parametrize("T", PREFILL_TS)
@pytest.mark.parametrize("B", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
def test_prefill_matches_oracle(dtype, B, T, use_silu):
    """Tiny channel count, tiny tiles: multi-tile, ragged tail, and T < W all
    get exercised without Qwen-sized tensors."""
    HD = 16
    x, weight = _make_prefill_inputs(B, T, HD, dtype, seed=T)
    ref = causal_conv_prefill_oracle(x, weight, use_silu=use_silu)
    out = causal_conv_prefill(x, weight, BLOCK_T=4, BLOCK_HD=16, USE_SILU=use_silu)
    err = _frobenius_err(out, ref)
    assert err < _frobenius_tol(dtype), f"rel err {err:.3e}"


@requires_gpu
def test_prefill_matches_oracle_default_tiles():
    """The default (BLOCK_T=64, BLOCK_HD=64) tiling at a ragged length."""
    dtype = torch.bfloat16
    x, weight = _make_prefill_inputs(2, 130, 128, dtype)
    ref = causal_conv_prefill_oracle(x, weight)
    out = causal_conv_prefill(x, weight)
    assert _frobenius_err(out, ref) < _frobenius_tol(dtype)


@requires_gpu
def test_prefill_qwen_shape():
    """The production shape: full 8192 fused channels."""
    dtype = torch.bfloat16
    x, weight = _make_prefill_inputs(2, 96, QWEN_HD, dtype)
    ref = causal_conv_prefill_oracle(x, weight)
    out = causal_conv_prefill(x, weight)
    assert _frobenius_err(out, ref) < _frobenius_tol(dtype)


@requires_gpu
def test_impulse_pins_tap_order():
    """A one-hot input reads the filter back in reverse tap order.

    This is the one test whose expected value is hand-built rather than
    oracle-computed, so it cannot pass by the kernel and the oracle agreeing
    on the same wrong convention. An impulse at token t0 must produce
    ``weight[:, 3]`` at t0 (current-token tap is the LAST column), then
    ``weight[:, 2]`` at t0+1, and so on. Per-channel-distinct integer weights
    (exactly representable in bf16) make every comparison exact and catch
    cross-channel mixing at the same time.
    """
    B, T, HD, t0 = 1, 12, 16, 5
    device = "cuda"
    x = torch.zeros(B, T, HD, device=device, dtype=torch.bfloat16)
    x[:, t0, :] = 1.0
    base = 8.0 * torch.arange(HD, device=device, dtype=torch.float32)
    taps = torch.arange(1, W + 1, device=device, dtype=torch.float32)
    weight = (base[:, None] + taps[None, :]).to(torch.bfloat16)  # ints < 256: exact

    out = causal_conv_prefill(x, weight, BLOCK_T=4, BLOCK_HD=16, USE_SILU=False)

    expected = torch.zeros_like(x)
    for d in range(W):
        if t0 + d < T:
            expected[:, t0 + d, :] = weight[:, W - 1 - d]
    assert torch.equal(out, expected)


# ---------------------------------------------------------------------------
# Cache seeding and wrapper contract
# ---------------------------------------------------------------------------


@requires_gpu
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 64, 65])
def test_prefill_cache_seeding(T):
    """``return_cache=True`` must hand back the last W raw tokens, bitwise.

    T in {1, 2, 3} checks the zero-left-padding of a prompt shorter than the
    filter. Raw means pre-SiLU: the cache holds input values, so bitwise
    equality against the oracle slice is the correct bar.
    """
    dtype = torch.bfloat16
    x, weight = _make_prefill_inputs(2, T, 16, dtype, seed=T)
    out, cache = causal_conv_prefill(
        x, weight, BLOCK_T=4, BLOCK_HD=16, return_cache=True
    )
    assert cache.shape == (2, 16, W)
    assert cache.dtype == dtype
    assert torch.equal(cache, conv_cache_oracle(x, W))
    # The conv output itself must be unaffected by requesting the cache.
    ref = causal_conv_prefill_oracle(x, weight)
    assert _frobenius_err(out, ref) < _frobenius_tol(dtype)


@requires_gpu
def test_prefill_wrapper_contract():
    """qkv_out=None allocates; non-contiguous input is rejected loudly."""
    dtype = torch.bfloat16
    x, weight = _make_prefill_inputs(1, 8, 64, dtype)

    out = causal_conv_prefill(x, weight, BLOCK_T=4, BLOCK_HD=16)
    assert out.shape == x.shape
    assert out.dtype == x.dtype

    noncontig = x[:, :, ::2]  # (1, 8, 32), channel stride 2
    with pytest.raises(AssertionError):
        causal_conv_prefill(noncontig, weight[:32], BLOCK_T=4, BLOCK_HD=16)


# ---------------------------------------------------------------------------
# Decode vs the fp32 oracle
# ---------------------------------------------------------------------------


@requires_gpu
@pytest.mark.parametrize("HD,BLOCK_HD", [(16, 16), (QWEN_HD, 64)])
@pytest.mark.parametrize("use_silu", [True, False])
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_matches_oracle(dtype, B, use_silu, HD, BLOCK_HD):
    x_t, weight, cache = _make_decode_inputs(B, HD, dtype, seed=B)
    y_ref, cache_ref = causal_conv_decode_oracle(x_t, weight, cache, use_silu=use_silu)

    y, cache_out = _decode(x_t, weight, cache, BLOCK_HD=BLOCK_HD, USE_SILU=use_silu)

    err = _frobenius_err(y, y_ref)
    assert err < _frobenius_tol(dtype), f"rel err {err:.3e}"
    assert torch.equal(cache_out, cache_ref)
    # Functional form: the incoming cache must not have been touched.
    _, _, cache_orig = _make_decode_inputs(B, HD, dtype, seed=B)
    assert torch.equal(cache, cache_orig)


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_two_steps_cache_stays_raw(dtype):
    """The cache must carry raw pre-SiLU values across steps.

    A kernel that writes activated values into its cache produces a correct
    y at step 1 (the activation of the output is correct; only the stored
    history is poisoned) and diverges at step 2. Two chained steps with
    bitwise cache checks make that bug impossible to miss.
    """
    B, HD = 2, 16
    x1, weight, cache0 = _make_decode_inputs(B, HD, dtype, seed=0)
    torch.manual_seed(1)
    x2 = torch.randn(B, HD, device="cuda", dtype=dtype)

    y1_ref, cache1_ref = causal_conv_decode_oracle(x1, weight, cache0)
    y2_ref, cache2_ref = causal_conv_decode_oracle(x2, weight, cache1_ref)

    y1, cache1 = _decode(x1, weight, cache0, BLOCK_HD=16)
    y2, cache2 = _decode(x2, weight, cache1, BLOCK_HD=16)

    assert torch.equal(cache1, cache1_ref)
    assert torch.equal(cache2, cache2_ref)
    tol = _frobenius_tol(dtype)
    assert _frobenius_err(y1, y1_ref) < tol
    assert _frobenius_err(y2, y2_ref) < tol


@requires_gpu
def test_decode_inplace_aliasing():
    """``cache_out is cache_in`` must give identical results to the
    functional form: each program reads its full cache tile before storing
    and slices are disjoint, so aliasing is documented as race-free. Both
    launches are deterministic, so y is compared bitwise too."""
    dtype = torch.bfloat16
    B, HD = 2, 16
    x_t, weight, cache = _make_decode_inputs(B, HD, dtype)

    y_fn, cache_fn = _decode(x_t, weight, cache.clone(), BLOCK_HD=16)

    cache_alias = cache.clone()
    y_ip, cache_ip = _decode(x_t, weight, cache_alias, inplace=True, BLOCK_HD=16)

    assert cache_ip is cache_alias
    assert torch.equal(y_ip, y_fn)
    assert torch.equal(cache_ip, cache_fn)


# ---------------------------------------------------------------------------
# The handoff invariant
# ---------------------------------------------------------------------------


@requires_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_handoff_prefill_then_decode_equals_long_prefill(dtype):
    """Prefill T tokens, decode two more; must match one prefill of T + 2.

    This is the design's central invariant (conv_kernel_math.md section 6):
    the two kernels implement one op, split at an arbitrary point. It fails
    if the seeding slice, the tap order, the shift direction, or the
    raw-vs-activated cache convention disagree between the kernels. The y
    comparison uses the activation tolerance because the two kernels may
    reduce the taps in different orders; the final cache is bitwise.
    """
    B, T, HD = 2, 37, 32
    x, weight = _make_prefill_inputs(B, T + 2, HD, dtype)
    tiles = dict(BLOCK_T=16, BLOCK_HD=16)

    y_full = causal_conv_prefill(x, weight, **tiles)

    y_prefix, cache = causal_conv_prefill(
        x[:, :T].contiguous(), weight, return_cache=True, **tiles
    )
    y_t1, cache = _decode(x[:, T].contiguous(), weight, cache, BLOCK_HD=16)
    y_t2, cache = _decode(x[:, T + 1].contiguous(), weight, cache, BLOCK_HD=16)

    tol = _frobenius_tol(dtype)
    assert _frobenius_err(y_prefix, y_full[:, :T]) < tol
    assert _frobenius_err(y_t1, y_full[:, T]) < tol
    assert _frobenius_err(y_t2, y_full[:, T + 1]) < tol
    assert torch.equal(cache, conv_cache_oracle(x, W))


# ---------------------------------------------------------------------------
# Parity against FLA's Triton conv kernels
# ---------------------------------------------------------------------------


def _fla_conv_or_skip():
    """Import FLA's conv ops or skip, mirroring test_fla_parity.py.

    FLA is installed in the trkernels venv but not everywhere this suite
    might run, so absence is a skip, not a failure.
    """
    try:
        from fla.modules.convolution import causal_conv1d, causal_conv1d_update
    except Exception as exc:  # pragma: no cover - import environment dependent
        pytest.skip(f"flash-linear-attention conv ops not importable: {exc}")
    return causal_conv1d, causal_conv1d_update


@requires_gpu
class TestFLAParity:
    """Direct comparison against FLA 0.5.2's conv kernels on the fused tensor.

    FLA's kernels are generic over the channel count, so they run on the
    fused [q | k | v] block directly; no per-tensor splitting is needed. The
    cache layout decision (B, HD, W) makes the cache comparison a direct
    ``torch.equal`` with no adapters.
    """

    def test_prefill_matches_fla(self):
        causal_conv1d, _ = _fla_conv_or_skip()
        dtype = torch.bfloat16
        x, weight = _make_prefill_inputs(2, 64, 128, dtype)

        # The exact call pattern of FLA's fused no-cache layer path.
        y_fla, _ = causal_conv1d(x=x, weight=weight, bias=None, activation="silu")
        y = causal_conv_prefill(x, weight)

        assert _frobenius_err(y, y_fla) < _frobenius_tol(dtype)

    def test_decode_matches_fla(self):
        _, causal_conv1d_update = _fla_conv_or_skip()
        dtype = torch.bfloat16
        B, HD = 2, 128
        x_t, weight, cache = _make_decode_inputs(B, HD, dtype)

        fla_cache = cache.clone()  # FLA updates its cache in place
        y_fla, fla_cache = causal_conv1d_update(
            x=x_t, cache=fla_cache, weight=weight, activation="silu"
        )
        y, cache_out = _decode(x_t, weight, cache, BLOCK_HD=64)

        assert _frobenius_err(y, y_fla) < _frobenius_tol(dtype)
        assert torch.equal(cache_out, fla_cache)


# ---------------------------------------------------------------------------
# Parity against the Transformers Qwen3.5 eager fallback
# ---------------------------------------------------------------------------


@requires_gpu
class TestHFParity:
    """Comparison against the exact code the in-situ baseline runs.

    On this machine ``is_causal_conv1d_available()`` is False, so the HF
    Qwen3.5 decode conv path is ``torch_causal_conv1d_update`` (eager cat +
    F.conv1d + silu). That function is the in-situ ground truth for Phase 3.
    It convs in bf16 where our kernel accumulates fp32, so y gets the
    activation tolerance; the cache is raw values and stays bitwise.
    """

    def test_decode_matches_hf_fallback(self):
        pytest.importorskip("transformers")
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            torch_causal_conv1d_update,
        )

        dtype = torch.bfloat16
        B, HD = 2, 128
        x_t, weight, cache = _make_decode_inputs(B, HD, dtype)

        hf_cache = cache.clone()  # HF updates its conv_state in place
        y_hf = torch_causal_conv1d_update(
            x_t.unsqueeze(-1),  # HF is channels-first: (B, HD, L=1)
            hf_cache,
            weight,
            None,
            "silu",
        )
        y, cache_out = _decode(x_t, weight, cache, BLOCK_HD=64)

        assert _frobenius_err(y, y_hf.squeeze(-1)) < _frobenius_tol(dtype)
        assert torch.equal(cache_out, hf_cache)
