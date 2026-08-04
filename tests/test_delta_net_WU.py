"""WY-representation oracles and tests in FLA's (B, T, H, ...) layout.

Migration of the former (B, H, T, ...) file, which is preserved verbatim as
`legacy_bhtd_delta_net_WU.py`. The layout migration came first because every
later step is checked against these oracles.

The math and notation follow `deltanet_plan.md` section 3, which carries the
chunkwise derivation (A, T_wy, W, U, and the -W S_0 term) and the pre-write
versus post-write note. Earlier revisions of this file cited a `phase4b_plan.md`
that does not exist in the tree or in git history; those references have been
repointed here. Two names collide in the source material and are kept apart:

1. `T` is the sequence length. The paper's WY transform matrix (I + A)^-1 is
   `T_wy` in this file, never `T`.
2. `A` is only ever the strictly-lower-triangular matrix, never its inverse.
   FLA reuses one Python name for both; we do not.

Layout contract (this file is the authority; it matches FLA's own layout):

1. q, k, v, w, u:  (B, T, H, d).  Row stride within one head is H * d, not d.
2. beta:           (B, T, H).
3. A and T_wy:     (B, T_pad, H, CHUNK_SIZE), fp32.
4. S:              (B, H, d_k, d_v).  Not indexed by T, so it does not move.
5. o:              (B, T, H, d_v).

Two changes relative to the legacy file that are NOT layout, both deliberate:

1. Sign of A. FLA stores A = tril(diag(beta) K K^T, -1) with no negation
   (`fla/ops/common/chunk_scaled_dot_kkt.py`: `b_A *= b_b[:, None]`, then a
   `tl.where` mask, no minus), and `solve_tril` negates internally
   (`fla/ops/utils/solve_tril.py`: `b_A = -b_A`) before summing powers, so it
   returns (I + A)^-1. The legacy oracle instead stored A already negated and
   inverted (I - A). Same T_wy, opposite A. This file uses FLA's convention,
   because an eventual swap needs our buffers to be interchangeable with FLA's.
   The A-construction kernel therefore drops the leading minus it currently has.
2. `compute_WU_oracle` now returns `T_wy` built from (I + A), matching the
   `solve_tril` contract our own solve kernel has to satisfy in step 3.

Divergence from FLA still present, flagged rather than fixed: FLA allocates A
as exactly (B, T, H, BT) and stores only valid rows, while we pad the row axis
to T_pad = cdiv(T, CHUNK_SIZE) * CHUNK_SIZE. That is the existing kernel's
convention and the tests below check it. It only matters if an FLA-allocated A
is ever handed to one of our kernels, or vice versa.
"""

import os
import sys
import torch
from trkernels.kernels.deltanet.delta_net_WU import compute_KKT
from trkernels.utils.utils import (_frobenius_err, _frobenius_tol, shape_check)
import pytest
import argparse
import torch.nn.functional as F
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from legacy_bhtd_delta_net_oracles import delta_net_reccurent_oracle
import legacy_bhtd_delta_net_WU as legacy


def _to_bhtc(x: torch.Tensor) -> torch.Tensor:
    """(B, T, H, ...) -> (B, H, T, ...), the layout the legacy oracles want.

    Contiguous on the way out so the legacy code, which was written against
    contiguous inputs, is exercised the same way it always was.
    """
    return x.transpose(1, 2).contiguous()


def compute_WU_oracle(k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
                      CHUNK_SIZE: int = 64):
    """FP32 PyTorch reference for the WY factors (w, u) and both intermediates.

    Inputs are (B, T, H, d) for k and v and (B, T, H) for beta. Returns
    (w, u, A, T_wy). w and u are (B, T, H, d); A and T_wy are stacked along the
    row axis in the padded layout the kernel writes, shape
    (B, T_pad, H, CHUNK_SIZE) with T_pad = cdiv(T, CHUNK_SIZE) * CHUNK_SIZE.

        A_i    = tril(diag(beta_i) K_i K_i^T, -1)   strictly lower triangular
        T_wy_i = (I + A_i)^-1                       unit lower triangular

    Note the sign: FLA's convention, positive A inverted as (I + A). See the
    module docstring.

    Every matmul below is done in (B, H, rows, cols) order, because torch's
    batched matmul wants the two matrix axes trailing. The chunk is sliced out
    of the T axis (dim 1) first, then the head axis is moved forward, then the
    result is moved back. Those three `transpose(1, 2)` calls are the whole
    migration; nothing about the math changed.

    A tail chunk shorter than CHUNK_SIZE occupies only its leading
    actual_chunk_size rows and columns. A's remaining rows (up to T_pad) and
    columns (up to CHUNK_SIZE) stay zero, matching the zero padding the kernel
    gets from boundary_check="zero" loads.

    T_wy's padding convention follows from A's: inverting the zero-padded
    CHUNK_SIZE x CHUNK_SIZE block gives (I + 0)^-1 = I on the pad region, so the
    pad rows carry a 1 on their own diagonal and zeros elsewhere. That is what a
    kernel produces for free if it inverts the full padded block without
    special-casing the tail. It has no effect downstream, because
    W = T_wy diag(beta) K and U = T_wy diag(beta) V both have zero pad rows
    regardless: beta, K and V are all zero-padded there. If your kernel instead
    zeroes the pad diagonal, flip the `_pad_identity` block below.
    """
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    T_pad = triton.cdiv(T, CHUNK_SIZE) * CHUNK_SIZE

    w = torch.empty((B, T, H, d_k), device=v.device, dtype=torch.float32)
    u = torch.empty((B, T, H, d_v), device=v.device, dtype=torch.float32)
    A = torch.zeros((B, T_pad, H, CHUNK_SIZE), device=v.device, dtype=torch.float32)
    T_wy = torch.zeros((B, T_pad, H, CHUNK_SIZE), device=v.device, dtype=torch.float32)

    for chunk_start in range(0, T, CHUNK_SIZE):
            stop = min(T, chunk_start + CHUNK_SIZE)
            actual_chunk_size = stop - chunk_start
            I = torch.eye(actual_chunk_size, device=v.device).expand((B, H, actual_chunk_size,
                                                                      actual_chunk_size))
            # (B, chunk, H, d) -> (B, H, chunk, d): matrix axes must be trailing.
            k_chunk, v_chunk = [x[:, chunk_start:stop, :, :].transpose(1, 2).float()
                                for x in [k, v]]
            k_chunk_transpose = k_chunk.transpose(-1, -2)
            beta_chunk = beta[:, chunk_start:stop, :].transpose(1, 2).float()
            D = torch.diag_embed(beta_chunk)

            A_chunk = (D @ k_chunk @ k_chunk_transpose).tril_(-1)
            A[:, chunk_start:stop, :, :actual_chunk_size] = A_chunk.transpose(1, 2)

            T_chunk = torch.linalg.solve_triangular(I + A_chunk, I.contiguous(),
                                                    upper=False, unitriangular=True)
            T_wy[:, chunk_start:stop, :, :actual_chunk_size] = T_chunk.transpose(1, 2)

            TD = torch.linalg.solve_triangular((I + A_chunk), D, upper=False)

            w[:, chunk_start:stop, :, :] = (TD @ k_chunk).transpose(1, 2)
            u[:, chunk_start:stop, :, :] = (TD @ v_chunk).transpose(1, 2)

    # _pad_identity: pad rows of the tail chunk carry a 1 on their own diagonal.
    # The two index tensors are separated by a slice here, so torch moves the
    # advanced dimension to the front; assigning a scalar is unaffected.
    tail = T - (T_pad - CHUNK_SIZE)
    if tail < CHUNK_SIZE:
        pad = torch.arange(tail, CHUNK_SIZE, device=v.device)
        T_wy[:, (T_pad - CHUNK_SIZE) + pad, :, pad] = 1.0

    return w, u, A, T_wy


def reconstruct_from_WU(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        w: torch.Tensor, u: torch.Tensor, S: torch.Tensor = None,
                        CHUNK_SIZE: int = 64):
    """Manual chunkwise-parallel progression driven by the WY factors (w, u).

    Consumes w and u as given rather than recomputing them, so any error in
    compute_WU_oracle surfaces here. Per chunk, with R = U - W S:
        1. o_chunk = q S + tril(q K^T) R
        2. S_next  = S + K^T R
    Inputs q, k, v, w, u are (B, T, H, d); S is (B, H, d_k, d_v), which is not
    indexed by T and so keeps its old shape. Returns (o, S_final) with o in
    v's dtype and layout (B, T, H, d_v), S in fp32.
    """
    B, T, H, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty((B, T, H, d_v), device=v.device, dtype=torch.float32)

    if S is None:
        S_run = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S_run = S.float().clone()

    for chunk_start in range(0, T, CHUNK_SIZE):
        stop = min(T, chunk_start + CHUNK_SIZE)
        q_chunk, k_chunk = [x[:, chunk_start:stop, :, :].transpose(1, 2).float()
                            for x in [q, k]]
        w_chunk, u_chunk = [x[:, chunk_start:stop, :, :].transpose(1, 2).float()
                            for x in [w, u]]
        k_chunk_transpose = k_chunk.transpose(-1, -2)

        R = u_chunk - w_chunk @ S_run
        o_chunk = q_chunk @ S_run + (q_chunk @ k_chunk_transpose).tril_() @ R
        o[:, chunk_start:stop, :, :] = o_chunk.transpose(1, 2)
        S_run = S_run + k_chunk_transpose @ R

    return o.to(v.dtype), S_run


DTYPES = [torch.float16, torch.bfloat16]
CHUNK_SIZES = [16, 32, 64]
# Ts deliberately mixes exact multiples of every chunk size with ragged tails so
# the zero-padded final chunk is exercised.
Ts = [64, 129, 513, 1022, 2048]
BHs = [(1, 1), (2, 3)]
d_ks = [64, 128]


def _make_WU_inputs(B, T, H, d_k, d_v, dtype, seed=0):
    """Delta-net-shaped inputs in (B, T, H, d): L2-normalized k rows, beta in (0, 1).

    Normalization is over the head dimension, which is dim -1 in both layouts,
    so the migration does not touch it.
    """
    torch.manual_seed(seed)
    k = torch.randn((B, T, H, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, T, H, d_v), device="cuda", dtype=dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    beta = torch.sigmoid(torch.randn((B, T, H), device="cuda", dtype=torch.float32))
    return k, v, beta


def _first_bad_chunk(kernel_A, ref_A, CHUNK_SIZE, tol):
    """Return (chunk_index, relative Frobenius error) of the first chunk whose
    error exceeds tol, or None when every chunk is within tolerance.

    Both tensors are (B, T_pad, H, CHUNK_SIZE), so the chunk axis is dim 1.
    """
    T_pad = ref_A.shape[1]
    for chunk_idx, chunk_start in enumerate(range(0, T_pad, CHUNK_SIZE)):
        stop = chunk_start + CHUNK_SIZE
        ref_chunk = ref_A[:, chunk_start:stop, :, :]
        kernel_chunk = kernel_A[:, chunk_start:stop, :, :]
        denom = torch.norm(ref_chunk)
        if denom == 0:
            err = torch.norm(kernel_chunk - ref_chunk)
        else:
            err = torch.norm(kernel_chunk - ref_chunk) / denom
        if not (err < tol):
            return chunk_idx, err.item()
    return None


def _sign_hint(kernel_A, ref_A, tol):
    """Diagnostic string for the A test: does negating the kernel's A fix it?

    Cheap guard against the most likely single failure after this migration,
    which is an A-construction kernel still carrying the legacy leading minus.
    """
    flipped = _frobenius_err(-kernel_A, ref_A)
    if flipped < tol:
        return (f"  NOTE: negating the kernel's A gives err {flipped:.3e}, within "
                "tol. The kernel is still using the legacy "
                "A = tril(-diag(beta) K K^T, -1) sign; FLA's convention is positive "
                "and the negation belongs inside the solve.")
    return ""


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("CHUNK_SIZE", CHUNK_SIZES)
@pytest.mark.parametrize("B, H", BHs)
@pytest.mark.parametrize("T", Ts)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_compute_WU_A_matrix(B, H, T, d_k, CHUNK_SIZE, dtype):
    """The kernel's per-chunk A = tril(diag(beta) K K^T, -1) matches the oracle.

    Checks, in order: the padded layout (B, T_pad, H, CHUNK_SIZE), the strict
    lower-triangular structure within every chunk, the zero padding of the tail
    chunk, then the values themselves both globally and chunk by chunk.
    """
    d_v = d_k
    k, v, beta = _make_WU_inputs(B, T, H, d_k, d_v, dtype)

    _, _, ref_A, _ = compute_WU_oracle(k, v, beta, CHUNK_SIZE)
    kernel_A = compute_KKT(k, beta, CHUNK_SIZE)

    T_pad = triton.cdiv(T, CHUNK_SIZE) * CHUNK_SIZE
    assert kernel_A.shape == (B, T_pad, H, CHUNK_SIZE), (
        f"expected A of shape {(B, T_pad, H, CHUNK_SIZE)}, got {tuple(kernel_A.shape)}")
    assert not kernel_A.isnan().any(), "A contains nans"

    kernel_A = kernel_A.float()

    # 1. Strict lower triangle: entry (i_local, j) must be zero for j >= i_local,
    #    where i_local is the row index within its chunk. The row and column axes
    #    are dims 1 and 3 now, so the mask is applied to a (B, H, T_pad, C) view
    #    where they are adjacent; the transpose is a view, not a copy.
    local_rows = torch.arange(T_pad, device=kernel_A.device) % CHUNK_SIZE
    upper = torch.arange(CHUNK_SIZE, device=kernel_A.device)[None, :] >= local_rows[:, None]
    assert (kernel_A.transpose(1, 2)[:, :, upper] == 0).all(), (
        "A has nonzero entries on or above the per-chunk diagonal")

    # 2. Tail padding: rows past T and, within the tail chunk, columns past the
    #    actual chunk length must be zero.
    actual_tail = T - (T_pad - CHUNK_SIZE)
    if T_pad > T:
        assert (kernel_A[:, T:, :, :] == 0).all(), (
            f"rows {T}:{T_pad} of A are padding and must be zero")
    if actual_tail < CHUNK_SIZE:
        assert (kernel_A[:, T_pad - CHUNK_SIZE:, :, actual_tail:] == 0).all(), (
            f"columns {actual_tail}:{CHUNK_SIZE} of the tail chunk must be zero")

    # 3. Values, globally then per chunk so a failure names the bad chunk.
    tol = _frobenius_tol(dtype)
    err = _frobenius_err(kernel_A, ref_A)
    bad = _first_bad_chunk(kernel_A, ref_A, CHUNK_SIZE, tol)
    if bad is not None or not (err < tol):
        where = ("" if bad is None else
                 f"first bad chunk {bad[0]} (rows {bad[0] * CHUNK_SIZE}:"
                 f"{(bad[0] + 1) * CHUNK_SIZE}) with chunk err {bad[1]:.3e}, ")
        raise AssertionError(f"A mismatch: {where}global err {err:.3e}, "
                             f"tol {tol:.1e}{_sign_hint(kernel_A, ref_A, tol)}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("CHUNK_SIZE", CHUNK_SIZES)
@pytest.mark.parametrize("B, H", BHs)
@pytest.mark.parametrize("T", Ts)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_oracle_matches_legacy_layout(B, H, T, d_k, CHUNK_SIZE, dtype):
    """The migrated oracle equals the legacy (B, H, T, C) oracle on permuted inputs.

    This is the gate for the layout migration. The legacy oracle is
    known good, so it is the only independent witness that moving the head axis
    did not introduce a silent indexing bug, and it runs without any kernel.

    The comparison is exact up to reduction-order noise, so the tolerance is
    tight and dtype-independent: both oracles do identical fp32 arithmetic, and
    only the memory layout handed to torch's matmul differs.

    A is compared against the NEGATED legacy A, which is the sign change
    documented in the module docstring, not a bug.
    """
    d_v = d_k
    k, v, beta = _make_WU_inputs(B, T, H, d_k, d_v, dtype)

    w, u, A, T_wy = compute_WU_oracle(k, v, beta, CHUNK_SIZE)
    legacy_w, legacy_u, legacy_A, legacy_T = legacy.compute_WU_oracle(
        _to_bhtc(k), _to_bhtc(v), _to_bhtc(beta), CHUNK_SIZE)

    tol = 1e-6
    for name, got, ref in [("w", w, legacy_w.transpose(1, 2)),
                           ("u", u, legacy_u.transpose(1, 2)),
                           ("A", A, -legacy_A.transpose(1, 2)),
                           ("T_wy", T_wy, legacy_T.transpose(1, 2))]:
        assert got.shape == ref.shape, (
            f"{name}: migrated shape {tuple(got.shape)} != permuted legacy shape "
            f"{tuple(ref.shape)}")
        err = _frobenius_err(got, ref)
        assert err < tol, (
            f"{name} disagrees with the permuted legacy oracle: err {err:.3e}, "
            f"tol {tol:.1e}. Suspect the transpose(1, 2) placement, not the math.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--H", type=int, default=1)
    parser.add_argument("--T", type=int, default=2048)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--d_v", type=int, default=None, help="defaults to --d")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    d_v = args.d_v if args.d_v is not None else args.d
    qk_shape = (args.B, args.T, args.H, args.d)
    v_shape = (args.B, args.T, args.H, d_v)
    S_shape = (args.B, args.H, args.d, d_v)

    q = torch.randn(qk_shape, device="cuda", dtype=dtype)
    k = torch.randn(qk_shape, device="cuda", dtype=dtype)
    v = torch.randn(v_shape, device="cuda", dtype=dtype)

    beta = torch.sigmoid(torch.randn((args.B, args.T, args.H), device="cuda",
                                     dtype=torch.float32))
    q, k = [F.normalize(x, p=2, dim=-1).to(x.dtype) for x in [q, k]]

    S = torch.randn(S_shape, device="cuda", dtype=torch.float32)

    oracle_w, oracle_u, oracle_A, oracle_T = compute_WU_oracle(k, v, beta, args.chunk)
    shape_check(W=oracle_w, U=oracle_u, A=oracle_A, T_wy=oracle_T)

    # The recurrent oracle in test_naive_delta_net.py has not been migrated, so
    # it is fed (B, H, T, d) and its output is permuted back. That keeps this
    # comparison an end-to-end check of the migration rather than a tautology.
    reccur_o, reccur_S = delta_net_reccurent_oracle(_to_bhtc(q), _to_bhtc(k), _to_bhtc(v),
                                                    _to_bhtc(beta), S)
    reccur_o = reccur_o.transpose(1, 2)
    wu_o, wu_S = reconstruct_from_WU(q, k, v, oracle_w, oracle_u, S, args.chunk)

    shape_check(reccur_o=reccur_o, reccur_S=reccur_S, wu_o=wu_o, wu_S=wu_S)
    o_err, S_err = _frobenius_err(wu_o, reccur_o), _frobenius_err(wu_S, reccur_S)
    o_tol, S_tol = _frobenius_tol(dtype), 1e-4

    print(f"B={args.B} H={args.H} T={args.T} d_k={args.d} d_v={d_v} "
          f"chunk={args.chunk} {args.dtype}")
    print(f"O outputs match: {o_err < o_tol}  (err {o_err:.3e}, tol {o_tol:.1e})")
    print(f"S outputs match: {S_err < S_tol}  (err {S_err:.3e}, tol {S_tol:.1e})")
