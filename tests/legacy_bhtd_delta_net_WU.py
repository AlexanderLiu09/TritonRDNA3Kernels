"""Superseded (B, H, T, C) version of the WY oracles and tests.

Kept verbatim, not deleted, for two reasons:

1. `test_delta_net_WU.py::test_oracle_matches_legacy_layout` imports
   `compute_WU_oracle` from here and checks the migrated (B, T, H, C) oracle
   against it on permuted tensors. That is the cross-check phase4b_plan.md
   section 7.4 asks for: the old oracle is known good, so it is the only
   independent witness that the migration did not introduce an indexing bug.
2. Nothing else in the repo has been proven to not want it yet.

Notes for whoever deletes this file:

1. The filename deliberately does not match pytest's `test_*.py` pattern, so
   `test_compute_WU_A_matrix` below is NOT collected. It is dead as a test the
   moment `compute_WU` is rewritten for the new layout, since it feeds the
   kernel (B, H, T, d) tensors.
2. `compute_WU_oracle` here returns A with the negation folded in
   (A = tril(-diag(beta) K K^T, -1), inverted as (I - A)^-1). The migrated
   oracle uses FLA's opposite convention. Both produce the same T. See the
   module docstring of `test_delta_net_WU.py`.
"""

import math
import os
import sys
import torch
from trkernels.bench.harness import benchmark
from trkernels.kernels.deltanet.delta_net_WU import compute_KKT
from trkernels.utils.utils import (_frobenius_err, _frobenius_tol, shape_check)
import pytest
import argparse
import itertools
import torch.nn.functional as F
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from legacy_bhtd_delta_net_oracles import delta_net_reccurent_oracle

def compute_WU_oracle(k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
                      CHUNK_SIZE: int = 64):
    """FP32 PyTorch reference for the WY factors (w, u) and both intermediates.

    Returns (w, u, A, T), where A and T are stacked along the row axis in the
    padded layout the kernel writes: shape (B, H, NC, CHUNK_SIZE) with
    NC = cdiv(N, CHUNK_SIZE) * CHUNK_SIZE.

        A_i = tril(-diag(beta_i) K_i K_i^T, -1)      strictly lower triangular
        T_i = (I - A_i)^-1                           unit lower triangular

    A tail chunk shorter than CHUNK_SIZE occupies only its leading
    actual_chunk_size rows and columns. A's remaining rows (up to NC) and
    columns (up to CHUNK_SIZE) stay zero, matching the zero padding the kernel
    gets from boundary_check="zero" loads.

    T's padding convention follows from A's: inverting the zero-padded
    CHUNK_SIZE x CHUNK_SIZE block gives (I - 0)^-1 = I on the pad region, so the
    pad rows carry a 1 on their own diagonal and zeros elsewhere. That is what a
    kernel produces for free if it inverts the full padded block without
    special-casing the tail. It has no effect downstream, because W = T diag(beta) K
    and U = T diag(beta) V both have zero pad rows regardless: beta, K and V are
    all zero-padded there. If your kernel instead zeroes the pad diagonal, flip
    the `_pad_identity` block below.
    """
    B, H, N, d_k = k.shape
    d_v = v.shape[-1]
    NC = triton.cdiv(N, CHUNK_SIZE) * CHUNK_SIZE

    w = torch.empty((B, H, N, d_k), device=v.device, dtype=torch.float32)
    u = torch.empty((B, H, N, d_v), device=v.device, dtype=torch.float32)
    A = torch.zeros((B, H, NC, CHUNK_SIZE), device=v.device, dtype=torch.float32)
    T = torch.zeros((B, H, NC, CHUNK_SIZE), device=v.device, dtype=torch.float32)

    for chunk_start in range(0, N, CHUNK_SIZE):
            stop = min(N, chunk_start + CHUNK_SIZE)
            actual_chunk_size = stop - chunk_start
            I = torch.eye(actual_chunk_size, device=v.device).expand((B, H, actual_chunk_size,
                                                                      actual_chunk_size))
            k_chunk, v_chunk = [x[:, :, chunk_start:stop, :].float() for x in [k, v]]
            k_chunk_transpose = k_chunk.transpose(-1, -2)
            beta_chunk = beta[:, :, chunk_start:stop].float()
            D = torch.diag_embed(beta_chunk)

            A_chunk = (-D @ k_chunk @ k_chunk_transpose).tril_(-1)
            A[:, :, chunk_start:stop, :actual_chunk_size] = A_chunk

            T_chunk = torch.linalg.solve_triangular(I - A_chunk, I.contiguous(),
                                                    upper=False, unitriangular=True)
            T[:, :, chunk_start:stop, :actual_chunk_size] = T_chunk

            TD = torch.linalg.solve_triangular((I - A_chunk), D, upper=False)

            w[:, :, chunk_start:stop, :] = TD @ k_chunk
            u[:, :, chunk_start:stop, :] = TD @ v_chunk

    # _pad_identity: pad rows of the tail chunk carry a 1 on their own diagonal.
    tail = N - (NC - CHUNK_SIZE)
    if tail < CHUNK_SIZE:
        pad = torch.arange(tail, CHUNK_SIZE, device=v.device)
        T[:, :, (NC - CHUNK_SIZE) + pad, pad] = 1.0

    return w, u, A, T

def reconstruct_from_WU(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        w: torch.Tensor, u: torch.Tensor, S: torch.Tensor = None,
                        CHUNK_SIZE: int = 64):
    """Manual chunkwise-parallel progression driven by the WY factors (w, u).

    Consumes w and u as given rather than recomputing them, so any error in
    compute_WU_oracle surfaces here. Per chunk, with R = U - W S:
        1. o_chunk = q S + tril(q K^T) R
        2. S_next  = S + K^T R
    Returns (o, S_final) with the same convention as the oracles in
    test_naive_delta_net.py: o in v's dtype, S in fp32.
    """
    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty((B, H, N, d_v), device=v.device, dtype=torch.float32)

    if S is None:
        S_run = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S_run = S.float().clone()

    for chunk_start in range(0, N, CHUNK_SIZE):
        stop = min(N, chunk_start + CHUNK_SIZE)
        q_chunk, k_chunk = [x[:, :, chunk_start:stop, :].float() for x in [q, k]]
        w_chunk, u_chunk = [x[:, :, chunk_start:stop, :].float() for x in [w, u]]
        k_chunk_transpose = k_chunk.transpose(-1, -2)

        R = u_chunk - w_chunk @ S_run
        o[:, :, chunk_start:stop, :] = q_chunk @ S_run + (q_chunk @ k_chunk_transpose).tril_() @ R
        S_run = S_run + k_chunk_transpose @ R

    return o.to(v.dtype), S_run


DTYPES = [torch.float16, torch.bfloat16]
CHUNK_SIZES = [16, 32, 64]
# Ns deliberately mixes exact multiples of every chunk size with ragged tails so
# the zero-padded final chunk is exercised.
Ns = [64, 129, 513, 1022, 2048]
BHs = [(1, 1), (2, 3)]
d_ks = [64, 128]


def _make_WU_inputs(B, H, N, d_k, d_v, dtype, seed=0):
    """Delta-net-shaped inputs: L2-normalized q/k rows and beta in (0, 1)."""
    torch.manual_seed(seed)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    beta = torch.sigmoid(torch.randn((B, H, N), device="cuda", dtype=torch.float32))
    return k, v, beta


def _first_bad_chunk(kernel_A, ref_A, CHUNK_SIZE, tol):
    """Return (chunk_index, relative Frobenius error) of the first chunk whose
    error exceeds tol, or None when every chunk is within tolerance."""
    NC = ref_A.shape[-2]
    for chunk_idx, chunk_start in enumerate(range(0, NC, CHUNK_SIZE)):
        stop = chunk_start + CHUNK_SIZE
        ref_chunk = ref_A[:, :, chunk_start:stop, :]
        kernel_chunk = kernel_A[:, :, chunk_start:stop, :]
        denom = torch.norm(ref_chunk)
        if denom == 0:
            err = torch.norm(kernel_chunk - ref_chunk)
        else:
            err = torch.norm(kernel_chunk - ref_chunk) / denom
        if not (err < tol):
            return chunk_idx, err.item()
    return None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("CHUNK_SIZE", CHUNK_SIZES)
@pytest.mark.parametrize("B, H", BHs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_compute_WU_A_matrix(B, H, N, d_k, CHUNK_SIZE, dtype):
    """The kernel's per-chunk A = tril(-diag(beta) K K^T, -1) matches the oracle.

    Checks, in order: the padded layout (B, H, NC, CHUNK_SIZE), the strict
    lower-triangular structure within every chunk, the zero padding of the tail
    chunk, then the values themselves both globally and chunk by chunk.
    """
    d_v = d_k
    k, v, beta = _make_WU_inputs(B, H, N, d_k, d_v, dtype)

    _, _, ref_A, _ = compute_WU_oracle(k, v, beta, CHUNK_SIZE)
    kernel_A = compute_KKT(k, beta, CHUNK_SIZE)

    NC = triton.cdiv(N, CHUNK_SIZE) * CHUNK_SIZE
    assert kernel_A.shape == (B, H, NC, CHUNK_SIZE), (
        f"expected A of shape {(B, H, NC, CHUNK_SIZE)}, got {tuple(kernel_A.shape)}")
    assert not kernel_A.isnan().any(), "A contains nans"

    kernel_A = kernel_A.float()

    # 1. Strict lower triangle: entry (i_local, j) must be zero for j >= i_local,
    #    where i_local is the row index within its chunk.
    local_rows = torch.arange(NC, device=kernel_A.device) % CHUNK_SIZE
    upper = torch.arange(CHUNK_SIZE, device=kernel_A.device)[None, :] >= local_rows[:, None]
    assert (kernel_A[:, :, upper] == 0).all(), (
        "A has nonzero entries on or above the per-chunk diagonal")

    # 2. Tail padding: rows past N and, within the tail chunk, columns past the
    #    actual chunk length must be zero.
    actual_tail = N - (NC - CHUNK_SIZE)
    if NC > N:
        assert (kernel_A[:, :, N:, :] == 0).all(), (
            f"rows {N}:{NC} of A are padding and must be zero")
    if actual_tail < CHUNK_SIZE:
        assert (kernel_A[:, :, NC - CHUNK_SIZE:, actual_tail:] == 0).all(), (
            f"columns {actual_tail}:{CHUNK_SIZE} of the tail chunk must be zero")

    # 3. Values, globally then per chunk so a failure names the bad chunk.
    tol = _frobenius_tol(dtype)
    err = _frobenius_err(kernel_A, ref_A)
    bad = _first_bad_chunk(kernel_A, ref_A, CHUNK_SIZE, tol)
    assert bad is None, (
        f"chunk {bad[0]} (rows {bad[0] * CHUNK_SIZE}:{(bad[0] + 1) * CHUNK_SIZE}) "
        f"mismatches: chunk err {bad[1]:.3e}, global err {err:.3e}, tol {tol:.1e}")
    assert err < tol, f"A mismatch: err {err:.3e}, tol {tol:.1e}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--H", type=int, default=1)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--d_v", type=int, default=None, help="defaults to --d")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    d_v = args.d_v if args.d_v is not None else args.d
    qk_shape = (args.B, args.H, args.N, args.d)
    v_shape = (args.B, args.H, args.N, d_v)
    S_shape = (args.B, args.H, args.d, d_v)

    q = torch.randn(qk_shape, device="cuda", dtype=dtype)
    k = torch.randn(qk_shape, device="cuda", dtype=dtype)
    v = torch.randn(v_shape, device="cuda", dtype=dtype)

    beta = torch.sigmoid(torch.randn((args.B, args.H, args.N), device="cuda", dtype=torch.float32))
    q, k = [F.normalize(x, p=2, dim=-1).to(x.dtype) for x in [q, k]]

    S = torch.randn(S_shape, device="cuda", dtype=torch.float32)

    oracle_w, oracle_u, oracle_A, oracle_T = compute_WU_oracle(k, v, beta, args.chunk)
    shape_check(W=oracle_w, U=oracle_u)

    reccur_o, reccur_S = delta_net_reccurent_oracle(q, k, v, beta, S)
    wu_o, wu_S = reconstruct_from_WU(q, k, v, oracle_w, oracle_u, S, args.chunk)

    shape_check(reccur_o=reccur_o, reccur_S=reccur_S, wu_o=wu_o, wu_S=wu_S)
    o_err, S_err = _frobenius_err(wu_o, reccur_o), _frobenius_err(wu_S, reccur_S)
    o_tol, S_tol = _frobenius_tol(dtype), 1e-4

    print(f"B={args.B} H={args.H} N={args.N} d_k={args.d} d_v={d_v} "
          f"chunk={args.chunk} {args.dtype}")
    print(f"O outputs match: {o_err < o_tol}  (err {o_err:.3e}, tol {o_tol:.1e})")
    print(f"S outputs match: {S_err < S_tol}  (err {S_err:.3e}, tol {S_tol:.1e})")