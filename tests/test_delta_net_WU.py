import math
import os
import sys
import torch
from trkernels.bench.harness import benchmark
from trkernels.utils.utils import (_frobenius_err, _frobenius_tol, shape_check)
import pytest
import argparse
import itertools
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_naive_delta_net import delta_net_reccurent_oracle

def compute_WU_oracle(k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
                      CHUNK_SIZE: int = 64):
    B, H, N, d_k = k.shape
    d_v = v.shape[-1]

    w = torch.empty((B, H, N, d_k), device=v.device, dtype=torch.float32)
    u = torch.empty((B, H, N, d_v), device=v.device, dtype=torch.float32)

    for chunk_start in range(0, N, CHUNK_SIZE):
            stop = min(N, chunk_start + CHUNK_SIZE)
            actual_chunk_size = stop - chunk_start
            I = torch.eye(actual_chunk_size, device=v.device).expand((B, H, actual_chunk_size,
                                                                      actual_chunk_size))
            k_chunk, v_chunk = [x[:, :, chunk_start:stop, :].float() for x in [k, v]]
            k_chunk_transpose = k_chunk.transpose(-1, -2) 
            beta_chunk = beta[:, :, chunk_start:stop].float()
            D = torch.diag_embed(beta_chunk)

            A = (-D @ k_chunk @ k_chunk_transpose).tril_(-1)
            TD = torch.linalg.solve_triangular((I - A), D, upper=False)

            w[:, :, chunk_start:stop, :] = TD @ k_chunk
            u[:, :, chunk_start:stop, :] = TD @ v_chunk
    return w, u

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

    oracle_w, oracle_u = compute_WU_oracle(k, v, beta, args.chunk)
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