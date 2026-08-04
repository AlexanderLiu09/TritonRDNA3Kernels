import math
import torch
# from trkernels.kernels.naive_linear_attention import (naive_chunk_linear_attention_fwd,
#                                                       one_chunk_linear_attention_fwd)
# from trkernels.kernels.linear_attention import chunk_linear_attention_fwd
from trkernels.bench.harness import benchmark
from trkernels.utils.utils import (_frobenius_err, _frobenius_tol, shape_check)
import pytest
import argparse
import itertools
import torch.nn.functional as F

DTYPES = [torch.float16, torch.bfloat16]
INITAL_STATE_EXISTS = [True, False]
CHUNK_SIZES = [1, 16, 32, 64]
CHUNK_COMBINATIONS = list(itertools.combinations(CHUNK_SIZES, 2))
Bs = [1, 3, 4]
Hs = [1, 3, 16]

Ns = [513, 1022, 2048]
d_ks = [64, 128]
d_vs = [64, 128]


def delta_net_reccurent_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                               beta: torch.Tensor, S: torch.Tensor = None):
    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty(v.shape, device=v.device, dtype=torch.float32)
    
    if S is None:
        S = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S = S.float().clone()

    I = torch.eye(d_k, device=v.device).expand((B, H, d_k, d_k))
    for t in range(N):
        q_t = q[:, :, t, None].float() #(B, H, 1, d_k)
        k_t = k[:, :, t, None].float() #(B, H, 1, d_k)
        v_t = v[:, :, t, None].float() #(B, H, 1, d_v)
        beta_t = beta[:, :, t, None, None].float() #(B, H, 1, 1), broadcasts over the trailing matrix dims
        k_t_tranpose = k_t.transpose(-1, -2)
        mul = I - beta_t * (k_t_tranpose @ k_t)
        add = (beta_t * k_t_tranpose) @ v_t

        S = mul @ S + add
        o[:, :, t, None] = q_t @ S

    return o.to(v.dtype), S

def delta_net_one_chunk_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                               beta: torch.Tensor, S: torch.Tensor = None, independent_call: bool = True):
    B, H, CHUNK_SIZE, d_k = q.shape
    out_dtype = v.dtype
    q, k, v = [x.float() for x in [q, k, v]]
    d_v = v.shape[-1]
    k_tranpose = k.transpose(-1, -2)

    if S is None:
        S = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    elif independent_call:
        S = S.float().clone() #NOTE: only clone when we own S; the chunkwise driver wants its S updated in place

    I = torch.eye(CHUNK_SIZE, device=v.device).expand((B, H, CHUNK_SIZE, CHUNK_SIZE))
    D = torch.diag_embed(beta.float())
    A = (-D @ k @ k_tranpose).tril_(-1)

    TD = torch.linalg.solve_triangular((I - A), D, upper=False) #NOTE: using solve_triangular since I - A is lower triangular and has all ones on the diag
    #TD = torch.linalg.solve((I - A), D)
    W, U = TD @ k, TD @ v
    R = (U - W @ S)
    o = q @ S + (q @ k_tranpose).tril_() @ R
    S += k_tranpose @ R

    return o.to(out_dtype), S

def delta_net_chunkwise_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                               beta: torch.Tensor, S: torch.Tensor = None, CHUNK_SIZE: int = 64):
    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty((B, H, N, d_v), device=v.device, dtype=v.dtype)

    if S is None:
        S_final = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S_final = S.float().clone()

    for chunk_start in range(0, N, CHUNK_SIZE):
        stop = min(N, chunk_start + CHUNK_SIZE)
        q_chunk, k_chunk, v_chunk = [x[:, :, chunk_start:stop, :] for x in [q, k, v]]
        beta_chunk = beta[:, :, chunk_start:stop]
        o[:, :, chunk_start:stop, :], S_final = delta_net_one_chunk_oracle(q_chunk, k_chunk, v_chunk, beta_chunk,
                                                      S_final, independent_call=False)
    return o, S_final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--H", type=int, default=1)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    qkvo_shape = (args.B, args.H, args.N, args.d)
    S_shape = (args.B, args.H, args.d, args.d)

    q = torch.randn(qkvo_shape, device="cuda", dtype=dtype)
    k = torch.randn(qkvo_shape, device="cuda", dtype=dtype)
    v = torch.randn(qkvo_shape, device="cuda", dtype=dtype)
    S = torch.randn(S_shape, device="cuda", dtype=torch.float32)
    beta = torch.sigmoid(torch.randn((args.B, args.H, args.N), device="cuda", dtype=torch.float32))

    q, k = [F.normalize(x, p=2, dim=-1).to(x.dtype) for x in[q, k]]

    reccur_out_o, reccur_out_s = delta_net_reccurent_oracle(q, k, v, beta, S)
    chunk_out_o, chunk_out_s = delta_net_chunkwise_oracle(q, k, v, beta, S)

    shape_check(reccur_out_o=reccur_out_o, reccur_out_s=reccur_out_s,
                chunk_out_o=chunk_out_o, chunk_out_s=chunk_out_s)
    print(f"O ouputs match: {_frobenius_err(reccur_out_o, chunk_out_o) < _frobenius_tol(dtype)}")
    print(f"S outputs match: {_frobenius_err(reccur_out_s, chunk_out_s) < 1e-5}")