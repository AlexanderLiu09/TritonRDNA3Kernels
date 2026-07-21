import math
import torch
from trkernels.kernels.naive_linear_attention import (naive_chunk_linear_attention_fwd,
                                                      one_chunk_linear_attention_fwd)
from trkernels.kernels.linear_attention import chunk_linear_attention_fwd
from trkernels.bench.harness import benchmark
import pytest
import argparse

DTYPES = [torch.float16, torch.bfloat16]
INITAL_STATE = [True, False]
Bs = [1, 3, 12, 64]
Hs = [1, 3, 12, 64]

Ns = [64, 128, 200, 257, 1024]
d_ks = [32, 64, 128]
d_vs = [32, 64, 128]


def linear_attention_recurrent_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                            S: torch.Tensor = None):
    #SHAPES
    #Q: (B, H, N, d_k)
    #K: (B, H, N, d_k)
    #V: (B, H, N, d_v)
    #S: (B, H, d_k, d_v)

    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty(v.shape, device=v.device, dtype=torch.float32)
    #print(o.shape)
    if S is None:
        S_final = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S_final = S.float().clone()
    for t in range(N):
        q_t = q[:, :, t, None].float() #(B, H, 1, d_k)
        k_t = k[:, :, t, None].float() #(B, H, 1, d_k)
        v_t = v[:, :, t, None].float() #(B, H, 1, d_v)

        S_final += k_t.transpose(-1, -2) @ v_t #(B, H, d_k, d_v)
        o[:, :, t, None] = q_t @ S_final
    return o.to(v.dtype), S_final

def linear_attention_parrallel_checker(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                       S: torch.Tensor):
    N = q.shape[-2]
    qf, kf, vf = [x.float() for x in [q, k, v]]
    P = qf @ kf.transpose(-1, -2)

    mask = torch.triu(torch.ones((N, N), device=qf.device, dtype=torch.bool), diagonal=1)
    P = torch.masked_fill(P, mask, 0.0)
    return (qf @ S.float() + P @ vf).to(v.dtype)

def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2   

def _frobenius_err(kernel_out: torch.Tensor, ref_out: torch.Tensor) -> torch.Tensor:
    """Relative Frobenius error ||kernel - ref|| / ||ref||, computed in fp32."""
    return torch.norm((kernel_out - ref_out).float()) / torch.norm(ref_out.float())

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
#@pytest.mark.parametrize("B, H, N, d_k, d_v", [(1, 1, 128, 64, 64)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_one_chunk_linear_attention_blank_start(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v)
    kernel_out_o, kernel_out_S = one_chunk_linear_attention_fwd(q, k, v)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_one_chunk_linear_attention_rand_start(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    S = torch.randn((B, H, d_k, d_v), device="cuda", dtype=torch.float32)

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v, S)
    kernel_out_o, kernel_out_S = one_chunk_linear_attention_fwd(q, k, v, inital_state=S)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_naive_chunk_linear_attention_rand_start(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    S = torch.randn((B, H, d_k, d_v), device="cuda", dtype=torch.float32)

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v, S)
    kernel_out_o, kernel_out_S = naive_chunk_linear_attention_fwd(q, k, v, inital_state=S)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert not err_o.isnan().any(), f"O contains nans"
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert not err_S.isnan().any(), f"S containts nans"
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_linear_attention_prefill(B, H, N, d_k, d_v, dtype):
    raise NotImplementedError

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_linear_attention_decode(B, H, N, d_k, d_v, dtype):
    raise NotImplementedError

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
    S = torch.randn(S_shape, device="cuda", dtype=dtype)



    o_reccur, _ = linear_attention_recurrent_oracle(q, k, v, S)
    o_parrallel = linear_attention_parrallel_checker(q, k, v, S)
    #print("oracle worked")
    print(f"Expected Shape: {qkvo_shape}")
    print(f"Actual Shape: {o_reccur.shape}")
    # print(f"Reccurent output: {o_reccur}")
    # print(f"Parrallel ouput: {o_parrallel}")
    condition = _frobenius_err(o_reccur, o_parrallel) < _frobenius_tol(dtype)
    print(f"Results match: {condition}")
    assert condition, "Error greater than tol"