import torch
from trkernels.kernels.matmul_w4a16 import (quantize_int4_weights, 
                                            dequantize_int4_weights,
                                            matmul_w4a16,
                                            pack_int4_into_int32,
                                            unpack_int32_into_int4,
                                            matmul_w4a16_packed)
from trkernels.bench.harness import benchmark
import pytest
import argparse

DTYPES = [torch.float16, torch.bfloat16]

def dequant_matmul_oracle(a: torch.Tensor, b_q: torch.Tensor,
                          scales: torch.Tensor, zeros: torch.Tensor,
                          group_size: int):
    b_dq = dequantize_int4_weights(b_q, scales, zeros, group_size)
    # fp32-accumulate, then narrow to a's dtype to mirror the kernel (fp16 or bf16).
    return (a.float() @ b_dq.float()).to(a.dtype)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [(256, 256), (512, 1024), (2048, 1024), (4096, 4096)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_quant_dequant_helpers(size, dtype):
    w = torch.randn(size, dtype=dtype, device="cuda")
    q, scales, zeros = quantize_int4_weights(w, 128)
    w_dq = dequantize_int4_weights(q, scales, zeros, 128)

    # Per-element error is bounded by ~scale/2; the slack absorbs the 16-bit rounding
    # of the stored scale and the dequant product (bf16's 7-bit mantissa is coarser).
    slack = 5e-3 if dtype == torch.float16 else 5e-2
    err = (w.float() - w_dq.float()).abs().max()
    assert err <= 0.5 * scales.max() + slack
    assert err > 0.01 * scales.max()

@pytest.mark.parametrize("size", [(256, 256), (512, 1024), (2048, 1024), (4096, 4096)]) 
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_pack_unpack_helpers(size):
    q = torch.randint(low=0, high=16, size=size, device="cuda", dtype=torch.uint8)
    q_unpacked = unpack_int32_into_int4(*pack_int4_into_int32(q))
    torch.testing.assert_close(q_unpacked, q)

    
# bf16's 7-bit mantissa (vs fp16's 10) makes the Frobenius error ~8x coarser.
def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M, N, K, G", [(64, 64, 64, 64), (128, 256, 512, 128), (255, 257, 128, 64),
                                        (384, 384, 384, 64), (4096, 4096, 4096, 128)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_w4a16(M, N, K, G, dtype):
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)

    b_q, scales, zeros = quantize_int4_weights(b, G)
    torch_spec_out = dequant_matmul_oracle(a, b_q, scales, zeros, G)
    triton_kernel_out = matmul_w4a16(a, b_q, scales, zeros, G)

    err = torch.norm((triton_kernel_out - torch_spec_out).float()) / torch.norm(torch_spec_out.float())
    assert err < _frobenius_tol(dtype)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M, N, K, G", [(64, 64, 64, 64), (128, 256, 512, 128), (255, 257, 128, 64),
                                        (384, 384, 384, 64), (4096, 4096, 4096, 128)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_w4a16_packed(M, N, K, G, dtype):
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)

    b_q, scales, zeros = quantize_int4_weights(b, G)
    b_q_packed, _, _ = pack_int4_into_int32(b_q)

    torch_spec_out = dequant_matmul_oracle(a, b_q, scales, zeros, G)
    triton_kernel_out = matmul_w4a16_packed(a, b_q_packed, scales, zeros, G)

    err = torch.norm((triton_kernel_out - torch_spec_out).float()) / torch.norm(torch_spec_out.float())
    assert err < _frobenius_tol(dtype)