import torch
from trkernels.kernels.matmul_w4a16 import (
    matmul_w4a16,
    quantize_int4_weight,
    pack_int4_into_int32,
    dequantize_int4_weight,
)
from trkernels.bench.harness import benchmark
import pytest
import argparse

def w4a16_Oracle(a: torch.Tensor, q: torch.Tensor, scales: torch.Tensor,
                 zeros: torch.Tensor, group_size: int):
    # Dequant the codes to fp16, then a fp32-accumulate matmul: this is exactly
    # what matmul_w4a16 does in-kernel (fp16 operands, fp32 accumulator).
    w_hat = dequantize_int4_weight(q, scales, zeros, group_size)
    return (a.float() @ w_hat.float()).to(torch.float16)

def _make_w4a16_inputs(M, N, K, group_size, device="cuda"):
    a = torch.randn((M, K), dtype=torch.float16, device=device)
    w = torch.randn((K, N), dtype=torch.float16, device=device)
    q, scales, zeros = quantize_int4_weight(w, group_size)
    packed = pack_int4_into_int32(q)
    return a, q, packed, scales, zeros

@pytest.mark.parametrize("shape", [(64, 64, 128), (128, 256, 256), (255, 257, 256), (384, 384, 512)])
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_w4a16_kernel(shape, group_size):
    M, N, K = shape
    a, q, packed, scales, zeros = _make_w4a16_inputs(M, N, K, group_size)

    torch_spec_out = w4a16_Oracle(a, q, scales, zeros, group_size)
    triton_kernel_out = matmul_w4a16(a, packed, scales, zeros, group_size)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out, rtol=1e-2, atol=1e-2)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_pack_unpack_roundtrip():
    # Packing then unpacking on the host must be the identity on the codes.
    K, N = 256, 64
    q = torch.randint(0, 16, (K, N), dtype=torch.uint8, device="cuda")
    packed = pack_int4_into_int32(q)
    shifts = (torch.arange(8, device="cuda", dtype=torch.int32) * 4).view(1, 8, 1)
    unpacked = ((packed.reshape(K // 8, 1, N) >> shifts) & 0xF).reshape(K, N).to(torch.uint8)
    torch.testing.assert_close(unpacked, q)

def bench_matmul_w4a16(a, packed, scales, zeros, group_size):
    M = a.shape[0]
    K = a.shape[1]
    N = packed.shape[-1]
    n_flops = 2 * M * N * K
    # Weight traffic is the real win: 4-bit packed weights + per-group params
    # move far fewer bytes than an fp16 (K, N) weight would.
    fp16_weight_bytes = K * N * 2
    packed_weight_bytes = packed.numel() * 4 + scales.numel() * 4 + zeros.numel() * 4

    bench_results = benchmark(lambda: matmul_w4a16(a, packed, scales, zeros, group_size), flops=n_flops)
    print(f"{bench_results} | weight traffic {packed_weight_bytes / 1e6:.2f} MB "
          f"vs fp16 {fp16_weight_bytes / 1e6:.2f} MB "
          f"({fp16_weight_bytes / packed_weight_bytes:.2f}x less)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--group_size", type=int, default=128)
    args = parser.parse_args()

    a, q, packed, scales, zeros = _make_w4a16_inputs(args.M, args.N, args.K, args.group_size)
    bench_matmul_w4a16(a, packed, scales, zeros, args.group_size)
