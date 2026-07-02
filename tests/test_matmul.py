import torch
from trkernels.kernels.matmul import matmul
from trkernels.bench.harness import benchmark
import pytest
import argparse

def matmul_Oracle(a: torch.Tensor, b: torch.Tensor):
    # fp32 accumulate then back to fp16, matching the kernel's fp32 accumulator.
    return (a.float() @ b.float()).to(torch.float16)

@pytest.mark.parametrize("shape", [(64, 64, 64), (128, 256, 512), (255, 257, 129), (1, 1, 1), (384, 384, 384)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_kernel(shape):
    M, N, K = shape
    a = torch.randn((M, K), dtype=torch.float16, device="cuda")
    b = torch.randn((K, N), dtype=torch.float16, device="cuda")

    torch_spec_out = matmul_Oracle(a, b)
    triton_kernel_out = matmul(a, b)

    err = torch.norm(triton_kernel_out - torch_spec_out)/torch.norm(torch_spec_out)
    assert err < 1e-3
    #torch.testing.assert_close(triton_kernel_out, torch_spec_out, rtol=1e-2, atol=2e-2)

def bench_matmul(a: torch.Tensor, b: torch.Tensor,
                 BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32):
    M, K = a.shape
    N = b.shape[-1]
    n_flops = 2 * M * N * K  # 2MNK: one multiply + one add per inner-product term

    bench_results = benchmark(lambda: matmul(a, b, BLOCK_M, BLOCK_N, BLOCK_K), flops=n_flops)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    args = parser.parse_args()

    a = torch.randn((args.M, args.K), dtype=torch.float16, device="cuda")
    b = torch.randn((args.K, args.N), dtype=torch.float16, device="cuda")

    TILES = [(32, 32, 32), (64, 64, 32), (64, 64, 64), (128, 128, 32)]
    for BLOCK_M, BLOCK_N, BLOCK_K in TILES:
        print(f"Benching TILE = ({BLOCK_M}, {BLOCK_N}, {BLOCK_K})")
        bench_matmul(a, b, BLOCK_M, BLOCK_N, BLOCK_K)
