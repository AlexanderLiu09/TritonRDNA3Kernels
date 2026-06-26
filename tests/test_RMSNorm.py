import torch
import torch.nn as nn
from trkernels.kernels.RMSNorm import RMSNorm
from trkernels.bench.harness import benchmark
import pytest
import argparse
import time

@pytest.mark.parametrize("size", [(1, 1), (32, 32), (256, 1024), (64, 4093)]) 
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_RMSNorm_kernel(size):
    x = torch.rand(size, dtype=torch.float16, device="cuda")
    gamma = torch.rand(x.shape[-1], dtype=torch.float16, device="cuda")
    eps = 1e-6

    rms_norm = nn.RMSNorm(size[-1], eps=eps, device="cuda", dtype=gamma.dtype)
    with torch.no_grad():
        rms_norm.weight.copy_(gamma) 
        torch_spec_out = rms_norm(x)
    triton_kernel_out = RMSNorm(x, gamma, eps)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out)

def bench_RMSNorm(x: torch.Tensor, gamma: torch.Tensor, BLOCK_SIZE: int = 1):
    eps = 1e-6
    x_size = x.numel()
    gamma_size = gamma.numel()
    n_bytes = 2 * x_size * x.element_size() + gamma_size * gamma.element_size()

    bench_results = benchmark(lambda: RMSNorm(x, gamma, eps, BLOCK_SIZE), bytes_moved=n_bytes)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height",
                        type=int,
                        default=16384)
    parser.add_argument("--width",
                        type=int,
                        default=4096)
    args = parser.parse_args()

    size = (args.height, args.width)
    BLOCK_SIZES = [1, 2, 4, 8]
    x = torch.randn(size, dtype=torch.float32, device="cuda")
    gamma = torch.randn(size[-1], dtype=torch.float32, device="cuda")

    for BLOCK_SIZE in BLOCK_SIZES:
        print(f"Benching BLOCK SIZE = {BLOCK_SIZE}")
        bench_RMSNorm(x, gamma, BLOCK_SIZE)