import torch
import torch.nn as nn
from trkernels.kernels.softmax import softmax
from trkernels.bench.harness import benchmark
import pytest
import argparse
import time

@pytest.mark.parametrize("size", [(1, 1), (32, 32), (256, 1024), (64, 4093), (12, 32, 4096)]) 
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_softmax_kernel(size):
    x = torch.rand(size, dtype=torch.float16, device="cuda")
    temp = torch.rand(()).item()

    torch_softmax = nn.Softmax(dim=-1)
    torch_spec_out = torch_softmax(x.float() / temp).half()
    triton_kernel_out = softmax(x, temp, BLOCK_SIZE=1)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out)

def bench_softmax(x: torch.Tensor, temp: float = 1.0, BLOCK_SIZE: int = 1):
    x_size = x.numel()
    n_bytes = 2 * x_size * x.element_size()

    bench_results = benchmark(lambda: softmax(x, temp, BLOCK_SIZE), bytes_moved=n_bytes)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height",
                        type=int,
                        default=65536)
    parser.add_argument("--width",
                        type=int,
                        default=2048)
    args = parser.parse_args()

    size = (args.height, args.width)
    BLOCK_SIZES = [1, 2, 4, 8]
    x = torch.randn(size, dtype=torch.float32, device="cuda")
    temp = torch.rand(()).item()

    for BLOCK_SIZE in BLOCK_SIZES:
        print(f"Benching BLOCK SIZE = {BLOCK_SIZE}")
        bench_softmax(x, temp, BLOCK_SIZE)