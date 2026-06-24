import torch
import torch.nn as nn
from trkernels.kernels.RMSNorm import RMSNorm
from trkernels.bench.harness import benchmark
import pytest
import argparse
import time

# #NOTE: copy pasted from test vector add for now
# def torch_(x: torch.Tensor) -> torch.Tensor:
#     return x + y

@pytest.mark.parametrize("size", [1, 100, 1024, 2048, 3331]) #TODO modify
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_RMSNorm_kernel(size):
    x = torch.rand(size, dtype=torch.float32, device="cuda")
    gamma = torch.ones(x.shape[-1], dtype=torch.float32, device="cuda")

    torch_spec_out = nn.RMSNorm(x)
    triton_kernel_out = RMSNorm(x, gamma)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out)

def bench_RMSNorm(x: torch.Tensor, y: torch.Tensor):
    # x = torch.rand(size, dtype=torch.float32, device="cuda")
    # y = torch.rand(size, dtype=torch.float32, device="cuda")
    size = x.numel()
    n_bytes = 2 * size * x.element_size()
    # n_flops = size

    bench_results = benchmark(lambda: RMSNorm(x, y), bytes_moved=n_bytes)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",
                        type=int,
                        default=2**24)
    args = parser.parse_args()
    x, y = torch.rand(args.size, dtype=torch.float32, device="cuda"), torch.rand(args.size, dtype=torch.float32, device="cuda")
    bench_RMSNorm(x, y)

    # start_time = time.perf_counter()
    # sum = torch_vector_add_spec(x, y) 
    # end_time = time.perf_counter()

    # print(f"Time for torch spec: {round((end_time-start_time)*10**3, 4)} ms")