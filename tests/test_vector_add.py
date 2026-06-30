import torch
from trkernels.kernels.vector_add import vector_add
from trkernels.bench.harness import benchmark
import pytest
import argparse
import time


def torch_vector_add_spec(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y

@pytest.mark.parametrize("size", [1, 100, 1024, 2048, 3331])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_vector_add_kernel(size):
    x = torch.rand(size, dtype=torch.float32, device="cuda")
    y = torch.rand(size, dtype=torch.float32, device="cuda")

    torch_spec_out = torch_vector_add_spec(x, y)
    triton_kernel_out = vector_add(x, y)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out)

def bench_vector_add(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int = 1):
    # x = torch.rand(size, dtype=torch.float32, device="cuda")
    # y = torch.rand(size, dtype=torch.float32, device="cuda")
    size = x.numel()
    n_bytes = 3 * size * x.element_size()
    n_flops = size

    bench_results = benchmark(lambda: vector_add(x, y, BLOCK_SIZE), bytes_moved=n_bytes, flops=n_flops)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",
                        type=int,
                        default=2**26)
    args = parser.parse_args()
    BLOCK_SIZES = [256, 512, 1024, 2048]
    x, y = torch.rand(args.size, dtype=torch.float32, device="cuda"), torch.rand(args.size, dtype=torch.float32, device="cuda")

    for BLOCK_SIZE in BLOCK_SIZES:
        print(f"Benching BLOCK SIZE = {BLOCK_SIZE}")
        bench_vector_add(x, y, BLOCK_SIZE)

    # start_time = time.perf_counter()
    # sum = torch_vector_add_spec(x, y) 
    # end_time = time.perf_counter()

    # print(f"Time for torch spec: {round((end_time-start_time)*10**3, 4)} ms")