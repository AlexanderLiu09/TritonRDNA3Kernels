import torch
import torch.nn as nn
import torch.nn.functional as F
from trkernels.kernels.SwiGLU import SwiGLU
from trkernels.bench.harness import benchmark
import pytest
import argparse

def SwiGLU_Oracle(gate: torch.Tensor, up: torch.Tensor):
    return (F.silu(gate.float()) * up.float()).to(torch.float16)

@pytest.mark.parametrize("size", [(1, 1), (32, 32), (256, 1024), (64, 4093), (12, 32, 4096)]) 
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_SwiGLU_kernel(size):
    gate = torch.rand(size, dtype=torch.float16, device="cuda")
    up = torch.rand(size, dtype=torch.float16, device="cuda")

    torch_spec_out = SwiGLU_Oracle(gate, up)
    triton_kernel_out = SwiGLU(gate, up, BLOCK_SIZE=1024)

    torch.testing.assert_close(triton_kernel_out, torch_spec_out)

def bench_SwiGLU(gate: torch.Tensor, up: torch.Tensor, BLOCK_SIZE: int = 1):
    gate_up_size = gate.numel()
    n_bytes = 3 * gate_up_size * gate.element_size()

    bench_results = benchmark(lambda: SwiGLU(gate, up, BLOCK_SIZE), bytes_moved=n_bytes)
    print(bench_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height",
                        type=int,
                        default=4096)
    parser.add_argument("--width",
                        type=int,
                        default=11008)
    args = parser.parse_args()

    size = (args.height, args.width)
    BLOCK_SIZES = [256, 512, 1024, 2048]
    gate = torch.rand(size, dtype=torch.float32, device="cuda")
    up = torch.rand(size, dtype=torch.float32, device="cuda")

    for BLOCK_SIZE in BLOCK_SIZES:
        print(f"Benching BLOCK SIZE = {BLOCK_SIZE}")
        bench_SwiGLU(gate, up, BLOCK_SIZE)