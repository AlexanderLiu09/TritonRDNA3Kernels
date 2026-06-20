import triton
import triton.language as tl
import torch

@triton.jit
def vector_add(x_ptr, y_ptr, z_ptr, len, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * block_size + tl.arange(0, block_size)
    mask = offsets < len

    x = tl.load(x_ptr + offsets, mask)
    y = tl.load(y_ptr + offsets, mask)
    sum = x + y
    tl.store(z_ptr + offsets, sum, mask)