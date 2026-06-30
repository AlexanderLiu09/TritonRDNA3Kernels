import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    """Element-wise addition kernel. Each program handles BLOCK_SIZE elements of a flat array.

    Args:
        x_ptr: Pointer to input tensor x (flat, length n).
        y_ptr: Pointer to input tensor y (flat, length n).
        out_ptr: Pointer to output tensor z (flat, length n).
        n: Total number of elements.
        BLOCK_SIZE: Number of elements each program instance processes (constexpr).
    """
    pid = tl.program_id(0)
    offsets = get_1d_offset(BLOCK_SIZE, pid)
    mask = offsets < n

    x = tl.load(x_ptr + offsets, mask)
    y = tl.load(y_ptr + offsets, mask)
    sum = x + y
    tl.store(out_ptr + offsets, sum, mask)

def vector_add(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int = 1) -> torch.Tensor:
    """Launch vector_add_kernel to compute element-wise x + y.

    Args:
        x: Input tensor of any shape and dtype.
        y: Input tensor matching x in shape and dtype.

    Returns:
        Tensor of same shape and dtype as x containing x + y.
    """
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE)
    return out