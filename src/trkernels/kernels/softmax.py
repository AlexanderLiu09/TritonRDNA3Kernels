import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def softmax_kernel(x_ptr, out_ptr, M, N, temp, BLOCK_N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Numerically stable softmax kernel. Each program handles BLOCK_SIZE rows of the (M, N) input matrix.

    Computes softmax(x / temp) row-wise using the max-subtraction trick: exp(x - max(x)) / sum(exp(x - max(x))).

    Args:
        x_ptr: Pointer to input matrix x of shape (M, N).
        out_ptr: Pointer to output matrix of shape (M, N).
        M: Number of rows in x.
        N: Number of columns in x (sequence/feature dimension).
        temp: Temperature scalar; x is divided by temp before softmax.
        BLOCK_N: Next power of 2 >= N; used as the tile width (constexpr).
        BLOCK_SIZE: Number of rows each program instance processes (constexpr).
    """
    pid_0 = tl.program_id(0)

    idx_horiz = tl.arange(0, BLOCK_N)
    idx_vert = get_1d_offset(BLOCK_SIZE, pid_0)
    stride_horiz, stride_vert = 1, N
    mask_horiz, mask_vert = get_1d_mask(idx_horiz, N), get_1d_mask(idx_vert, M)

    idx_block = get_2d_offset(idx_horiz, idx_vert, stride_horiz, stride_vert) #(BLOCK_SIZE, BLOCK_N)
    mask_block = get_2d_mask_from_prev(mask_horiz, mask_vert) #(BLOCK_SIZE, BLOCK_N)
    
    x = tl.load(x_ptr + idx_block, mask_block, other=float('-inf')
                ).to(tl.float32) / temp #(BLOCK_SIZE, BLOCK_N), cast to float32 for sum reduction NOTE: change temp from division?
    row_max = tl.max(x, axis=1, keep_dims=True) #(BLOCK_SIZE, 1)
    x -= row_max #(BLOCK_SIZE, BLOCK_N)
    
    scaled_x = tl.exp(x) #(BLOCK_SIZE, BLOCK_N), NOTE: not using exp2 trick
    denom = tl.sum(scaled_x, axis=1, keep_dims=True) #(BLOCK_SIZE, 1)
    tl.store(out_ptr + idx_block, scaled_x / denom, mask_block) #(BLOCK_SIZE, N) due to masked store
    

def softmax(x: torch.Tensor, temp: float = 1.0, BLOCK_SIZE: int = 1) -> torch.Tensor:
    """Launch softmax_kernel to apply row-wise softmax over the last dimension of x.

    Flattens x to 2D (M, N), runs the kernel, then restores the original shape.

    Args:
        x: Input tensor of any shape; softmax is applied over the last dimension.
        temp: Temperature divisor applied before softmax; default 1.0 (no scaling).
        BLOCK_SIZE: Axis-0 kernel block size; default 1.

    Returns:
        Tensor of the same shape as x with softmax applied row-wise.
    """
    assert x.is_contiguous(), "Can't repshape x with view since it is non-contigious"
    og_shape = x.shape
    x = x.view(-1, x.shape[-1])
    out = torch.empty_like(x)

    M, N = x.shape[0], x.shape[1]
    BLOCK_N = triton.next_power_of_2(N)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]),)
    softmax_kernel[grid](x, out, M, N, temp, BLOCK_N, BLOCK_SIZE)
    return out.view(og_shape)
