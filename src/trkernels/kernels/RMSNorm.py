import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def RMSNorm_kernel(x_ptr, out_ptr, gamma_ptr, eps, M, N, BLOCK_N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """RMS normalization kernel. Each program handles BLOCK_SIZE rows of the (M, N) input matrix.

    Computes y = (x / rms(x)) * gamma, where rms(x) = sqrt(mean(x^2) + eps).

    Args:
        x_ptr: Pointer to input matrix x of shape (M, N).
        out_ptr: Pointer to output matrix y of shape (M, N).
        gamma_ptr: Pointer to per-feature scale vector gamma of length N.
        eps: Epsilon added inside the square root for numerical stability.
        M: Number of rows in x.
        N: Number of columns in x (feature dimension).
        BLOCK_N: Next power of 2 >= N; used as the tile width (constexpr).
        BLOCK_SIZE: Number of rows each program instance processes (constexpr).
    """
    pid_0 = tl.program_id(0)

    idx_horiz, idx_vert = tl.arange(0, BLOCK_N), get_1d_offset(BLOCK_SIZE, pid_0)
    stride_horiz, stride_vert = 1, N
    mask_horiz, mask_vert = get_1d_mask(idx_horiz, N), get_1d_mask(idx_vert, M)

    idx_block = get_2d_offset(idx_horiz, idx_vert, stride_horiz, stride_vert) #(BLOCK_SIZE, BLOCK_N)
    mask_block = get_2d_mask_from_prev(mask_horiz, mask_vert) #(BLOCK_SIZE, BLOCK_N)

    x = tl.load(x_ptr + idx_block, mask_block, other=0.0
                ).to(tl.float32) #(BLOCK_SIZE, BLOCK_N), cast to float32 for sum reduction
    gamma = tl.load(gamma_ptr + idx_horiz, mask_horiz, other=0.0
                    ).to(tl.float32)[None, :] #(1, BLOCK_N), NOTE: cating gamma may cause errors
    
    x_norm = tl.sum(x * x, axis=1, keep_dims=True) #(BLOCK_SIZE, 1)
    rms = tl.sqrt(eps + x_norm / N) #(BLOCK_SIZE, 1)

    rms_norm = (x / rms) * gamma #(BLOCK_SIZE, BLOCK_N)
    tl.store(out_ptr + idx_block, rms_norm, mask_block) #(BLOCK_SIZE, N) due to masked store

def RMSNorm(x: torch.Tensor, gamma: torch.Tensor, eps: float, BLOCK_SIZE: int = 1) -> torch.Tensor:
    """Launch RMSNorm_kernel to apply RMS normalization over the last dimension of x.

    Flattens x to 2D (M, N), runs the kernel, then restores the original shape.

    Args:
        x: Input tensor of any shape; normalization is applied over the last dimension.
        gamma: Per-feature scale vector of length x.shape[-1].
        eps: Epsilon for numerical stability inside the RMS denominator.
        BLOCK_SIZE: axis 0 kernel block size, defualt = 1

    Returns:
        Tensor of the same shape as x with RMS normalization and gamma scaling applied.
    """
    assert x.shape[-1] == gamma.shape[0], "gamma and x are incompatible"
    assert x.is_contiguous(), "Can't repshape x with view since it is non-contigious"
    og_shape = x.shape
    x = x.view(-1, x.shape[-1])
    out = torch.empty_like(x)

    M, N = x.shape[0], x.shape[1]
    BLOCK_N = triton.next_power_of_2(N)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]),)
    RMSNorm_kernel[grid](x, out, gamma, eps, M, N, BLOCK_N, BLOCK_SIZE)
    return out.view(og_shape)
