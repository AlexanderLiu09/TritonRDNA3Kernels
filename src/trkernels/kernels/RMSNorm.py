import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def RMSNorm_kernel(x_ptr, y_ptr, gamma_ptr, eps, M, N, BLOCK_SIZE: tl.constexpr):
    BLOCK_N: tl.constexpr = triton.next_power_of_2(N)
    pid_0 = tl.program_id(0)

    idx_horiz, idx_vert = tl.arange(0, BLOCK_N), get_1d_offset(BLOCK_SIZE, pid_0)
    stride_horiz, stride_vert = 1, N
    mask_horiz, mask_vert = get_1d_mask(idx_horiz, N), get_1d_mask(idx_vert, M)

    idx_block = get_2d_offset(idx_horiz, idx_vert, stride_horiz, stride_vert) #(BLOCK_SIZE, BLOCK_N)
    mask_block = get_2d_mask_from_prev(mask_horiz, mask_vert) #(BLOCK_SIZE, BLOCK_N)

    x = tl.load(x_ptr + idx_block, mask_vert, other=0.0) #(BLOCK_SIZE, N)
    gamma = tl.load(gamma_ptr + idx_horiz, mask_horiz, other=0.0) #(N,)
    x_norm = tl.sum(tl.exp2(x), axis=1) #(BLOCK_SIZE,)
    rms = tl.sqrt(eps + 1/N * x_norm)[:, None] #(BLOCK_SIZE, 1)

    rms_norm = (x / rms) * gamma #(BLOCK_SIZE, N)
    tl.store(y_ptr + idx_block, rms_norm, mask_block)

def RMSNorm(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    og_shape = x.shape
    x = x.view(-1, x.shape[-1])
    out = torch.empty_like(x)

    M, N = x.shape[0], x.shape[1]
    eps = torch.finfo(x.dtype).eps
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]),)
    RMSNorm_kernel[grid](x, out, gamma, eps, M, N, BLOCK_SIZE=256)
    return out.view(og_shape)
