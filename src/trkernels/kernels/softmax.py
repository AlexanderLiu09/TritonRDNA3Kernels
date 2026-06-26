import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def softmax_kernel(x_ptr, out_ptr, M, N, temp, BLOCK_N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504

    idx_horiz = tl.arange(0, BLOCK_N)
    idx_vert = get_1d_offset(BLOCK_SIZE, pid_0)
    stride_horiz, stride_vert = 1, N
    mask_horiz, mask_vert = get_1d_mask(idx_horiz, N), get_1d_mask(idx_vert, M)

    idx_block = get_2d_offset(idx_horiz, idx_vert, stride_horiz, stride_vert) #(BLOCK_SIZE, BLOCK_N)
    mask_block = get_2d_mask_from_prev(mask_horiz, mask_vert) #(BLOCK_SIZE, BLOCK_N)
    
    x = tl.load(x_ptr + idx_block, mask_block, other=float('-inf')
                ).to(tl.float32) / temp #(BLOCK_SIZE, BLOCK_N), cast to float32 for sum reduction
    row_max = tl.max(x, axis=1, keep_dims=True) #(BLOCK_SIZE, 1)
    x -= row_max #(BLOCK_SIZE, BLOCK_N)
    
    scaled_x = tl.exp2(log2_e * x) #(BLOCK_SIZE, BLOCK_N)
    denom = tl.sum(scaled_x, axis=1, keep_dims=True) #(BLOCK_SIZE, 1)
    tl.store(out_ptr + idx_block, scaled_x / denom, mask_block) #(BLOCK_SIZE, N) due to masked store
    

def softmax(x: torch.Tensor, temp: float = 1.0, BLOCK_SIZE: int = 1) -> torch.Tensor:
    og_shape = x.shape
    x = x.view(-1, x.shape[-1])
    out = torch.empty_like(x)

    M, N = x.shape[0], x.shape[1]
    BLOCK_N = triton.next_power_of_2(N)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_SIZE"]),)
    softmax_kernel[grid](x, out, M, N, temp, BLOCK_N, BLOCK_SIZE)
    return out.view(og_shape)
