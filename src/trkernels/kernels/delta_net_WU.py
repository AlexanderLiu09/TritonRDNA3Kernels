import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def compute_KKT_kernel(k_ptr, A_ptr, beta_ptr, 
                       N, NC, H: tl.constexpr, 
                       d_k: tl.constexpr, CHUNK_SIZE: tl.constexpr,
                       TILE_K: tl.constexpr):
    #NOTE stride on dim -1 left out since we assume wrapper enforces contiguous
    #NOTE stide dim 0 -> bh, stride dim 1 -> chunks
    # pid_chunk = tl.program_id(0)
    # pid_bh = tl.program_id(1)

    # batch_num = pid_bh // H
    # head_num = pid_bh % H

    # k_bh_start = pid_bh * stride_k0
    # beta_bh_start = pid_bh * stride_beta0
    # A_bh_start = pid_bh * stride_A0

    # chunk_start = pid_chunk * CHUNK_SIZE

    # k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
    #                                 shape=(N, d_k),
    #                                 strides=(stride_k1, 1),
    #                                 offsets=(chunk_start, 0),
    #                                 block_shape=(CHUNK_SIZE, d_k),
    #                                 order=(1, 0))

    # k_tranpose_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
    #                                 shape=(d_k, N),
    #                                 strides=(1, stride_k1),
    #                                 offsets=(0, chunk_start),
    #                                 block_shape=(d_k, CHUNK_SIZE),
    #                                 order=(0, 1)) 

    # beta_block_ptr = tl.make_block_ptr(beta_ptr + beta_bh_start,
    #                                     shape=(N, 1),
    #                                     strides=(1, 1),
    #                                     offsets=(chunk_start, 0),
    #                                     block_shape=(CHUNK_SIZE, 1),
    #                                     order=(0, 1))

    # A_row_idxs = (pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE))[:, None]
    # idx_positions = tl.arange(0, CHUNK_SIZE)
    # A_col_idxs = idx_positions[None, :]

    # A_block_ptr = A_bh_start + stride_A1 * A_row_idxs + A_col_idxs
    # A_diag_mask = (A_col_idxs < idx_positions[:, None])

    # beta = tl.load(beta_block_ptr, boundary_check=(0,), padding_option="zero")
    # k = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
    # k_T = tl.load(k_tranpose_block_ptr, boundary_check=(0, 1), padding_option="zero")
    

    # A_pre_diag = -beta * tl.dot(k, k_T)
    # tl.store(A_ptr + A_block_ptr, A_pre_diag, mask=A_diag_mask) 
    # #NOTE final chunk will be of shape (actual chunk size x CHUNK_SIZE)
    # #NOTE need to slice be columns to get the true diag matrix or modify test
    raise NotImplementedError
    
@triton.jit
def substitution_inverse_kernel():
    raise NotImplementedError

@triton.jit
def compute_WU_kernel():
    raise NotImplementedError

def compute_KKT(k: torch.Tensor, beta: torch.Tensor,
               CHUNK_SIZE: int = 64):
    assert k.is_contiguous(), "k must be a contiguous input"


    B, N, H, d_k = k.shape
    beta = beta.contiguous()


    grid = lambda meta: (triton.cdiv(N, meta["CHUNK_SIZE"]), B*H)
    compute_KKT_kernel[grid](k_)
    # B, H, N, d_k = k.shape
    # d_v = v.shape[-1]

    # k, v = [x.contiguous().view(B*H, N, -1) for x in [k, v]]
    # beta = beta.contiguous().view(B*H, N)
    # NC = triton.cdiv(N, CHUNK_SIZE) * CHUNK_SIZE
    # A = torch.zeros((B*H, NC, CHUNK_SIZE),
    #                 device=v.device, dtype=torch.float32)

    # grid = lambda meta: (triton.cdiv(N, meta["CHUNK_SIZE"]), B*H)

    # compute_WU_kernel[grid](k, v, A, beta, 
    #                         k.stride(0), k.stride(1),
    #                         v.stride(0), v.stride(1),
    #                         A.stride(0), A.stride(1),
    #                         beta.stride(0), N, NC, d_k, 
    #                         d_v, CHUNK_SIZE)
    # return A.view(B, H, NC, -1)