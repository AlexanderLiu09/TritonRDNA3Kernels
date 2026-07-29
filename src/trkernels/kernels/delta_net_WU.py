import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def compute_WU_kernel(k_ptr, v_ptr, A_ptr, beta_ptr, 
                      stride_k0, stride_k1, 
                      stride_v0, stride_v1, 
                      stride_A0, stride_A1,
                      stride_beta0, d_k: tl.constexpr,
                      d_v: tl.constexpr, CHUNK_SIZE: tl.constexpr,
                      N: tl.constexpr):
    #NOTE stride on dim -1 left out since we assume wrapper enforces contiguous
    #NOTE stide dim 0 -> bh, stride dim 1 -> chunks
    pid_chunk = tl.program_id(0)
    pid_bh = tl.program_id(1)

    k_bh_start = pid_bh * stride_k0
    v_bh_start = pid_bh * stride_v0
    beta_bh_start = pid_bh * stride_beta0
    A_bh_start = pid_bh * stride_A0

    chunk_start = pid_chunk * CHUNK_SIZE

    k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
                                    shape=(N, d_k),
                                    strides=(stride_k1, 1),
                                    offsets=(chunk_start, 0),
                                    block_shape=(CHUNK_SIZE, d_k),
                                    order=(1, 0))

    k_tranpose_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
                                    shape=(d_k, N),
                                    strides=(1, stride_k1),
                                    offsets=(0, chunk_start),
                                    block_shape=(d_k, CHUNK_SIZE),
                                    order=(0, 1)) 

    v_block_ptr = tl.make_block_ptr(v_ptr + v_bh_start,
                                    shape=(N, d_v),
                                    strides=(stride_v1, 1),
                                    offsets=(chunk_start, 0),
                                    block_shape=(CHUNK_SIZE, d_v),
                                    order=(1, 0))

    beta_block_ptr = tl.make_block_ptr(beta_ptr + beta_bh_start,
                                        shape=(1, N),
                                        strides=(stride_beta0, 1),
                                        offsets=(0, chunk_start),
                                        block_shape=(CHUNK_SIZE, 1),
                                        order=(1, 0))

    A_row_idxs = (pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE))[:, None]
    A_row_mask = (A_row_idxs < N)
    A_col_idxs = tl.arange(0, CHUNK_SIZE)[None, :]
    A_block_ptr = A_bh_start + stride_A1 * A_row_idxs + A_col_idxs
    A_diag_mask = (A_col_idxs < A_row_idxs) & A_row_mask

    k = tl.load(k_ptr + k_block_ptr, boundary_check=(0, 1), padding_option="zero")
    k_T = tl.load(k_ptr + k_tranpose_block_ptr, boundary_check=(0, 1), padding_option="zero")
    beta = tl.load(beta_ptr + beta_block_ptr, boundary_check=(0, 1), padding_option="zero")

    A_pre_diag = -beta * tl.dot(k, k_T)
    tl.store(A_ptr + A_block_ptr, A_pre_diag, mask=A_diag_mask) 
    #NOTE final chunk will be of shape (actual chunk size x CHUNK_SIZE)
    #NOTE need to slice be columns to get the true diag matrix or modify test
    

    # k_row_idxs = (pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE))[:, None]
    # v_row_idxs = (pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE))[:, None]
    # A_row_idxs = (pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE))[:, None]

    # k_row_mask = (k_row_idxs < N)
    # v_row_mask = (v_row_idxs < N)
    # A_row_mask = (A_row_idxs < N)

    # k_col_idxs = tl.arange(0, d_k)[None, :]
    # v_col_idxs = tl.arange(0, d_v)[None, :]
    # A_col_idxs = tl.arange(0, CHUNK_SIZE)[None, :]
    # beta_col_idxs = pid_chunk * CHUNK_SIZE + tl.arange(0, CHUNK_SIZE)

    # beta_col_mask = (beta_col_idxs < N)[:, None]

    # k_block_ptr = k_bh_start + stride_k1 * k_row_idxs + k_col_idxs
    # v_block_ptr = v_bh_start + stride_v1 * v_row_idxs + v_col_idxs
    # A_block_ptr = A_bh_start + stride_A1 * A_row_idxs + A_col_idxs
    # beta_block_ptr = (beta_bh_start + beta_col_idxs)[:, None]

    # k = tl.load(k_ptr + k_block_ptr, mask=k_row_mask, other=0.0)
    # beta = tl.load(beta_ptr + beta_block_ptr, mask=beta_col_mask, other=0.0)

    # A_pre_diag = -beta * tl.dot(k, )

def compute_WU(k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
               CHUNK_SIZE: int = 64):
    #NOTE actually computing A for now
    # B, H, N, d_k = k.shape
    # d_v = v.shape[-1]

    # A = torch.zeros((B, H, N, CHUNK_SIZE))
    raise NotImplementedError