# import os
# os.environ['TRITON_INTERPRET'] = '1'

import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev


@triton.jit
def naive_delta_net_fwd_kernel(k_ptr, v_ptr, w_ptr, u_ptr, beta_ptr, 
                               stride_k0, stride_k1, stride_k2, 
                               stride_v0, stride_v1, stride_v2,
                               stride_w0, stride_w1, stride_w2,
                               stride_u0, stride_u1, stride_u2,
                               stride_beta0, stride_beta1, stride_beta2,
                               CHUNK_SIZE: tl.constexpr, d_k: tl.constexpr, d_v: tl.constexpr,
                               BLOCK_):
    raise NotImplementedError

def one_chunk_delta_net_fwd():
    raise NotImplementedError

def naive_delta_net_fwd():
    raise NotImplementedError