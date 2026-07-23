# import os
# os.environ['TRITON_INTERPRET'] = '1'

import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def naive_delta_net_fwd_kernel():
    raise NotImplementedError

def one_chunk_delta_net_fwd():
    raise NotImplementedError

def naive_delta_new_fwd():
    raise NotImplementedError