import triton
import triton.language as tl
import torch

@triton.jit
def _delta_net_fused_decode_kernel(qkv_ptr, cache_ptr, weight_ptr, 
                                    a_ptr, b_ptr, a_log_ptr,
                                    dt_bias_ptr, S_ptr, o_ptr,
                                    H_QK: tl.constexpr, H_V: tl.constexpr,
                                    d_k: tl.constexpr, d_v: tl.constexpr,
                                    USE_GATE: tl.constexpr, USE_SILU: tl.constexpr, 
                                    NORMALIZE_QK: tl.constexpr):
    pid_col = tl.program_id(0)
    pid_bh = tl.program_id(1) #defined as batch_idx + V_head_idx, 
                              #so 0 + 0, 0 + 1, 0 + 2 ... 0 + 15
                              # 1 + 0, 1 + 1, ...

    batch_idx = pid_bh // H_V
    V_head_idx = pid_bh % H_V
    QK_head_idx = V_head_idx // (H_V // H_QK)
    raise NotImplementedError


def delta_net_fused_decode():
    raise NotImplementedError 