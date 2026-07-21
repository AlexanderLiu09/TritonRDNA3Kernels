import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev


@triton.jit
def chunk_linear_attention_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S_ptr, 
                               stride_q0, stride_q1, stride_q2,
                               stride_k0, stride_k1, stride_k2,
                               stride_v0, stride_v1, stride_v2,
                               stride_o0, stride_o1, stride_o2,
                               stride_S0, stride_S1, stride_S2,
                               N, CHUNK_SIZE: tl.constexpr, d_k: tl.constexpr, d_v: tl.constexpr, 
                               BLOCK_QO_ROW: tl.constexpr, BLOCK_KV_ROW: tl.constexpr, BLOCK_SV_COL: tl.constexpr):
    raise NotImplementedError

def chunk_linear_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               BLOCK_QO_ROW: int = 64, BLOCK_KV_ROW: int = 64,
                               BLOCK_SV_COL: int = 64, CHUNK_SIZE: int = 16, 
                               inital_state: torch.Tensor = None):
    assert q.shape == k.shape, "Q, K must have the same shape"
    assert q.shape[:-1] == v.shape[:-1], "Q, K, V must have same B, H, N dims"

    B, H, N, d_k = q.shape
    q, k, v = [x.contiguous().view(B*H, N, -1) for x in [q, k, v]]
    d_v = v.shape[-1]

    if inital_state is None:
        S = torch.zeros((B*H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        assert inital_state.shape[:2] == (B, H), f"S must have same B, H dims as Q/K/V S: {inital_state.shape} Q: {q.shape}"
        assert inital_state.shape[-2] == d_k, "S must have d_k rows per batch/head"
        assert inital_state.shape[-1] == d_v, "S must have d_v cols per batch/head"
        S = torch.empty((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
        S.copy_(inital_state)
        S = S.view(B*H, d_k, d_v)

    o = torch.empty((B*H, N, d_v), device=v.device, dtype=v.dtype)
    grid = lambda meta: (triton.cdiv(d_v, meta["BLOCK_SV_COL"]), B*H,)

    chunk_linear_attention_fwd_kernel[grid](q, k, v, o, S, 
                                            q.stride(0), q.stride(1), q.stride(2),
                                            k.stride(0), k.stride(1), k.stride(2),
                                            v.stride(0), v.stride(1), v.stride(2),
                                            o.stride(0), o.stride(1), o.stride(2),
                                            S.stride(0), S.stride(1), S.stride(2),
                                            N, d_k, d_v, 
                                            BLOCK_QO_ROW, BLOCK_KV_ROW, BLOCK_SV_COL)
    return o.view(B, H, N, d_v), S.view(B, H, d_k, d_v)