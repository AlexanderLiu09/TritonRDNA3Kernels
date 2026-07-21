# import os
# os.environ['TRITON_INTERPRET'] = '1'

import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def naive_chunk_linear_attention_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S_ptr, 
                               stride_q0, stride_q1, stride_q2,
                               stride_k0, stride_k1, stride_k2,
                               stride_v0, stride_v1, stride_v2,
                               stride_o0, stride_o1, stride_o2,
                               stride_S0, stride_S1, stride_S2,
                               CHUNK_SIZE: tl.constexpr, d_k: tl.constexpr, d_v: tl.constexpr, 
                               BLOCK_QO_ROW: tl.constexpr, BLOCK_KV_ROW: tl.constexpr, BLOCK_SV_COL: tl.constexpr):
    
    pid_col = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_bh_start = pid_bh * stride_q0
    k_bh_start = pid_bh * stride_k0
    v_bh_start = pid_bh * stride_v0
    o_bh_start = pid_bh * stride_o0
    S_bh_start = pid_bh * stride_S0

    col_start = pid_col * BLOCK_SV_COL
    # #initialize pointers
    S_block_ptr = tl.make_block_ptr(S_ptr + S_bh_start, 
                                    shape=(d_k, d_v), 
                                    strides=(stride_S1, stride_S2),
                                    offsets=(0, col_start), 
                                    block_shape=(d_k, BLOCK_SV_COL), 
                                    order=(1, 0))
    
    S = tl.load(S_block_ptr, boundary_check=(0, 1), padding_option="zero")

    q_block_ptr = tl.make_block_ptr(q_ptr + q_bh_start,
                                    shape=(CHUNK_SIZE, d_k),
                                    strides=(stride_q1, stride_q2),
                                    offsets=(0, 0),
                                    block_shape=(BLOCK_QO_ROW, d_k),
                                    order=(1, 0))
    
    o_block_ptr = tl.make_block_ptr(o_ptr + o_bh_start,
                                    shape=(CHUNK_SIZE, d_v),
                                    strides=(stride_o1, stride_o2),
                                    offsets=(0, col_start),
                                    block_shape=(BLOCK_QO_ROW, BLOCK_SV_COL),
                                    order=(1, 0))
    
    for qo_row_start in range(0, CHUNK_SIZE, BLOCK_QO_ROW):
        k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
                                    shape=(d_k, CHUNK_SIZE),
                                    strides=(stride_k2, stride_k1),
                                    offsets=(0, 0),
                                    block_shape=(d_k, BLOCK_KV_ROW),
                                    order=(0, 1))

        v_block_ptr = tl.make_block_ptr(v_ptr + v_bh_start, 
                                    shape=(CHUNK_SIZE, d_v),
                                    strides=(stride_v1, stride_v2),
                                    offsets=(0, col_start),
                                    block_shape=(BLOCK_KV_ROW, BLOCK_SV_COL),
                                    order=(1, 0))

        idx_q = (qo_row_start + tl.arange(0, BLOCK_QO_ROW))[:, None]
        mask_q = (idx_q < CHUNK_SIZE)
        
        q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        o_acc = tl.dot(q, S.to(q.dtype)) #downcasting since S accumulates in fp32
        
        for kv_row_start in range(0, CHUNK_SIZE, BLOCK_KV_ROW):
                idx_k = (kv_row_start + tl.arange(0, BLOCK_KV_ROW))[None, :]
                mask_k = (idx_k < CHUNK_SIZE)
                causal_mask = (idx_q >= idx_k) & (mask_q & mask_k)

                k_T = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
                v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")
    
                P = tl.dot(q, k_T)
                P = tl.where(causal_mask, P, 0.0)

                o_acc = tl.dot(P.to(v.dtype), v, o_acc)
                k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_KV_ROW))
                v_block_ptr = tl.advance(v_block_ptr, (BLOCK_KV_ROW, 0))

        tl.store(o_block_ptr, o_acc.to(o_ptr.dtype.element_ty), boundary_check=(0, 1))
        q_block_ptr = tl.advance(q_block_ptr, (BLOCK_QO_ROW, 0))
        o_block_ptr = tl.advance(o_block_ptr, (BLOCK_QO_ROW, 0))

    #reset pointer
    k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start,
                                    shape=(d_k, CHUNK_SIZE),
                                    strides=(stride_k2, stride_k1),
                                    offsets=(0, 0),
                                    block_shape=(d_k, BLOCK_KV_ROW),
                                    order=(0, 1))

    v_block_ptr = tl.make_block_ptr(v_ptr + v_bh_start, 
                                    shape=(CHUNK_SIZE, d_v),
                                    strides=(stride_v1, stride_v2),
                                    offsets=(0, col_start),
                                    block_shape=(BLOCK_KV_ROW, BLOCK_SV_COL),
                                    order=(1, 0))
    
    #state update
    for kv_row_start in range(0, CHUNK_SIZE, BLOCK_KV_ROW):
        k_T = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")
        
        S += tl.dot(k_T, v)
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_KV_ROW))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_KV_ROW, 0))

    tl.store(S_block_ptr, S, boundary_check=(0, 1))

def one_chunk_linear_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               BLOCK_QO_ROW: int = 16, BLOCK_KV_ROW: int = 16,
                               BLOCK_SV_COL: int = 16,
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

    naive_chunk_linear_attention_fwd_kernel[grid](q, k, v, o, S, 
                                            q.stride(0), q.stride(1), q.stride(2),
                                            k.stride(0), k.stride(1), k.stride(2),
                                            v.stride(0), v.stride(1), v.stride(2),
                                            o.stride(0), o.stride(1), o.stride(2),
                                            S.stride(0), S.stride(1), S.stride(2),
                                            N, d_k, d_v, 
                                            BLOCK_QO_ROW, BLOCK_KV_ROW, BLOCK_SV_COL)
    return o.view(B, H, N, d_v), S.view(B, H, d_k, d_v)

def naive_chunk_linear_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               BLOCK_QO_ROW: int = 16, BLOCK_KV_ROW: int = 16,
                               BLOCK_SV_COL: int = 16, CHUNK_SIZE: int = 64,
                               inital_state: torch.Tensor = None):
    assert q.shape == k.shape, "Q, K must have the same shape"
    assert q.shape[:-1] == v.shape[:-1], "Q, K, V must have same B, H, N dims"

    B, H, N, d_k = q.shape
    q, k, v = [x.contiguous().view(B*H, N, -1) for x in [q, k, v]]
    d_v = v.shape[-1]

    o = torch.empty((B*H, N, d_v), device=v.device, dtype=v.dtype)
    if inital_state is None:
        S = torch.zeros((B*H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        assert inital_state.shape[:2] == (B, H), f"S must have same B, H dims as Q/K/V S: {inital_state.shape} Q: {q.shape}"
        assert inital_state.shape[-2] == d_k, "S must have d_k rows per batch/head"
        assert inital_state.shape[-1] == d_v, "S must have d_v cols per batch/head"
        S = torch.empty((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
        S.copy_(inital_state)
        S = S.view(B*H, d_k, d_v)

    grid = lambda meta: (triton.cdiv(d_v, meta["BLOCK_SV_COL"]), B*H,)
    for chunk_start in range(0, N, CHUNK_SIZE):
        if N - chunk_start >= CHUNK_SIZE:
            stop = chunk_start + CHUNK_SIZE
            chunk_len = CHUNK_SIZE
        else:
            stop = N
            chunk_len = N - chunk_start

        q_chunk, k_chunk, v_chunk, o_chunk = [x[:, chunk_start:stop, :] for x in [q, k, v, o]]  
        naive_chunk_linear_attention_fwd_kernel[grid](q_chunk, k_chunk, v_chunk, o_chunk, S, 
                                            q_chunk.stride(0), q_chunk.stride(1), q_chunk.stride(2),
                                            k_chunk.stride(0), k_chunk.stride(1), k_chunk.stride(2),
                                            v_chunk.stride(0), v_chunk.stride(1), v_chunk.stride(2),
                                            o_chunk.stride(0), o_chunk.stride(1), o_chunk.stride(2),
                                            S.stride(0), S.stride(1), S.stride(2),
                                            chunk_len, d_k, d_v, 
                                            BLOCK_QO_ROW, BLOCK_KV_ROW, BLOCK_SV_COL)
    return o.view(B, H, N, d_v), S.view(B, H, d_k, d_v)