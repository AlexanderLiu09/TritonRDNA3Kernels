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
                               BLOCK_Q_ROW: tl.constexpr, BLOCK_KV_ROW: tl.constexpr, BLOCK_COL: tl.constexpr):
    pid_col = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_bh_start = pid_bh * stride_q0
    k_bh_start = pid_bh * stride_k0
    v_bh_start = pid_bh * stride_v0
    o_bh_start = pid_bh * stride_o0
    S_bh_start = pid_bh * stride_S0


    col_start = pid_col * BLOCK_COL
    #initialize pointers
    S_block_ptr = tl.make_block_ptr(S_ptr + S_bh_start, (d_k, d_v), (stride_S1, stride_S2),
                                    (0, col_start), (d_k, BLOCK_COL), (1, 0))
    
    S = tl.load(S_block_ptr, boundary_check=(0, 1), padding_option="zero")
    
    #iterating through chunks
    for chunk_start in range(0, N, CHUNK_SIZE):
        q_chunk_ptr = tl.make_block_ptr(q_ptr + q_bh_start, 
                                        shape = (N, d_k), 
                                        strides = (stride_q1, stride_q2),
                                        offsets = (chunk_start, 0), 
                                        block_shape = (CHUNK_SIZE, d_k), 
                                        order = (1, 0))       
            
        k_chunk_ptr = tl.make_block_ptr(k_ptr + k_bh_start, 
                                        shape = (d_k, N), 
                                        strides = (stride_k2, stride_k1),
                                        offsets = (chunk_start, 0), 
                                        block_shape = (d_k, CHUNK_SIZE), 
                                        order = (0, 1)) #transposed
        
        v_chunk_ptr = tl.make_block_ptr(v_ptr + v_bh_start, 
                                        shape = (N, d_v), 
                                        strides = (stride_v1, stride_v2),
                                        offsets = (chunk_start, col_start), 
                                        block_shape = (CHUNK_SIZE, BLOCK_COL), 
                                        order = (1, 0))   

        o_chunk_ptr = tl.make_block_ptr(o_ptr + o_bh_start, 
                                        shape = (N, d_k), 
                                        strides = (stride_o1, stride_o2),
                                        offsets = (chunk_start, col_start), 
                                        block_shape = (CHUNK_SIZE, BLOCK_COL), 
                                        order = (1, 0))  
           
        for qo_row_start in range(0, CHUNK_SIZE, BLOCK_Q_ROW):
            idx_q = (qo_row_start + tl.arange(0, BLOCK_Q_ROW))[:, None]   

            q_block_ptr = tl.make_block_ptr(q_chunk_ptr, 
                                            shape = (CHUNK_SIZE, d_k),
                                            strides = (CHUNK_SIZE, 1), #NOTE replace stride 1 with stride_q2?
                                            offsets = (qo_row_start, 0),
                                            block_shape = (BLOCK_Q_ROW, d_k))
            
            o_block_ptr = tl.make_block_ptr(o_chunk_ptr, 
                                            shape = (CHUNK_SIZE, d_v),
                                            strides = (CHUNK_SIZE, 1),
                                            offsets = (qo_row_start, 0),
                                            block_shape = (BLOCK_Q_ROW, d_v))
            
            q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            inter = tl.dot(q, S)
            intra_acc = tl.zeros((BLOCK_Q_ROW, BLOCK_COL), dtype=tl.float32)
            
            for kv_row_start in range(0, CHUNK_SIZE, BLOCK_KV_ROW):
                idx_k = (kv_row_start + tl.arange(0, BLOCK_KV_ROW))[None, :]
                causal_mask = (idx_q >= idx_k)
                k_block_ptr = #TODO#tl.make_block_ptr(k_chunk_ptr, 
                                                # shape = (d_k, CHUNK_SIZE),
                                                # strides = (CHUNK_SIZE, 1),
                                                # offsets = (kv_row_start, 0),
                                                # block_shape = (BLOCK_KV_ROW, BLOCK_COL))

                v_block_ptr = tl.make_block_ptr(v_chunk_ptr, 
                                                shape = (CHUNK_SIZE, BLOCK_COL),
                                                strides = (CHUNK_SIZE, 1),
                                                offsets = (kv_row_start, 0),
                                                block_shape = (BLOCK_KV_ROW, BLOCK_COL))
                
                k_T = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
                v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero") 
                
                P = tl.dot(q, k_T)
                P = tl.where(causal_mask, P, 0.0)

                intra_acc += tl.dot(P, v)

            tl.store(o_block_ptr, inter + intra_acc, boundary_check=(0, 1))

           

def chunk_linear_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               BLOCK_Q_ROW: int = 64, BLOCK_KV_ROW: int = 64,
                               BLOCK_COL: int = 64, CHUNK_SIZE: int = 16, 
                               S: torch.Tensor = None):
    assert q.shape == k.shape, "Q, K must have the same shape"
    assert q.shape[:-1] == v.shape[:-1], "Q, K, V must have same B, H, N dims"


    #TODO permute to match FLA shapes??
    q, k, v = [x.contiguous().view(B*H, N, -1) for x in [q, k, v]]
    B, H, N, d_k = q.shape
    d_v = v.shape[-1]

    if S is None:
        S = torch.zeros((B*H, d_k, d_v), device=v.device, dtype=v.dtype)
    else:
        assert S.shape[:2] == q.shape[:2], "S must have same B, H dims as Q/K/V"
        S = S.contiguous().view(-1, d_k, d_v)

    o = torch.empty((B*H, N, d_v), device=v.device, dtype=v.dtype)
    grid = lambda meta: (triton.cdiv(d_v, meta["BLOCK_COL"]), B*H,)

    chunk_linear_attention_fwd_kernel[grid](q, k, v, o, S, 
                                            q.stride(0), q.stride(1), q.stride(2),
                                            k.stride(0), k.stride(1), k.stride(2),
                                            v.stride(0), v.stride(1), v.stride(2),
                                            o.stride(0), o.stride(1), o.stride(2),
                                            S.stride(0), S.stride(1), S.stride(2),
                                            N, CHUNK_SIZE, d_k, d_v, 
                                            BLOCK_Q_ROW, BLOCK_KV_ROW, BLOCK_COL)
    return o.view(B, H, N, d_v)