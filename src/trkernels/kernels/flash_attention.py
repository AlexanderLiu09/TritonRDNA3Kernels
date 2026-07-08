# import os
# os.environ['TRITON_INTERPRET'] = '1'

import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def flash_attention_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, 
                               stride_q0, stride_q1, stride_q2,
                               stride_k0, stride_k1, stride_k2,
                               stride_v0, stride_v1, stride_v2,
                               stride_o0, stride_o1, stride_o2,
                               B, H, N, scale, 
                               d_k: tl.constexpr, d_v: tl.constexpr, 
                               BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr,
                               causal: tl.constexpr):
    #SHAPES
    #Q: (B*H x N x d_k), want to load chunks of (BLOCK_r, d_k)
    #K: (B*H x N x d_k), want to load chunks of (BLOCK_c, d_k)
    #V: (B*H x N x d_v), want to load chunks of (BLOCK_c, d_v)
    #O: (B*H x N x d_v), want to write chunks of (BLOCK_r, d_v)
    pid_qo = tl.program_id(0)
    pid_bh = tl.program_id(1)

    if causal:
        idx_r = (pid_qo * BLOCK_r + tl.arange(0, BLOCK_r))[:, None]
        stop = (pid_qo + 1) * BLOCK_r
    else:
        stop = N

    batch_head_start = pid_bh * stride_q0
    qo_start = pid_qo * BLOCK_r

    q_block_ptr = tl.make_block_ptr(q_ptr + batch_head_start, (N, d_k), (stride_q1, stride_q2),
                                    (qo_start, 0), 
                                    (BLOCK_r, d_k), (1, 0))
    
    k_block_ptr = tl.make_block_ptr(k_ptr + batch_head_start, (d_k, N), (stride_k2, stride_k1),
                                    (0, 0), 
                                    (d_k, BLOCK_c), (0, 1)) #transposed
    
    v_block_ptr = tl.make_block_ptr(v_ptr + batch_head_start, (N, d_v), (stride_v1, stride_v2),
                                    (0, 0), 
                                    (BLOCK_c, d_v), (1, 0))
    
    o_block_ptr = tl.make_block_ptr(o_ptr + batch_head_start, (N, d_v), (stride_o1, stride_o2),
                                    (qo_start, 0), 
                                    (BLOCK_r, d_v), (1, 0))

    q = tl.load(q_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 
    #print(f"Q: {q.shape}")

    l = tl.zeros((BLOCK_r, 1), dtype=tl.float32)
    m = tl.full((BLOCK_r, 1), value=float('-inf'), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_r, d_v), dtype=tl.float32)
    # print(f"l: {l.shape}")
    # print(f"m: {m.shape}")
    # print(f"o_acc: {o_acc.shape}")

    for start_c in range(0, stop, BLOCK_c):
        #print("in loop")
        idx_c = start_c + tl.arange(0, BLOCK_c)
        neg_inf_mask = (idx_c < N)[None, :]

        if causal:
            neg_inf_mask = (idx_r >= idx_c) & neg_inf_mask

        k_T = tl.load(k_block_ptr, boundary_check=(0, 1),
                    padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 
        
        S = tl.dot(q, k_T) * scale #sdpa scaling
        S = tl.where(neg_inf_mask, S, float('-inf'))
        #print(f"S: {S.shape}")
        
        S_rowmax = tl.max(S, axis=1, keep_dims=True)
        new_m = tl.where(S_rowmax > m, S_rowmax, m)
        P = tl.exp(S - new_m).to(v.dtype)
        rescale_factor = tl.exp(m - new_m)

        l = rescale_factor * l + tl.sum(P, axis=1, keep_dims=True)

        o_acc = rescale_factor * o_acc + tl.dot(P, v)
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_c))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_c, 0))
        m = new_m

    o_acc /= l
    tl.store(o_block_ptr, o_acc.to(o_ptr.dtype.element_ty), boundary_check=(0, 1))

def flash_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool,
                        BLOCK_r: int = 64, BLOCK_c: int = 64):
    assert q.shape == k.shape, "Q and K must have identical shapes"
    assert q.shape[:-1] == v.shape[:-1], "Q, K, and V must have same B, H, N dims"
    
    q, k, v = [x.contiguous() for x in [q, k, v]] #enforce contiguous qkv
    B, H, N, d_k = q.shape
    d_v = k.shape[-1]
    q_flat = q.view(-1, N, d_k)
    k_flat = k.view(-1, N, d_k)
    v_flat = v.view(-1, N, d_v)

    scale = 1.0 / (d_k**(1/2))
    o = torch.empty(v_flat.shape, device=v.device, dtype=v.dtype)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_r"]), B*H)
    flash_attention_fwd_kernel[grid](q, k, v, o,
                                     q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
                                     k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
                                     v_flat.stride(0), v_flat.stride(1), v_flat.stride(2),
                                     o.stride(0), o.stride(1), o.stride(2), 
                                     B, H, N, scale, d_k, d_v,
                                     BLOCK_r, BLOCK_c, causal)
    return o.view(B, H, N, d_v)