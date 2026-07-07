import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def flash_attention_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, 
                               stride_q0, stride_q1, stride_k0, stride_k1, 
                               stride_v0, stride_v1, stride_o0, stride_o1,
                               N, scale, d_k: tl.constexpr, d_v: tl.constexpr, 
                               BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr):
    #SHAPES
    #Q: (N x d_k), want to load chunks of (BLOCK_r, d_k)
    #K: (N x d_k), want to load chunks of (BLOCK_c, d_k)
    #V: (N x d_v), want to load chunks of (BLOCK_c, d_v)
    #O: (N x d_v), want to write chunks of (BLOCK_r, d_v)
    pid_qo = tl.program_id(0)

    q_block_ptr = tl.make_block_ptr(q_ptr, (N, d_k), (stride_q0, stride_q1),
                                    (pid_qo * BLOCK_r, 0), (BLOCK_r, d_k), (1, 0))
    
    k_block_ptr = tl.make_block_ptr(k_ptr, (d_k, N), (stride_k1, stride_k0),
                                    (0, 0), (d_k, BLOCK_c), (0, 1)) #transposed
    
    v_block_ptr = tl.make_block_ptr(v_ptr, (N, d_v), (stride_v0, stride_v1),
                                    (0, 0), (BLOCK_c, d_v), (1, 0))
    
    o_block_ptr = tl.make_block_ptr(o_ptr, (N, d_v), (stride_o0, stride_o1),
                                    (pid_qo * BLOCK_r, 0), (BLOCK_r, d_v), (1, 0))

    l = tl.zeros((BLOCK_r, 1), dtype=tl.float32)
    m = tl.full((BLOCK_r, 1), value=float('-inf'), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_r, d_v), dtype=tl.float32)

    for start_c in range(0, N, BLOCK_c):
        idx_c = start_c + tl.arange(0, BLOCK_c)
        mask_c = (idx_c < N)[None, :]
        
        q = tl.load(q_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 
        k_T = tl.load(k_block_ptr, boundary_check=(0, 1),
                    padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 
        
        S = tl.dot(q, k_T) * scale #sdpa scaling
        S = tl.where(mask_c, S, float('-inf'))
        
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
    assert q.shape[-2] == v.shape[-2], "Q, K, and V must have same seqlen"

    if causal:
        raise NotImplementedError
    
    seqlen, d_k, d_v = q.shape[-2], q.shape[-1], v.shape[-1]
    scale = 1.0 / (d_k**(1/2))
    o = torch.empty(v.shape, device=v.device, dtype=v.dtype)

    grid = lambda meta: (triton.cdiv(seqlen, meta["BLOCK_r"]),)
    flash_attention_fwd_kernel[grid](q, k, v, o,
                                     q.stride(-2), q.stride(-1),
                                     k.stride(-2), k.stride(-1),
                                     v.stride(-2), v.stride(-1),
                                     o.stride(-2), o.stride(-1), seqlen, scale, d_k, d_v,
                                     BLOCK_r, BLOCK_c)
    return o