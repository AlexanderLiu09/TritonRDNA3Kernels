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
                               N_q, N_kv, scale, d_k: tl.constexpr, d_v: tl.constexpr, 
                               BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr,
                               causal: tl.constexpr):
    """Forward flash-attention. Each program computes one (BLOCK_r, d_v) output
    tile for a single (batch, head) slice: O = softmax(Q @ K^T * scale) @ V.

    Uses the online-softmax (streaming) formulation, so the full N x N score
    matrix is never materialized. A query row-block sweeps the key/value blocks
    once, maintaining a running row max m, running normalizer l, and running
    output accumulator o_acc; l and o_acc are rescaled by exp(m_old - m_new) each
    step and the normalization is deferred to a single divide at the end. All
    reductions and accumulators are fp32; operands are narrowed to the input
    dtype only at the two tl.dot boundaries (Q @ K^T and P @ V), which keeps the
    WMMA path without compounding accumulation error. When causal, a query block
    caps its loop at its own diagonal (skipping fully-future key blocks) and masks
    keys j > i on the diagonal block.

    Tensors are 3D with axis 0 = batch-head, axis 1 = sequence, and axis 2 =
    head dimension. Query and KV sequence lengths may differ.
        Q: (B*H, N_q,  d_k), query chunks of (BLOCK_r, d_k)
        K: (B*H, N_kv, d_k), key chunks of (BLOCK_c, d_k), loaded transposed
           to (d_k, BLOCK_c)
        V: (B*H, N_kv, d_v), value chunks of (BLOCK_c, d_v)
        O: (B*H, N_q,  d_v), output chunks of (BLOCK_r, d_v)

    Args:
        q_ptr, k_ptr, v_ptr, o_ptr: pointers to the 3D Q, K, V, O tensors.
        stride_q0/q1/q2 ... stride_o0/o1/o2: batch-head/sequence/head-dim strides
            of each tensor. Each tensor uses its OWN axis-0 stride for the
            batch-head offset (required when d_k != d_v).
        N_q: query sequence length.
        N_kv: key/value sequence length.
        scale: softmax scale, folded into the scores (typically 1/sqrt(d_k)).
        d_k, d_v: query/key and value head dims (constexpr).
        BLOCK_r, BLOCK_c: query-row and key-col tile sizes (constexpr). Multiples
            of 16 keep tl.dot on the 16x16x16 WMMA path.
        causal: if True, apply diagonal causal masking and skip fully-future key
            blocks. This mode currently assumes square prefill, N_q == N_kv.
            KV-cache decode supplies no future keys, so it uses causal=False.
            constexpr, so non-causal specializes to a mask-free kernel.
    """
    # Grid: axis 0 = query row-block; axis 1 = (batch, head) slice.
    pid_qo = tl.program_id(0)
    pid_bh = tl.program_id(1)

    if causal:
        idx_r = (pid_qo * BLOCK_r + tl.arange(0, BLOCK_r))[:, None]
        stop = (pid_qo + 1) * BLOCK_r
    else:
        stop = N_kv

    q_bh_start = pid_bh * stride_q0
    k_bh_start = pid_bh * stride_k0
    v_bh_start = pid_bh * stride_v0
    o_bh_start = pid_bh * stride_o0

    qo_N_start = pid_qo * BLOCK_r

    q_block_ptr = tl.make_block_ptr(q_ptr + q_bh_start, (N_q, d_k), (stride_q1, stride_q2),
                                    (qo_N_start, 0), 
                                    (BLOCK_r, d_k), (1, 0))
    
    k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start, (d_k, N_kv), (stride_k2, stride_k1),
                                    (0, 0), 
                                    (d_k, BLOCK_c), (0, 1)) #transposed
    
    v_block_ptr = tl.make_block_ptr(v_ptr + v_bh_start, (N_kv, d_v), (stride_v1, stride_v2),
                                    (0, 0), 
                                    (BLOCK_c, d_v), (1, 0))
    
    o_block_ptr = tl.make_block_ptr(o_ptr + o_bh_start, (N_q, d_v), (stride_o1, stride_o2),
                                    (qo_N_start, 0), 
                                    (BLOCK_r, d_v), (1, 0))

    q = tl.load(q_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 

    l = tl.zeros((BLOCK_r, 1), dtype=tl.float32)
    m = tl.full((BLOCK_r, 1), value=float('-inf'), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_r, d_v), dtype=tl.float32)

    #NOTE: Check chache dir later to check where chunks are materialized
    for start_c in range(0, stop, BLOCK_c):
        idx_c = (start_c + tl.arange(0, BLOCK_c))[None, :]
        neg_inf_mask = (idx_c < N_kv)

        if causal:
            neg_inf_mask = (idx_r >= idx_c) & neg_inf_mask

        k_T = tl.load(k_block_ptr, boundary_check=(0, 1),
                    padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1),
                    padding_option="zero") 
        
        S = tl.dot(q, k_T) * scale #sdpa scaling
        S = tl.where(neg_inf_mask, S, float('-inf'))
        
        S_rowmax = tl.max(S, axis=1, keep_dims=True)
        new_m = tl.where(S_rowmax > m, S_rowmax, m)
        P = tl.exp(S - new_m)
        rescale_factor = tl.exp(m - new_m)

        l = rescale_factor * l + tl.sum(P, axis=1, keep_dims=True)

        o_acc = rescale_factor * o_acc + tl.dot(P.to(v.dtype), v) #downcast to fp/bf16 for tl.dot
        k_block_ptr = tl.advance(k_block_ptr, (0, BLOCK_c))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_c, 0))
        m = new_m

    o_acc /= l
    tl.store(o_block_ptr, o_acc.to(o_ptr.dtype.element_ty), boundary_check=(0, 1))

def flash_attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool,
                        BLOCK_r: int = 64, BLOCK_c: int = 64, num_warps: int = 4):
    """Launch flash_attention_fwd_kernel to compute attention over a 4D batch.

    Flattens (B, H) into a single B*H program axis (attention is independent per
    (b, h)). Inputs are forced contiguous so the flatten is a zero-copy view with
    canonical row-major strides. Query length N_q may differ from key/value length
    N_kv, which supports one-token KV-cache decode.

    Args:
        q: queries, shape (B, H, N_q, d_k).
        k: keys, shape (B, H, N_kv, d_k). Must share B, H, and d_k with q.
        v: values, shape (B, H, N_kv, d_v). Must share B, H, and N_kv with k;
            d_v may differ from d_k.
        causal: if True, mask key positions j > query position i. The current
            diagonal mask is valid for square prefill only, where N_q == N_kv.
            For decode with a KV cache, pass causal=False because the cache
            contains only valid past and current keys.
        BLOCK_r, BLOCK_c: query-row and key-col tile sizes. Defaults are
            conservative for the RDNA3 LDS budget; re-tune in Phase 6.

    Returns:
        out: attention output, shape (B, H, N_q, d_v), same dtype as v.
    """
    assert k.shape[:-1] == v.shape[:-1], "K, V must have same B, H, N dims"
    assert q.shape[:2] == k.shape[:2], "Q, K, V must have same B, H dims"
    assert q.shape[-1] == k.shape[-1], "Q, K must have same head dim"
    
    q, k, v = [x.contiguous() for x in [q, k, v]] #enforce contiguous qkv
    B, H, N_q, d_k = q.shape
    N_kv, d_v = v.shape[-2], v.shape[-1]
    q_flat = q.view(-1, N_q, d_k)
    k_flat = k.view(-1, N_kv, d_k)
    v_flat = v.view(-1, N_kv, d_v)

    scale = 1.0 / (d_k**(1/2))
    o = torch.empty((B*H, N_q, d_v), device=v.device, dtype=v.dtype)

    grid = lambda meta: (triton.cdiv(N_q, meta["BLOCK_r"]), B*H,)
    flash_attention_fwd_kernel[grid](q_flat, k_flat, v_flat, o,
                                     q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
                                     k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
                                     v_flat.stride(0), v_flat.stride(1), v_flat.stride(2),
                                     o.stride(0), o.stride(1), o.stride(2), 
                                     N_q, N_kv, scale, d_k, d_v,
                                     BLOCK_r, BLOCK_c, causal, num_warps=num_warps)
    return o.view(B, H, N_q, d_v)
