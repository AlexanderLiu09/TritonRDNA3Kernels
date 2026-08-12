import triton
import triton.language as tl
import torch

@triton.jit(do_not_specialize=['seqlen'])
def _delta_net_recurrent_kernel(q_ptr, k_ptr, v_ptr, 
                            beta_ptr, g_ptr, S_in_ptr,
                            o_ptr, S_out_ptr, seqlen, scale,
                            H_QK: tl.constexpr, H_V: tl.constexpr,
                            d_k: tl.constexpr, d_v: tl.constexpr,
                            BLOCK_COL: tl.constexpr,
                            USE_GATE: tl.constexpr, NORMALIZE_QK: tl.constexpr,
                            ):
    #SHAPES
    #q: (B, T, H_QK, d_k)
    #k: (B, T, H_QK, d_k)
    #v: (B, T, H_V, d_v)
    #o: (B, T, H_V, d_v)
    #S: (B, H_V, d_k, d_v)
    #beta: (B, T, H_V)
    #g: (B, T, H_V)
    pid_col = tl.program_id(0)
    pid_bh = tl.program_id(1) #defined as batch_idx + V_head_idx, 
                              #so 0 + 0, 0 + 1, 0 + 2 ... 0 + 16
                              # 1 + 0, 1 + 1, ...

    batch_idx = pid_bh // H_V
    V_head_idx = pid_bh % H_V
    QK_head_idx = V_head_idx // (H_V // H_QK) #i.e. V_head_idx / 2

    stride_QKb = seqlen * H_QK * d_k
    stride_QKt = H_QK * d_k
    stride_QKh = d_k

    stride_VOb = seqlen * H_V * d_v
    stride_VOt = H_V * d_v
    stride_VOh = d_v

    stride_BGb = seqlen * H_V
    stride_BGt = H_V

    #make block ptrs
    col_start = pid_col * BLOCK_COL
    Q_1d_ptr = tl.make_block_ptr(q_ptr + batch_idx * stride_QKb,
                                 shape=(seqlen * H_QK * d_k,),
                                 strides=(1,),
                                 offsets=(QK_head_idx * stride_QKh,),
                                 block_shape=(d_k,),
                                 order=(0,))

    K_1d_ptr = tl.make_block_ptr(k_ptr + batch_idx * stride_QKb,
                                 shape=(seqlen * H_QK * d_k,),
                                 strides=(1,),
                                 offsets=(QK_head_idx * stride_QKh,),
                                 block_shape=(d_k,),
                                 order=(0,))

    V_1d_ptr = tl.make_block_ptr(v_ptr + batch_idx * stride_VOb,
                                 shape=(seqlen * H_V * d_v,),
                                 strides=(1,),
                                 offsets=(V_head_idx * stride_VOh + col_start,),
                                 block_shape=(BLOCK_COL,),
                                 order=(0,))

    O_1d_ptr = tl.make_block_ptr(o_ptr + batch_idx * stride_VOb,
                                 shape=(seqlen * H_V * d_v,),
                                 strides=(1,),
                                 offsets=(V_head_idx * stride_VOh + col_start,),
                                 block_shape=(BLOCK_COL,),
                                 order=(0,))

    S_in_block_ptr = tl.make_block_ptr(S_in_ptr + pid_bh * d_k * d_v, 
                                    shape=(d_k, d_v),
                                    strides=(d_v, 1),
                                    offsets=(0, col_start),
                                    block_shape=(d_k, BLOCK_COL),
                                    order=(1, 0))
    
    S_out_block_ptr = tl.make_block_ptr(S_out_ptr + pid_bh * d_k * d_v, 
                                        shape=(d_k, d_v),
                                        strides=(d_v, 1),
                                        offsets=(0, col_start),
                                        block_shape=(d_k, BLOCK_COL),
                                        order=(1, 0))
    
    beta_t_ptr = beta_ptr + batch_idx * stride_BGb + V_head_idx

    if USE_GATE:
        g_t_ptr = g_ptr + batch_idx * stride_BGb + V_head_idx

    S_block = tl.load(S_in_block_ptr).to(tl.float32)
    eps = 1e-6
    for _ in range(seqlen):
        #NOTE no predication since block sizes should evenly divide dimensions
        Q = tl.load(Q_1d_ptr).to(tl.float32)
        K = tl.load(K_1d_ptr).to(tl.float32)
        beta_t = tl.load(beta_t_ptr).to(tl.float32)


        if NORMALIZE_QK:
            Q /= tl.sqrt(tl.sum(Q * Q) + eps)
            K /= tl.sqrt(tl.sum(K * K) + eps)

        Q *= scale
        V = tl.load(V_1d_ptr).to(tl.float32)

        K_T = K[:, None]
        forget = beta_t * K_T * tl.sum(S_block * K_T, axis=0)
        write = beta_t * K_T * V

        if USE_GATE:
            g_t = tl.exp(tl.load(g_t_ptr)).to(tl.float32)
            S_block = write + g_t * (S_block - forget)
            g_t_ptr += stride_BGt
        else:
            S_block += write - forget

        O = tl.sum(S_block * Q[:, None], axis=0)
        tl.store(O_1d_ptr, O.to(O_1d_ptr.dtype.element_ty))

        
        Q_1d_ptr = tl.advance(Q_1d_ptr, (stride_QKt,)) #move 1 token
        K_1d_ptr = tl.advance(K_1d_ptr, (stride_QKt,))
        V_1d_ptr = tl.advance(V_1d_ptr, (stride_VOt,))
        O_1d_ptr = tl.advance(O_1d_ptr, (stride_VOt,))
        beta_t_ptr += stride_BGt

    tl.store(S_out_block_ptr, S_block.to(S_out_block_ptr.dtype.element_ty))

def delta_net_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                        beta: torch.Tensor, g: torch.Tensor = None, initial_state: torch.Tensor = None,
                        scale: float = None, BLOCK_COL: int = 8, NORMALIZE_QK: bool = True,
                        num_warps: int = 8):
    B, seqlen, H_QK, d_k = q.shape
    H_V, d_v = v.shape[-2], v.shape[-1]
    assert d_v % BLOCK_COL == 0, "BLOCK_COL must evenly divide d_v"
    assert BLOCK_COL == triton.next_power_of_2(BLOCK_COL), "BLOCK_COL must be a power of 2"
    assert d_k == triton.next_power_of_2(d_k), "d_k must be a power of 2"

    if initial_state is None:
        S_in = torch.zeros((B, H_V, d_k, d_v), device=v.device, dtype=torch.float32)
        S_out = S_in
    else:
        S_in = initial_state
        S_out = torch.empty((B, H_V, d_k, d_v), device=v.device, dtype=torch.float32)
    
    for name, x in [("q", q), ("k", k), ("v", v), ("S", S_in), ("beta", beta), ("g", g)]:
            if x is not None:
                assert x.is_contiguous(), f"{name} must be contiguous"
                assert x.numel() < 2**31, f"{name} must have < 2**31 elements due to int32 pointers"

    USE_GATE = g is not None
    if scale is None:
        scale = d_k ** (-1/2)

    o = torch.empty_like(v)
    grid = lambda meta: (triton.cdiv(d_v, meta["BLOCK_COL"]), B*H_V)
    _delta_net_recurrent_kernel[grid](q, k, v, 
                                  beta, g, S_in, o, S_out, seqlen, scale,
                                  H_QK, H_V, d_k, 
                                  d_v, BLOCK_COL, USE_GATE,
                                  NORMALIZE_QK,
                                  num_warps=num_warps)
    return o, S_out