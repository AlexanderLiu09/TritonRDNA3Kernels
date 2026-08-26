import triton
import triton.language as tl
import torch

@triton.jit
def _causal_conv_prefill_kernel(qkv_in_ptr, weight_ptr, qkv_out_ptr,
                               seqlen, HD, W: tl.constexpr,
                               BLOCK_T: tl.constexpr, BLOCK_HD: tl.constexpr,
                               USE_SILU: tl.constexpr):
    #SHAPES
    #qkv_in/out: (B, T, 8192)
    pid_hd = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_b = tl.program_id(2)

    stride_QKVb = seqlen * HD
    stride_QKVt = HD

    batch_start = pid_b * stride_QKVb
    hd_start = pid_hd * BLOCK_HD
    t_start = pid_t * BLOCK_T

    #make block pointers
    QKV_in_1d_ptr = tl.make_block_ptr(qkv_in_ptr + batch_start,
                                         shape=(seqlen, HD),
                                         strides=(stride_QKVt, 1),
                                         offsets=(t_start - (W - 1), hd_start),
                                         block_shape=(BLOCK_T, BLOCK_HD),
                                         order=(1, 0))

    QKV_out_1d_ptr = tl.make_block_ptr(qkv_out_ptr + batch_start,
                                          shape=(seqlen, HD),
                                          strides=(stride_QKVt, 1),
                                          offsets=(t_start, hd_start),
                                          block_shape=(BLOCK_T, BLOCK_HD),
                                          order=(1, 0))

    acc = tl.zeros((BLOCK_T, BLOCK_HD), dtype=tl.float32)
    weight_base_ptr = weight_ptr + W * (hd_start + tl.arange(0, BLOCK_HD))

    for j in tl.static_range(W):
        QKV_block = tl.load(QKV_in_1d_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
        weight = tl.load(weight_base_ptr + j).to(tl.float32)

        acc += QKV_block * weight[None, :]

        QKV_in_1d_ptr = tl.advance(QKV_in_1d_ptr, (1, 0))


    if USE_SILU:
        acc *= tl.sigmoid(acc)

    tl.store(QKV_out_1d_ptr, acc.to(QKV_out_1d_ptr.dtype.element_ty), 
             boundary_check=(0,))


@triton.jit
def _causal_conv_decode_kernel(qkv_in_ptr, weight_ptr, cache_in_ptr, 
                               qkv_out_ptr, cache_out_ptr, HD,
                               W: tl.constexpr, BLOCK_HD: tl.constexpr, USE_SILU: tl.constexpr):
    pid_hd = tl.program_id(0)
    pid_b = tl.program_id(1)

    QKV_batch_start = pid_b * HD
    cache_batch_start = QKV_batch_start * W
    hd_start = pid_hd * BLOCK_HD

    QKV_in_1d_ptr = tl.make_block_ptr(qkv_in_ptr + QKV_batch_start,
                                        shape=(HD,),
                                        strides=(1,),
                                        offsets=(hd_start,),
                                        block_shape=(BLOCK_HD,),
                                        order=(0,))

    cache_in_block_ptr = tl.make_block_ptr(cache_in_ptr + cache_batch_start,
                                           shape=(HD, W),
                                           strides=(W, 1),
                                           offsets=(hd_start, 1),
                                           block_shape=(BLOCK_HD, W),
                                           order=(1, 0))

    QKV_out_1d_ptr = tl.make_block_ptr(qkv_out_ptr + QKV_batch_start,
                                            shape=(HD,),
                                            strides=(1,),
                                            offsets=(hd_start,),
                                            block_shape=(BLOCK_HD,),
                                            order=(0,))
    
    cache_out_block_ptr = tl.make_block_ptr(cache_out_ptr + cache_batch_start,
                                           shape=(HD, W),
                                           strides=(W, 1),
                                           offsets=(hd_start, 0),
                                           block_shape=(BLOCK_HD, W),
                                           order=(1, 0))

    weight_block_ptr = tl.make_block_ptr(weight_ptr,
                                         shape=(HD, W),
                                         strides=(W, 1),
                                         offsets=(hd_start, 0),
                                         block_shape=(BLOCK_HD, W),
                                         order=(1, 0))

    cache_block = tl.load(cache_in_block_ptr, boundary_check=(1,),
                          padding_option="zero").to(tl.float32)
    weight_block = tl.load(weight_block_ptr).to(tl.float32)
    QKV_block = tl.load(QKV_in_1d_ptr).to(tl.float32)

    col_idxs = tl.arange(0, W)
    cache_block = tl.where(col_idxs == (W - 1), QKV_block[:, None], cache_block)
    acc = tl.sum(cache_block * weight_block, axis=1, keep_dims=False)

    if USE_SILU:
        acc *= tl.sigmoid(acc)

    tl.store(cache_out_block_ptr, cache_block.to(cache_out_ptr.dtype.element_ty))
    tl.store(QKV_out_1d_ptr, acc.to(qkv_out_ptr.dtype.element_ty))
    


def causal_conv_prefill(qkv_in: torch.Tensor, weight: torch.Tensor, qkv_out: torch.Tensor = None,
                        BLOCK_T: int = 64, BLOCK_HD: int = 64, USE_SILU: bool = True,
                        return_cache: bool = False, num_warps: int = 8):
    B, seqlen, HD = qkv_in.shape
    W = weight.shape[-1]
    
    if qkv_out is None:
        qkv_out = torch.empty_like(qkv_in)

    assert HD % BLOCK_HD == 0, "HD must be divisible by BLOCK_HD"
    assert weight.shape[0] == HD, "weights must have as many channels as qkv"
    assert B * triton.cdiv(seqlen, BLOCK_T) * BLOCK_T * HD < 2**31, "numel must be less than int32 max val"
    assert qkv_out.shape == qkv_in.shape, "output qkv buffer must have identical shape as input qkv"
    
    if return_cache:
        cache = torch.zeros((B, HD, W), dtype=qkv_out.dtype,
                            device=qkv_out.device)
        n = min(W, seqlen)
        cache[:, :, W - n:] = qkv_in[:, -n:, :].transpose(1, 2)
        
    for name, x in [("qkv_in", qkv_in), ("weight", weight), ("qkv_out", qkv_out)]:
            assert x.is_contiguous(), f"{name} must be contiguous"
    

    grid = lambda meta: ((HD // meta["BLOCK_HD"]),
                         triton.cdiv(seqlen, meta["BLOCK_T"]), B)
    _causal_conv_prefill_kernel[grid](qkv_in, weight, qkv_out, 
                                      seqlen, HD, W, BLOCK_T,
                                      BLOCK_HD, USE_SILU,
                                      num_warps=num_warps)

    if return_cache:
        return qkv_out, cache
    return qkv_out


def causal_conv_decode(qkv_in: torch.Tensor, weight: torch.Tensor, cache_in: torch.Tensor,
                       qkv_out: torch.Tensor = None, cache_out: torch.Tensor = None, BLOCK_HD: int = 64,
                       USE_SILU: bool = True, return_cache: bool = True, num_warps: int = 8):
    B, HD = qkv_in.shape[0], qkv_in.shape[-1]
    W = weight.shape[-1]

    if qkv_out is None:
        qkv_out = torch.empty_like(qkv_in)
    
    if cache_out is None:
        cache_out = torch.empty_like(cache_in)
    
    assert HD % BLOCK_HD == 0, "HD must be divisible by BLOCK_HD"
    assert weight.shape[0] == HD, "weights must have as many channels as qkv"
    assert qkv_out.shape == qkv_in.shape, "output qkv buffer must have identical shape as input qkv"
    assert cache_out.shape == cache_in.shape, "output cache buffer must have identical shape as input cache"
    
    for name, x in [("qkv_in", qkv_in), ("weight", weight), ("qkv_out", qkv_out),
                        ("cache_in", cache_in), ("cache_out", cache_out)]:
            assert x.is_contiguous(), f"{name} must be contiguous"

    grid = lambda meta: (HD // meta["BLOCK_HD"], B)
    _causal_conv_decode_kernel[grid](qkv_in, weight, cache_in,
                                     qkv_out, cache_out, HD,
                                     W, BLOCK_HD, USE_SILU,
                                     num_warps=num_warps)
    if return_cache:
        return qkv_out, cache_out
    return qkv_out