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

    stride_QKVb = seqlen.to(tl.int64) * HD
    stride_QKVt = HD

    batch_start = pid_b * stride_QKVb
    hd_start = pid_hd * BLOCK_HD
    t_start = pid_t * BLOCK_T

    #make block pointers
    QKV_in_block_ptr = tl.make_block_ptr(qkv_in_ptr + batch_start,
                                         shape=(seqlen, HD),
                                         strides=(stride_QKVt, 1),
                                         offsets=(t_start - (W - 1) * stride_QKVt, hd_start),
                                         block_shape=(BLOCK_T, BLOCK_HD),
                                         order=(1, 0))

    QKV_out_block_ptr = tl.make_block_ptr(qkv_out_ptr,
                                          shape=(seqlen, HD),
                                          strides=(stride_QKVt, 1),
                                          offsets=(t_start, hd_start),
                                          block_shape=(BLOCK_T, BLOCK_HD),
                                          order=(1, 0))

    acc = tl.zeros((BLOCK_T, BLOCK_HD), dtype=tl.float32)
    weight_base_ptr = weight_ptr + W * (hd_start + tl.arange(0, BLOCK_HD))

    for j in tl.static_range(W):
        QKV_block = tl.load(QKV_in_block_ptr, boundary_check=(0,), padding_option="zero").to(tl.float32)
        weight = tl.load(weight_base_ptr + j).to(tl.float32)

        acc += QKV_block * weight[:, None]

        QKV_in_block_ptr = tl.advance(QKV_in_block_ptr, (1, 0))


    if USE_SILU:
        acc *= tl.sigmoid(acc)

    tl.store(QKV_out_block_ptr, acc.to(QKV_out_block_ptr.dtype.element_ty), 
             boundary_check=(0,))


@triton.jit
def _causal_conv_decode_kernel():
    raise NotImplementedError

def causal_conv_prefill(qkv_in: torch.Tensor, weight: torch.Tensor, qkv_out: torch.Tensor = None,
                        BLOCK_T: int = 64, BLOCK_HD: int = 64, USE_SILU: bool = True,
                        num_warps: int = 8):
    B, seqlen, HD = qkv_in.shape
    W = weight.shape[-1]
    assert HD % BLOCK_HD == 0, "HD must be divisble by BLOCK_HD"
    assert B * triton.cdiv(seqlen, BLOCK_T) * BLOCK_T * HD < 2**31, "numel must be less than int32 max val"

    if qkv_out is None:
        qkv_out = torch.empty_like(qkv_in)

    grid = lambda meta: ((HD // meta["BLOCK_HD"]),
                         triton.cdiv(seqlen, meta["BLOCK_T"], B))
    _causal_conv_prefill_kernel[grid](qkv_in, weight, qkv_out, 
                                      seqlen, HD, W, BLOCK_T,
                                      BLOCK_HD, USE_SILU)
    return qkv_out


def causal_conv_decode():
    raise NotImplementedError