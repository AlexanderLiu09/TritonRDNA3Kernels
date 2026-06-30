import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

# ---------------------------------------------------------------------------- #
# Host-side quantization, packing, and a dequant reference.
#
# Convention (AWQ-style group quantization along the reduction dim K):
#   - q[k, n] is a 4-bit code in [0, 15].
#   - K is split into groups of `group_size` consecutive rows; every group has
#     its own affine (scale, zero) per output column n. So scales / zeros are
#     (K // group_size, N).
#   - dequant:  w_hat[k, n] = (q[k, n] - zeros[k // G, n]) * scales[k // G, n].
#   - packing puts 8 consecutive-K codes into one int32, nibble j (bits
#     [4j, 4j+4)) holding code k = 8*i + j. So packed is (K // 8, N) int32.
# The same arithmetic runs in the kernel, so kernel and reference agree to fp16.
# ---------------------------------------------------------------------------- #

def quantize_int4_weight(w: torch.Tensor, group_size: int = 128):
    """Asymmetric per-group 4-bit quantization of a weight matrix along K.

    Args:
        w: weight matrix, shape (K, N), any float dtype.
        group_size: number of consecutive K rows sharing one (scale, zero).

    Returns:
        q: uint8 codes in [0, 15], shape (K, N).
        scales: fp32, shape (K // group_size, N).
        zeros: int32 quantized zero points in [0, 15], shape (K // group_size, N).
    """
    K, N = w.shape
    assert K % group_size == 0, "K must be divisible by group_size"
    wf = w.float().reshape(K // group_size, group_size, N)
    wmin = wf.amin(dim=1)  # (n_groups, N)
    wmax = wf.amax(dim=1)
    scales = (wmax - wmin) / 15.0
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)  # flat group
    zeros = torch.round(-wmin / scales).clamp(0, 15)
    q = torch.round(wf / scales.unsqueeze(1) + zeros.unsqueeze(1)).clamp(0, 15)
    q = q.reshape(K, N).to(torch.uint8)
    return q, scales.contiguous(), zeros.to(torch.int32).contiguous()


def pack_int4_into_int32(q: torch.Tensor) -> torch.Tensor:
    """Pack 8 consecutive-K 4-bit codes into one int32 (nibble j -> code 8i+j).

    Args:
        q: uint8 codes in [0, 15], shape (K, N) with K % 8 == 0.

    Returns:
        packed int32 tensor, shape (K // 8, N).
    """
    K, N = q.shape
    assert K % 8 == 0, "K must be divisible by 8 to pack int4 into int32"
    qi = q.to(torch.int32).reshape(K // 8, 8, N)
    packed = torch.zeros(K // 8, N, dtype=torch.int32, device=q.device)
    for j in range(8):  # bitwise-or each nibble; avoids signed-sum overflow
        packed |= qi[:, j, :] << (4 * j)
    return packed.contiguous()


def dequantize_int4_weight(q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                           group_size: int = 128) -> torch.Tensor:
    """Reconstruct the fp16 weight from codes + per-group affine params.

    This is the oracle's weight: dequant here then matmul in torch reproduces
    exactly what matmul_w4a16 does in-kernel.
    """
    K, N = q.shape
    qf = q.to(torch.float32).reshape(K // group_size, group_size, N)
    w = (qf - zeros.unsqueeze(1).float()) * scales.unsqueeze(1)
    return w.reshape(K, N).to(torch.float16)


@triton.jit
def matmul_w4a16_kernel(a_ptr, packed_ptr, scales_ptr, zeros_ptr, out_ptr,
                        stride_am, stride_ak,
                        stride_pk, stride_pn,
                        stride_sg, stride_sn,
                        stride_om, stride_on,
                        M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """w4a16 GEMM: fp16 activations a (M, K) times 4-bit packed weights -> out (M, N).

    The weight is stored packed (K // 8, N) int32 with per-group affine params.
    BLOCK_K equals the quantization group_size, so each K-block maps to exactly
    one group and its (scale, zero) are a single (BLOCK_N,) vector. Per K-block:
      1. load the packed (BLOCK_K // 8, BLOCK_N) int32 tile,
      2. unpack the 8 nibbles back to a (BLOCK_K, BLOCK_N) code tile,
      3. dequant in fp32, cast to fp16, and accumulate via tl.dot (WMMA).

    Args:
        a_ptr: fp16 activations, (M, K).
        packed_ptr: int32 packed weights, (K // 8, N).
        scales_ptr: fp32 per-group scales, (K // BLOCK_K, N).
        zeros_ptr: int32 per-group zero points, (K // BLOCK_K, N).
        out_ptr: fp16 output, (M, N).
        stride_*: row/col strides of a, packed, scales/zeros, out.
        M, N, K: GEMM dims (K is the unpacked reduction length).
        BLOCK_M, BLOCK_N, BLOCK_K: tile sizes; BLOCK_K must equal group_size.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = get_1d_offset(BLOCK_M, pid_m)   # (BLOCK_M,) rows of out
    offs_n = get_1d_offset(BLOCK_N, pid_n)   # (BLOCK_N,) cols of out
    offs_k = tl.arange(0, BLOCK_K)           # (BLOCK_K,) K within a group
    offs_k8 = tl.arange(0, BLOCK_K // 8)     # (BLOCK_K//8,) packed-row within a group
    shifts = tl.arange(0, 8) * 4             # (8,) nibble bit offsets

    mask_m = get_1d_mask(offs_m, M)
    mask_n = get_1d_mask(offs_n, N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    num_k_blocks = K // BLOCK_K  # one group per block; K % BLOCK_K == 0 by construction
    for kb in range(0, num_k_blocks):
        k0 = kb * BLOCK_K

        # Activation tile (BLOCK_M, BLOCK_K).
        a_ptrs = a_ptr + get_2d_offset(k0 + offs_k, offs_m, stride_ak, stride_am)
        a = tl.load(a_ptrs, mask=get_2d_mask_from_prev(get_1d_mask(k0 + offs_k, K), mask_m), other=0.0)

        # Packed weight tile (BLOCK_K // 8, BLOCK_N), then unpack the 8 nibbles.
        p_ptrs = packed_ptr + get_2d_offset(offs_n, (k0 // 8) + offs_k8, stride_pn, stride_pk)
        packed = tl.load(p_ptrs, mask=get_2d_mask_from_prev(mask_n, get_1d_mask((k0 // 8) + offs_k8, K // 8)), other=0)
        nibbles = (packed[:, None, :] >> shifts[None, :, None]) & 0xF  # (BLOCK_K//8, 8, BLOCK_N)
        w_q = tl.reshape(nibbles, (BLOCK_K, BLOCK_N)).to(tl.float32)   # code k = 8i + j

        # Per-group (scale, zero), one row of the group table per K-block.
        scale = tl.load(scales_ptr + kb * stride_sg + offs_n * stride_sn, mask=mask_n, other=0.0)
        zero = tl.load(zeros_ptr + kb * stride_sg + offs_n * stride_sn, mask=mask_n, other=0).to(tl.float32)
        w = ((w_q - zero[None, :]) * scale[None, :]).to(tl.float16)    # (BLOCK_K, BLOCK_N)

        acc = tl.dot(a, w, acc)

    out_ptrs = out_ptr + get_2d_offset(offs_n, offs_m, stride_on, stride_om)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=get_2d_mask_from_prev(mask_n, mask_m))


def matmul_w4a16(a: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                 zeros: torch.Tensor, group_size: int = 128,
                 BLOCK_M: int = 64, BLOCK_N: int = 64) -> torch.Tensor:
    """Launch matmul_w4a16_kernel: fp16 a (M, K) @ 4-bit weight (K, N) -> fp16 (M, N).

    Args:
        a: fp16 activations, (M, K).
        packed: int32 packed weights from pack_int4_into_int32, (K // 8, N).
        scales: fp32 per-group scales, (K // group_size, N).
        zeros: int32 per-group zero points, (K // group_size, N).
        group_size: quantization group along K; used as the kernel's BLOCK_K.
        BLOCK_M, BLOCK_N: output tile sizes.

    Returns:
        out: a @ dequant(packed), shape (M, N), fp16.
    """
    assert a.ndim == 2, "matmul_w4a16 expects 2D activations"
    M, K = a.shape
    N = packed.shape[-1]
    assert packed.shape[0] == K // 8, "packed weight K dim mismatch"
    assert K % group_size == 0, "K must be divisible by group_size"
    assert group_size % 8 == 0, "group_size must be divisible by 8"
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    matmul_w4a16_kernel[grid](a, packed, scales, zeros, out,
                              a.stride(0), a.stride(1),
                              packed.stride(0), packed.stride(1),
                              scales.stride(0), scales.stride(1),
                              out.stride(0), out.stride(1),
                              M, N, K,
                              BLOCK_M, BLOCK_N, group_size)
    return out
