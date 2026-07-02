import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

def quantize_int4_weights(w: torch.Tensor, group_size: int):
    """Asymmetric per-group affine int4 quantization of a weight along its first axis.

    Splits w (K, N) into K//group_size contiguous groups of group_size rows and, per
    (group, column), computes scale = (max - min)/15 and zero = round(-min/scale),
    then q = round(w/scale + zero) clamped to 0..15. Math is done in fp32 for stable
    rounding; the stored scale takes w's dtype (fp16 or bf16) so it matches the
    activation the kernel will multiply against. zeros and codes are uint8.

    Returns:
        q: int4 codes (K, N) as uint8, values 0..15.
        scales: per-group scales (K//group_size, N), w.dtype.
        zeros: per-group zero-points (K//group_size, N), uint8.
    """
    assert w.shape[0] % group_size == 0, "W first axis must be divisible by group size"
    K, N = w.shape
    w_reshape = w.float().reshape((K // group_size, group_size, N))

    maxes, mins = w_reshape.amax(dim=1, keepdim=True), w_reshape.amin(dim=1, keepdim=True)
    scales = (maxes - mins)/15
    # Cast the stored scale to w's dtype (fp16/bf16). Deriving zeros and q from this
    # rounded scale keeps quantize, dequantize, and the kernel perfectly consistent.
    scales = torch.where(scales == 0.0, 1.0, scales).to(w.dtype)

    zeros = torch.round(-mins / scales).clamp(0, 15).to(torch.uint8)
    q = torch.round(w_reshape / scales + zeros).clamp(0, 15).to(torch.uint8)
    return q.reshape(K, N), scales.reshape(K // group_size, N), zeros.reshape(K // group_size, N)

def dequantize_int4_weights(q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                            group_size: int):
    """Inverse of quantize_int4_weights: reconstruct the 16-bit weight from codes.

    Broadcasts the per-group (scale, zero) back over the group_size rows and returns
    (q - zero) * scale in scales.dtype. q is cast to scales.dtype before the
    subtraction so (q - zero) is a signed float subtract; leaving both uint8 would
    underflow and wrap whenever code < zero. Used as the kernel's oracle.
    """
    assert q.shape[0] % group_size == 0, "q first axis must be divisible by group size"
    assert scales.shape == zeros.shape, "scales and zeros shape must match"
    assert scales.shape[0] * group_size == q.shape[0], "scales and zeros shape[0] must equal q.shape[0] * group size"
    K, N = q.shape
    q_reshape = q.reshape((K // group_size, group_size, N))
    scales_reshape, zeros_reshape = scales.unsqueeze(1), zeros.unsqueeze(1)
    # Drive the output dtype off scales (fp16 or bf16); cast q up first to avoid the
    # uint8 - uint8 underflow.
    w_dq = ((q_reshape.float() - zeros_reshape) * scales_reshape)
    return w_dq.reshape(K, N).to(scales.dtype)

def pack_int4_into_int32(q: torch.Tensor):
    """Pack 8 consecutive-K int4 codes into one int32.

    q is (K, N) uint8 in 0..15. The code at K-index k = 8i+j is written to nibble j
    (bits [4j, 4j+4)) of packed row i via bitwise-OR. OR, not add: nibble 7 sets bit
    31 (the sign bit), and a signed sum could mishandle that; OR just deposits bits.
    Returns (packed (K//8, N) int32, K, N) so the shape survives to the unpacker.
    """
    K, N = q.shape
    q_packed = torch.zeros((K // 8, N), device=q.device, dtype=torch.int32)
    for i in range(K):
        pack_idx = i // 8
        bit_shift = 4 * (i % 8)
        q_packed[pack_idx] = q_packed[pack_idx] | (q[i].to(torch.int32) << bit_shift)
    return q_packed, K, N

def unpack_int32_into_int4(q_packed: torch.Tensor, K: int, N: int):
    """Inverse of pack_int4_into_int32 (host reference for the kernel's unpack).

    Recovers code k = 8i+j as (packed[i] >> 4j) & 0xF; the & 0xF discards any
    sign-extension bits from the arithmetic right shift. Returns uint8 codes (K, N).
    """
    q_unpacked = torch.zeros((K, N), device=q_packed.device, dtype=torch.uint8)
    for i in range(K):
        pack_idx = i // 8
        bit_shift = 4 * (i % 8)
        q_unpacked[i] = ((q_packed[pack_idx] >> bit_shift) & 0xF).to(torch.uint8)
    return q_unpacked


@triton.jit
def matmul_w4a16_kernel(a_ptr, b_ptr, out_ptr, scales_ptr, zeros_ptr,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on, 
                  stride_sm, stride_sn, stride_zm, stride_zn,
                  M, N, K, G: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """w4a16 GEMM with UNPACKED int4 weights. Each program computes one
    (BLOCK_M, BLOCK_N) tile of out = a @ dequant(b).

    a is a 16-bit activation (M, K). b holds int4 weight codes (K, N) stored one per
    byte (uint8, values 0..15). The weight is dequantized inside the K-loop: BLOCK_K
    is pinned to G, so each iteration is exactly one quantization group, and the
    per-group (scale, zero) load is a single (BLOCK_N,) row. Codes are affine
    dequantized as (code - zero) * scale, cast to a's dtype, and fed to tl.dot, which
    lowers to WMMA on RDNA3 (16-bit inputs, fp32 accumulator). Only the store narrows
    the fp32 accumulator back to the output dtype.

    The compute/output dtype follows a (fp16 or bf16); the accumulator is always fp32.

    Args:
        a_ptr: 16-bit activation (M, K).
        b_ptr: int4 codes (K, N) as uint8 in 0..15.
        out_ptr: output (M, N), same dtype as a.
        scales_ptr: per-group scales (K//G, N), 16-bit.
        zeros_ptr: per-group zero-points (K//G, N), uint8 in 0..15.
        stride_*: row/col strides of a, b, out, scales, zeros.
        M, N, K: GEMM dimensions.
        G: quantization group size; BLOCK_K = G (one group per K-block).
        BLOCK_M, BLOCK_N: output tile sizes (constexpr).
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # Block pointers carry the (M, N, K) extents, so out-of-range rows/cols and
    # the K tail are handled by boundary_check / padding rather than by hand.
    a_block_ptr = tl.make_block_ptr(a_ptr, (M, K), (stride_am, stride_ak),
                                    (pid_0 * BLOCK_M, 0), (BLOCK_M, G), (1, 0))
    b_block_ptr = tl.make_block_ptr(b_ptr, (K, N), (stride_bk, stride_bn),
                                    (0, pid_1 * BLOCK_N), (G, BLOCK_N), (1, 0))
    out_block_ptr = tl.make_block_ptr(out_ptr, (M, N), (stride_om, stride_on),
                                      (pid_0 * BLOCK_M, pid_1 * BLOCK_N), (BLOCK_M, BLOCK_N), (1, 0))
    scales_block_ptr = tl.make_block_ptr(scales_ptr, (K // G, N),
                                         (stride_sm, stride_sn),
                                         (0, pid_1 * BLOCK_N), (1, BLOCK_N), (1, 0))
    zeros_block_ptr = tl.make_block_ptr(zeros_ptr, (K // G, N),
                                         (stride_zm, stride_zn),
                                         (0, pid_1 * BLOCK_N), (1, BLOCK_N), (1, 0))


    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, G):
        a = tl.load(a_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (BLOCK_M, G)
        b = tl.load(b_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (G, BLOCK_N)
        scales = tl.load(scales_block_ptr, boundary_check=(0, 1), padding_option="zero")
        zeros = tl.load(zeros_block_ptr, boundary_check=(0, 1), padding_option="zero")

        # Dequant in fp32 (safe signed subtract of the uint8 zero), then narrow to a's
        # dtype so both tl.dot operands match. The explicit final cast is required:
        # bf16 mixed with int promotes to fp32 in Triton, unlike fp16.
        b_dq = ((b.to(tl.float32) - zeros) * scales).to(a.dtype)
        acc = tl.dot(a, b_dq, acc)  # (BLOCK_M, BLOCK_N), fp32 WMMA accumulate

        a_block_ptr = tl.advance(a_block_ptr, (0, G))
        b_block_ptr = tl.advance(b_block_ptr, (G, 0))
        scales_block_ptr = tl.advance(scales_block_ptr, (1, 0))
        zeros_block_ptr = tl.advance(zeros_block_ptr, (1, 0))

    tl.store(out_block_ptr, acc.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))

@triton.jit
def matmul_w4a16_packed_kernel(a_ptr, b_ptr, out_ptr, scales_ptr, zeros_ptr,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on, 
                  stride_sm, stride_sn, stride_zm, stride_zn,
                  M, N, K, G: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """w4a16 GEMM with PACKED int4 weights. Same math as matmul_w4a16_kernel, but b
    stores 8 int4 codes per int32 along K: b is (K//8, N) int32, with nibble j of row
    i holding the code for K-index 8i+j.

    Per K-block the packed tile (G//8, BLOCK_N) is unpacked by broadcasting against
    shifts = 4*arange(8) and masking (>> shift) & 0xF to (G//8, 8, BLOCK_N), then
    reshaped row-major to (G, BLOCK_N) so logical (i, j) lands at K-index 8i+j
    (matching the pack order). Dequant and dot are identical to the unpacked kernel.
    Packing is the point of w4a16: the weight read is 4-bit instead of 16-bit, ~8x
    less weight traffic than a 16-bit matmul.

    The compute/output dtype follows a (fp16 or bf16); the accumulator is always fp32.

    Args: as matmul_w4a16_kernel, except b_ptr is packed int32 (K//8, N) and the
        launch requires G % 8 == 0 (so G//8 nibble-rows tile the group exactly).
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # Block pointers carry the (M, N, K) extents, so out-of-range rows/cols and
    # the K tail are handled by boundary_check / padding rather than by hand.
    a_block_ptr = tl.make_block_ptr(a_ptr, (M, K), (stride_am, stride_ak),
                                    (pid_0 * BLOCK_M, 0), (BLOCK_M, G), (1, 0))
    
    b_block_ptr = tl.make_block_ptr(b_ptr, (K // 8, N), (stride_bk, stride_bn),            
                                    (0, pid_1 * BLOCK_N), (G // 8, BLOCK_N), (1, 0))
    
    out_block_ptr = tl.make_block_ptr(out_ptr, (M, N), (stride_om, stride_on),
                                      (pid_0 * BLOCK_M, pid_1 * BLOCK_N), (BLOCK_M, BLOCK_N), (1, 0))
    scales_block_ptr = tl.make_block_ptr(scales_ptr, (K // G, N),
                                         (stride_sm, stride_sn),
                                         (0, pid_1 * BLOCK_N), (1, BLOCK_N), (1, 0))
    zeros_block_ptr = tl.make_block_ptr(zeros_ptr, (K // G, N),
                                         (stride_zm, stride_zn),
                                         (0, pid_1 * BLOCK_N), (1, BLOCK_N), (1, 0))


    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    shifts = 4 * tl.arange(0, 8)[None, :, None] # (1 x 8 x 1)
    for _ in range(0, K, G):
        a = tl.load(a_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (BLOCK_M, G)
        b = tl.load(b_block_ptr, boundary_check=(0, 1), padding_option="zero")[:, None, :]  # (G // 8, 1, BLOCK_N)
        b_unpacked = ((b >> shifts) & 0xF).reshape(G, BLOCK_N)

        scales = tl.load(scales_block_ptr, boundary_check=(0, 1), padding_option="zero")
        zeros = tl.load(zeros_block_ptr, boundary_check=(0, 1), padding_option="zero")

        # Dequant in fp32 (safe signed subtract of the uint8 zero), then narrow to a's
        # dtype so both tl.dot operands match. The explicit final cast is required:
        # bf16 mixed with int promotes to fp32 in Triton, unlike fp16.
        b_dq = ((b_unpacked.to(tl.float32) - zeros) * scales).to(a.dtype)
        acc = tl.dot(a, b_dq, acc)  # (BLOCK_M, BLOCK_N), fp32 WMMA accumulate

        a_block_ptr = tl.advance(a_block_ptr, (0, G))
        b_block_ptr = tl.advance(b_block_ptr, (G // 8, 0))
        scales_block_ptr = tl.advance(scales_block_ptr, (1, 0))
        zeros_block_ptr = tl.advance(zeros_block_ptr, (1, 0))

    tl.store(out_block_ptr, acc.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))

def matmul_w4a16(a: torch.Tensor, b: torch.Tensor, scales: torch.Tensor,
                zeros: torch.Tensor, group_size: int = 128, BLOCK_M: int = 32, BLOCK_N: int = 32):
    """Launch matmul_w4a16_kernel: out = a @ dequant(b) with UNPACKED int4 weights.

    a is a 16-bit activation (M, K); b is int4 codes (K, N) as uint8; scales/zeros are
    (K//G, N) from quantize_int4_weights. Output matches a's dtype (fp16 or bf16).
    Requires K % group_size == 0 (the kernel pins BLOCK_K = group_size).
    """
    assert a.ndim == 2 and b.ndim == 2, "matmul expects 2D tensors"
    assert a.shape[-1] == b.shape[0], "inner dimensions do not match"
    assert scales.shape == zeros.shape, "scales and zeros shape must match"
    
    M, K, N = a.shape[0], a.shape[-1], b.shape[-1]
    assert K % group_size == 0, "K needs to be integer multiple of group_size"

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    matmul_w4a16_kernel[grid](a, b, out, scales, zeros, 
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              out.stride(0), out.stride(1), scales.stride(0),
                              scales.stride(1), zeros.stride(0), zeros.stride(1),
                              M, N, K, group_size, BLOCK_M, BLOCK_N)
    return out

def matmul_w4a16_packed(a: torch.Tensor, b: torch.Tensor, scales: torch.Tensor,
                zeros: torch.Tensor, group_size: int = 128, BLOCK_M: int = 32, BLOCK_N: int = 32):
    """Launch matmul_w4a16_packed_kernel: out = a @ dequant(b) with PACKED int4 weights.

    Same as matmul_w4a16 but b is packed int32 (K//8, N) from pack_int4_into_int32.
    Output matches a's dtype (fp16 or bf16). Requires K % group_size == 0 and
    group_size % 8 == 0.
    """
    assert a.ndim == 2 and b.ndim == 2, "matmul expects 2D tensors"
    M, K, N = a.shape[0], a.shape[-1], b.shape[-1]

    assert K % group_size == 0, "K needs to be integer multiple of group_size"
    assert group_size % 8 == 0, "group size must be divisible by 8"
    assert a.shape[-1] == b.shape[0] * 8, "inner dimensions do not match" 
    assert scales.shape == zeros.shape, "scales and zeros shape must match"
    

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    matmul_w4a16_packed_kernel[grid](a, b, out, scales, zeros, 
                              a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                              out.stride(0), out.stride(1), scales.stride(0),
                              scales.stride(1), zeros.stride(0), zeros.stride(1),
                              M, N, K, group_size, BLOCK_M, BLOCK_N)
    return out