import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def matmul_kernel(a_ptr, b_ptr, out_ptr,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Tiled 16-bit GEMM (fp16 or bf16). Each program computes one (BLOCK_M, BLOCK_N)
    tile of out = a @ b.

    a is (M, K), b is (K, N), out is (M, N). The K dimension is streamed in
    BLOCK_K-wide chunks via block pointers; partial products are summed by
    tl.dot, which lowers to WMMA on RDNA3 (16-bit inputs, fp32 accumulator). The
    accumulator is cast back to the output dtype only at the final store, so the
    compute/output dtype follows the input tensors.

    Args:
        a_ptr, b_ptr, out_ptr: pointers to a (M, K), b (K, N), out (M, N).
        stride_am, stride_ak: row/col strides of a.
        stride_bk, stride_bn: row/col strides of b.
        stride_om, stride_on: row/col strides of out.
        M, N, K: GEMM dimensions.
        BLOCK_M, BLOCK_N, BLOCK_K: tile sizes (constexpr). Multiples of 16 keep
            tl.dot on the 16x16x16 WMMA path.
    """
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # Block pointers carry the (M, N, K) extents, so out-of-range rows/cols and
    # the K tail are handled by boundary_check / padding rather than by hand.
    a_block_ptr = tl.make_block_ptr(a_ptr, (M, K), (stride_am, stride_ak),
                                    (pid_0 * BLOCK_M, 0), (BLOCK_M, BLOCK_K), (1, 0))
    b_block_ptr = tl.make_block_ptr(b_ptr, (K, N), (stride_bk, stride_bn),
                                    (0, pid_1 * BLOCK_N), (BLOCK_K, BLOCK_N), (1, 0))
    out_block_ptr = tl.make_block_ptr(out_ptr, (M, N), (stride_om, stride_on),
                                      (pid_0 * BLOCK_M, pid_1 * BLOCK_N), (BLOCK_M, BLOCK_N), (1, 0))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (BLOCK_M, BLOCK_K)
        b = tl.load(b_block_ptr, boundary_check=(0, 1), padding_option="zero")  # (BLOCK_K, BLOCK_N)
        acc = tl.dot(a, b, acc)  # (BLOCK_M, BLOCK_N), fp32 WMMA accumulate
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    tl.store(out_block_ptr, acc.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))

def matmul(a: torch.Tensor, b: torch.Tensor,
           BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32) -> torch.Tensor:
    """Launch matmul_kernel to compute a @ b for 2D 16-bit tensors (fp16 or bf16).

    Args:
        a: left operand, shape (M, K).
        b: right operand, shape (K, N).
        BLOCK_M, BLOCK_N, BLOCK_K: tile sizes. Defaults are conservative for the
            tighter RDNA3 LDS budget (plan.md section 1.5); re-tune in Phase 6.

    Returns:
        out: a @ b, shape (M, N), same dtype as a.
    """
    assert a.ndim == 2 and b.ndim == 2, "matmul expects 2D tensors"  # NOTE: 3D batched comes later
    assert a.shape[-1] == b.shape[0], "inner dimensions do not match"  #NOTE 2d shape check, update later for 3d
    M = a.shape[0]
    N = b.shape[-1]
    K = a.shape[-1]
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    matmul_kernel[grid](a, b, out, a.stride(0), a.stride(1),
                                    b.stride(0), b.stride(1),
                                    out.stride(0), out.stride(1), M, N, K,
                                    BLOCK_M, BLOCK_N, BLOCK_K)
    return out
