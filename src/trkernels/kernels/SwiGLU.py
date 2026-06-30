import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def SwiGLU_kernel(gate_ptr, up_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """SwiGLU activation kernel. Each program handles BLOCK_SIZE elements of the flattened N-element input.

    Computes out = SiLU(gate) * up, where SiLU(x) = x * sigmoid(x).

    Args:
        gate_ptr: Pointer to gate input tensor, flattened to length N.
        up_ptr: Pointer to up-projection input tensor, flattened to length N.
        out_ptr: Pointer to output tensor, flattened to length N.
        N: Total number of elements.
        BLOCK_SIZE: Number of elements each program instance processes (constexpr).
    """
    pid_0 = tl.program_id(0)

    idx = get_1d_offset(BLOCK_SIZE, pid_0)
    mask = get_1d_mask(idx, N)

    gate = tl.load(gate_ptr + idx, mask).to(tl.float32) #casting since tl.sigmoid needs fp32
    up = tl.load(up_ptr + idx, mask).to(tl.float32)

    SiLU = gate * tl.sigmoid(gate)
    tl.store(out_ptr + idx, SiLU * up, mask)

def SwiGLU(gate: torch.Tensor, up: torch.Tensor, BLOCK_SIZE: int = 1) -> torch.Tensor:
    """Launch SwiGLU_kernel to apply element-wise SwiGLU activation.

    Args:
        gate: Gate input tensor of any shape.
        up: Up-projection input tensor; must have the same shape as gate.
        BLOCK_SIZE: Kernel block size; default 1.

    Returns:
        Tensor of the same shape as gate with SwiGLU activation applied.
    """
    assert gate.shape == up.shape, "gate and up have incompatible shapes"
    out = torch.empty_like(gate) 
    N = gate.numel()

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    SwiGLU_kernel[grid](gate, up, out, N, BLOCK_SIZE)
    return out