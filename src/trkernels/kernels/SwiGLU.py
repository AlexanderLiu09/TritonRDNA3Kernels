import triton
import triton.language as tl
import torch
from trkernels.utils.utils import get_1d_offset, get_2d_offset, get_1d_mask, get_2d_mask_from_prev

@triton.jit
def SwiGLU_kernel(gate_ptr, up_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid_0 = tl.program_id(0)

    idx = get_1d_offset(BLOCK_SIZE, pid_0)
    mask = get_1d_mask(idx, N)

    gate = tl.load(gate_ptr + idx, mask).to(tl.float32) #casting since tl.sigmoid needs fp32
    up = tl.load(up_ptr + idx, mask).to(tl.float32)

    SiLU = gate * tl.sigmoid(gate)
    tl.store(out_ptr + idx, SiLU * up, mask)

def SwiGLU(gate: torch.Tensor, up: torch.Tensor, BLOCK_SIZE: int = 1):
    assert gate.shape == up.shape, "gate and up have incompatible shapes"
    out = torch.empty_like(gate) 
    N = gate.numel()

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    SwiGLU_kernel[grid](gate, up, out, N, BLOCK_SIZE)
    return out