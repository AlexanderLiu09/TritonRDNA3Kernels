import os
import triton
import triton.language as tl
from IPython.core.debugger import set_trace
import torch

def check_tensors_gpu_ready(*tensors):
    for t in tensors:
        assert t.is_contiguous(), "A tensor is not contiguous"
        if not os.environ.get('TRITON_INTERPRET') == '1': assert t.is_cuda, "A tensor is not on cuda"

def test_pid_conds(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Test if condition on pids are fulfilled
    E.g.:
        '=0'  checks that pid_0 == 0
        ',>1' checks that pid_1 > 1
        '>1,=0' checks that pid_0 > 1 and pid_1 == 0
    '''
    pids = pid_0[0], pid_1[0], pid_2[0]
    conds = conds.replace(' ','').split(',')
    for i, (cond, pid) in enumerate(zip(conds, pids)):
        if cond=='': continue
        op, threshold = cond[0], int(cond[1:])
        if op not in ['<','>','>=','<=','=', '!=']: raise ValueError(f"Rules may only use these ops: '<','>','>=','<=','=', '!='. Invalid rule: '{condition}'.")
        op = '==' if op == '=' else op
        if not eval(f'{pid} {op} {threshold}'): return False
    return True

def breakpoint_if(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Stop kernel, if any condition of pids is fulfilled'''
    if test_pid_conds(conds, pid_0, pid_1, pid_2): set_trace()

def print_if(txt, conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Print txt, if any condition of pids is fulfilled'''
    if test_pid_conds(conds, pid_0, pid_1, pid_2): print(txt)

def cdiv(a,b): return (a + b - 1) // b

@triton.jit
def get_1d_offset(block_size, pid):
    """get 1d offset

    Args:
        block_size (tl.constexpr): block_size in current axis
        pid (tl.program_id): pid in current axis

    Returns:
        tl.tensor: pointer for current block
    """
    return pid * block_size + tl.arange(0, block_size)

@triton.jit
def get_2d_offset(idx_horiz, idx_vert, stride_horiz, stride_vert): 
    """get 2d offset

    Args:
        idx_horiz (tl.tensor): current pointer in horizontal dir
        idx_vert (tl.tensor): current pointer in vertical dir
        stride_horiz (int): horizontal stride
        stride_vert (int): vertical stride

    Returns:
        tl.tensor 2d pointer for current block
    """
    return stride_horiz * idx_horiz[None, :] + stride_vert * idx_vert[:, None]

@triton.jit
def get_1d_mask(idx, max):
    """get 1d mask for current block

    Args:
        idx (tl.tensor): pointer for current block
        max (int): max in current axis

    Returns:
        tl.tensor: boolean mask for current block
    """
    return idx < max

@triton.jit
def get_2d_mask_from_prev(mask_horiz, mask_vert):
    """get 2d mask for current block

    Args:
        mask_horiz (tl.tensor): boolean mask for horizontal dir
        mask_vert (tl.tensor): boolean mask for vertical dir

    Returns:
        tl.tensor: 2d boolean mask for current block
    """
    return mask_horiz[None, :] & mask_vert[:, None]

def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2   

def _frobenius_err(kernel_out: torch.Tensor, ref_out: torch.Tensor) -> torch.Tensor:
    """Relative Frobenius error ||kernel - ref|| / ||ref||, computed in fp32."""
    return torch.norm((kernel_out - ref_out).float()) / torch.norm(ref_out.float())

def shape_check(**kwargs):
    for name in kwargs.keys():
        print(f"{name} shape: {kwargs[name].shape}")