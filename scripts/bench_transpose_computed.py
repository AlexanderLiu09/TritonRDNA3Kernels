"""Boundary case: does the transpose stay free when the operand is COMPUTED?

Everything measured so far transposes a value that came straight off a tl.load,
which the compiler can fold into the dot-operand layout. The DeltaNet WU step
does not have that shape: it needs (beta * K) @ K^T, so one operand is scaled
before the dot. Two ways to get the transposed operand then:

    A_trans  : k = load(...); kb = beta[:, None] * k; dot(kb, tl.trans(k))
    A_transb : transpose the SCALED tile,             dot(k, tl.trans(kb))
    B_ptrT   : k = load(...); kb = beta[:, None] * k; kT = load(transposed ptr);
               dot(kb, kT)

A_transb is the case where tl.trans has no load to fold into. If a register
transpose is ever going to cost something, it is here.
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict

import torch
import triton
import triton.language as tl

from trkernels.bench.harness import benchmark

DEVICE = "cuda"
DTYPE = torch.float16
INTERESTING = ("global_", "ds_", "scratch_", "v_wmma", "v_permlane", "s_barrier")


@triton.jit
def wu_trans_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """A_trans: scale one operand, tl.trans the UNSCALED (freshly loaded) tile."""
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)
    rows = pid_c * CHUNK + tl.arange(0, CHUNK)

    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))

    k = tl.load(k_bp)
    beta = tl.load(b_ptr + pid_bh * sb0 + rows)[:, None]
    kb = (k * beta).to(k.dtype)
    a = tl.dot(kb, tl.trans(k))
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


@triton.jit
def wu_transb_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                     N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """A_transb: tl.trans the SCALED tile, which has no load to fold into."""
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)
    rows = pid_c * CHUNK + tl.arange(0, CHUNK)

    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))

    k = tl.load(k_bp)
    beta = tl.load(b_ptr + pid_bh * sb0 + rows)[:, None]
    kb = (k * beta).to(k.dtype)
    a = tl.dot(k, tl.trans(kb))
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


@triton.jit
def wu_ptrT_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                   N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """B_ptrT: second, transposed block-pointer load for the untransposed operand."""
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)
    rows = pid_c * CHUNK + tl.arange(0, CHUNK)

    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    kT_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (d_k, N), (1, sk1),
                              (0, pid_c * CHUNK), (d_k, CHUNK), (0, 1))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))

    k = tl.load(k_bp)
    k_T = tl.load(kT_bp)
    beta = tl.load(b_ptr + pid_bh * sb0 + rows)[:, None]
    kb = (k * beta).to(k.dtype)
    a = tl.dot(kb, k_T)
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


def histogram(asm):
    c = Counter()
    for line in asm.splitlines():
        m = re.match(r"\s+([a-z][a-z0-9_]*)\b", line)
        if m and any(m.group(1).startswith(p) for p in INTERESTING):
            c[m.group(1)] += 1
    return c


def run(BH, N, d_k, CHUNK, show_asm=False):
    k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
    b = torch.rand((BH, N), device=DEVICE, dtype=DTYPE)
    a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
    grid = (N // CHUNK, BH)
    flops = 2.0 * BH * N * CHUNK * d_k

    def go(kern):
        return kern[grid](k, b, a, k.stride(0), k.stride(1), b.stride(0),
                          a.stride(0), a.stride(1), N, d_k, CHUNK)

    kerns = OrderedDict(A_trans=wu_trans_kernel, A_transb=wu_transb_kernel,
                        B_ptrT=wu_ptrT_kernel)
    compiled = {n: go(kern) for n, kern in kerns.items()}
    res = {n: benchmark(lambda kern=kern: go(kern), flops=flops) for n, kern in kerns.items()}

    if show_asm:
        hists = {n: histogram(c.asm["amdgcn"]) for n, c in compiled.items()}
        keys = sorted(set().union(*[set(h) for h in hists.values()]))
        names = list(hists)
        print()
        print(f"instruction mix  BH={BH} N={N} d_k={d_k} CHUNK={CHUNK}")
        print(f"{'mnemonic':<26}" + "".join(f"{n:>10}" for n in names))
        for kk in keys:
            row = [hists[n].get(kk, 0) for n in names]
            if any(row):
                print(f"{kk:<26}" + "".join(f"{v:>10}" for v in row))
        print(f"{'-- n_regs':<26}" + "".join(f"{compiled[n].n_regs:>10}" for n in names))
        print(f"{'-- n_spills':<26}" + "".join(f"{compiled[n].n_spills:>10}" for n in names))
    return res, compiled


def main():
    print("DeltaNet WU shape: A = (beta * K) @ K^T, one operand computed")
    print()
    hdr = (f"{'config':<28}{'A_trans ms':>12}{'A_transb ms':>13}{'B_ptrT ms':>11}"
           f"{'spills (tr/trb/ptr)':>22}")
    print(hdr)
    print("-" * len(hdr))
    for N in (2048, 4096):
        for d_k in (64, 128):
            for CHUNK in (16, 32, 64):
                res, comp = run(64, N, d_k, CHUNK)
                sp = "/".join(str(comp[n].n_spills) for n in ("A_trans", "A_transb", "B_ptrT"))
                print(f"{f'BH=64 N={N} d_k={d_k} C={CHUNK}':<28}"
                      f"{res['A_trans'].ms:>12.4f}{res['A_transb'].ms:>13.4f}"
                      f"{res['B_ptrT'].ms:>11.4f}{sp:>22}")
    run(64, 2048, 128, 64, show_asm=True)


if __name__ == "__main__":
    main()
