"""How fragile is the register-pressure result? Two probes.

Probe A (ordering): bench_transpose_computed.py reported (beta*K) @ trans(K) at
256 VGPR / 33 spills; bench_transpose_hoist.py reported the same expression at
175 VGPR / 0 spills. The only textual difference is whether `beta` is loaded
before or after `k`. If that is really the cause, the earlier "tl.trans forces a
spill" claim is an artifact of statement order, not a property of tl.trans.

Probe B (Q2): make_block_ptr vs. manual pointer arithmetic, for both the normal
and the transposed load, holding everything else fixed. Counts the address-math
instructions and the VGPRs spent holding the pointer tensor.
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
MEM = ("global_", "ds_", "scratch_", "v_wmma", "s_barrier")
# Address arithmetic: 64-bit pointer math is the cost manual indexing can incur.
ADDR = ("v_add_co_u32", "v_add_co_ci_u32", "v_addc_co_u32", "v_lshlrev_b64",
        "v_lshl_add_u32", "v_mad_u64_u32", "v_mul_lo_u32", "v_ashrrev_i32")


# --------------------------------------------------------------------------- #
# Probe A: beta loaded after k vs. before k. Identical math.
# --------------------------------------------------------------------------- #
@triton.jit
def beta_after_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                      N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))
    k = tl.load(k_bp)
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    kb = (k * beta).to(k.dtype)
    tl.store(a_bp, tl.dot(kb, tl.trans(k)).to(a_ptr.dtype.element_ty))


@triton.jit
def beta_before_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                       N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    k = tl.load(k_bp)
    kb = (k * beta).to(k.dtype)
    tl.store(a_bp, tl.dot(kb, tl.trans(k)).to(a_ptr.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Probe B: block pointer vs. raw index arithmetic, normal and transposed load.
# All four compute A = K @ K^T over one chunk.
# --------------------------------------------------------------------------- #
@triton.jit
def bp_trans_kernel(k_ptr, a_ptr, sk0, sk1, sa0, sa1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))
    k = tl.load(k_bp)
    tl.store(a_bp, tl.dot(k, tl.trans(k)).to(a_ptr.dtype.element_ty))


@triton.jit
def raw_trans_kernel(k_ptr, a_ptr, sk0, sk1, sa0, sa1,
                     N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    rows = pid_c * CHUNK + tl.arange(0, CHUNK)
    k_off = pid_bh * sk0 + rows[:, None] * sk1 + tl.arange(0, d_k)[None, :]
    a_off = pid_bh * sa0 + rows[:, None] * sa1 + tl.arange(0, CHUNK)[None, :]
    k = tl.load(k_ptr + k_off)
    tl.store(a_ptr + a_off, tl.dot(k, tl.trans(k)).to(a_ptr.dtype.element_ty))


@triton.jit
def bp_ptrT_kernel(k_ptr, a_ptr, sk0, sk1, sa0, sa1,
                   N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    kT_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (d_k, N), (1, sk1),
                              (0, pid_c * CHUNK), (d_k, CHUNK), (0, 1))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))
    k = tl.load(k_bp)
    k_T = tl.load(kT_bp)
    tl.store(a_bp, tl.dot(k, k_T).to(a_ptr.dtype.element_ty))


@triton.jit
def raw_ptrT_kernel(k_ptr, a_ptr, sk0, sk1, sa0, sa1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    rows = pid_c * CHUNK + tl.arange(0, CHUNK)
    cols = tl.arange(0, d_k)
    k_off = pid_bh * sk0 + rows[:, None] * sk1 + cols[None, :]
    kT_off = pid_bh * sk0 + cols[:, None] + rows[None, :] * sk1
    a_off = pid_bh * sa0 + rows[:, None] * sa1 + tl.arange(0, CHUNK)[None, :]
    k = tl.load(k_ptr + k_off)
    k_T = tl.load(k_ptr + kT_off)
    tl.store(a_ptr + a_off, tl.dot(k, k_T).to(a_ptr.dtype.element_ty))


def counts(asm, prefixes):
    c = Counter()
    for line in asm.splitlines():
        m = re.match(r"\s+([a-z][a-z0-9_]*)\b", line)
        if m and any(m.group(1).startswith(p) for p in prefixes):
            c[m.group(1)] += 1
    return c


def probe_a():
    print("PROBE A: statement order only. Both compute (beta*K) @ trans(K).")
    print("-" * 78)
    hdr = (f"{'config':<26}{'after regs':>12}{'after spill':>13}"
           f"{'before regs':>13}{'before spill':>14}{'after ms':>10}{'before ms':>11}")
    print(hdr)
    for N, d_k, CHUNK in ((2048, 128, 64), (4096, 128, 64), (2048, 128, 32),
                          (2048, 64, 64), (4096, 64, 128)):
        BH = 64
        k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
        b = torch.rand((BH, N), device=DEVICE, dtype=DTYPE)
        a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
        grid = (N // CHUNK, BH)

        def go(kern):
            return kern[grid](k, b, a, k.stride(0), k.stride(1), b.stride(0),
                              a.stride(0), a.stride(1), N, d_k, CHUNK)

        ca, cb = go(beta_after_kernel), go(beta_before_kernel)
        ra = benchmark(lambda: go(beta_after_kernel))
        rb = benchmark(lambda: go(beta_before_kernel))
        print(f"{f'N={N} d_k={d_k} C={CHUNK}':<26}{ca.n_regs:>12}{ca.n_spills:>13}"
              f"{cb.n_regs:>13}{cb.n_spills:>14}{ra.ms:>10.4f}{rb.ms:>11.4f}")


def probe_b():
    print()
    print("PROBE B: make_block_ptr vs. raw index arithmetic (A = K @ K^T)")
    print("-" * 78)
    kerns = OrderedDict(bp_trans=bp_trans_kernel, raw_trans=raw_trans_kernel,
                        bp_ptrT=bp_ptrT_kernel, raw_ptrT=raw_ptrT_kernel)
    names = list(kerns)
    for N, d_k, CHUNK in ((2048, 128, 32), (2048, 128, 64), (2048, 128, 128),
                          (2048, 64, 64)):
        BH = 64
        k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
        a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
        grid = (N // CHUNK, BH)

        def go(kern):
            return kern[grid](k, a, k.stride(0), k.stride(1), a.stride(0), a.stride(1),
                              N, d_k, CHUNK)

        comp = {n: go(kern) for n, kern in kerns.items()}
        res = {n: benchmark(lambda kern=kern: go(kern)) for n, kern in kerns.items()}
        print()
        print(f"  N={N} d_k={d_k} CHUNK={CHUNK}")
        print(f"    {'variant':<12}{'ms':>9}{'regs':>7}{'spill':>7}"
              f"{'addr-math':>11}{'global_ld':>11}{'ds_ld':>7}{'wmma':>6}")
        for n in names:
            asm = comp[n].asm["amdgcn"]
            mem = counts(asm, MEM)
            addr = sum(counts(asm, ADDR).values())
            gl = sum(v for kk, v in mem.items() if kk.startswith("global_load"))
            dl = sum(v for kk, v in mem.items() if kk.startswith("ds_load"))
            wm = sum(v for kk, v in mem.items() if kk.startswith("v_wmma"))
            print(f"    {n:<12}{res[n].ms:>9.4f}{comp[n].n_regs:>7}{comp[n].n_spills:>7}"
                  f"{addr:>11}{gl:>11}{dl:>7}{wm:>6}")


if __name__ == "__main__":
    probe_a()
    probe_b()
