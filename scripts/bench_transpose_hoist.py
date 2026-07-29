"""Q1: does hoisting the beta scale out of the dot restore tl.trans to free?

bench_transpose_computed.py measured A = (beta * K) @ K^T, where tl.trans forces
both `k` and `beta*k` live across the dot and spills 33 slots. But matmul is
associative, so the same value can be computed as

    diag(beta) @ (K @ K^T)   ==   beta[:, None] * tl.dot(K, K^T)

which scales the fp32 ACCUMULATOR instead of an operand. Then both dot operands
are the same freshly-loaded tile again, so the CSE/fold that made tl.trans free
in the unscaled case should apply once more.

Variants (all compute the identical mathematical value):
    pre_trans   (beta * k) @ trans(k)          scale an operand, tl.trans
    pre_ptrT    (beta * k) @ kT_load           scale an operand, transposed ptr
    post_trans  beta * dot(k, trans(k))        scale the result, tl.trans
    post_ptrT   beta * dot(k, kT_load)         scale the result, transposed ptr

Accuracy is also reported: `pre_*` rounds beta*K to fp16 before the WMMA, while
`post_*` applies beta to the fp32 accumulator, so the hoisted form should be
strictly more accurate as well as cheaper.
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
INTERESTING = ("global_", "ds_", "scratch_", "v_wmma", "s_barrier")


@triton.jit
def _blocks(k_ptr, a_ptr, sk0, sk1, sa0, sa1, pid_c, pid_bh,
            N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (N, d_k), (sk1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * sa0, (N, CHUNK), (sa1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))
    return k_bp, a_bp


@triton.jit
def pre_trans_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                     N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp, a_bp = _blocks(k_ptr, a_ptr, sk0, sk1, sa0, sa1, pid_c, pid_bh, N, d_k, CHUNK)
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    k = tl.load(k_bp)
    kb = (k * beta).to(k.dtype)
    tl.store(a_bp, tl.dot(kb, tl.trans(k)).to(a_ptr.dtype.element_ty))


@triton.jit
def pre_ptrT_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp, a_bp = _blocks(k_ptr, a_ptr, sk0, sk1, sa0, sa1, pid_c, pid_bh, N, d_k, CHUNK)
    kT_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (d_k, N), (1, sk1),
                              (0, pid_c * CHUNK), (d_k, CHUNK), (0, 1))
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    k = tl.load(k_bp)
    k_T = tl.load(kT_bp)
    kb = (k * beta).to(k.dtype)
    tl.store(a_bp, tl.dot(kb, k_T).to(a_ptr.dtype.element_ty))


@triton.jit
def post_trans_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                      N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp, a_bp = _blocks(k_ptr, a_ptr, sk0, sk1, sa0, sa1, pid_c, pid_bh, N, d_k, CHUNK)
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    k = tl.load(k_bp)
    a = tl.dot(k, tl.trans(k)) * beta.to(tl.float32)
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


@triton.jit
def post_ptrT_kernel(k_ptr, b_ptr, a_ptr, sk0, sk1, sb0, sa0, sa1,
                     N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    pid_c, pid_bh = tl.program_id(0), tl.program_id(1)
    k_bp, a_bp = _blocks(k_ptr, a_ptr, sk0, sk1, sa0, sa1, pid_c, pid_bh, N, d_k, CHUNK)
    kT_bp = tl.make_block_ptr(k_ptr + pid_bh * sk0, (d_k, N), (1, sk1),
                              (0, pid_c * CHUNK), (d_k, CHUNK), (0, 1))
    beta = tl.load(b_ptr + pid_bh * sb0 + pid_c * CHUNK + tl.arange(0, CHUNK))[:, None]
    k = tl.load(k_bp)
    k_T = tl.load(kT_bp)
    a = tl.dot(k, k_T) * beta.to(tl.float32)
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


KERNELS = OrderedDict(pre_trans=pre_trans_kernel, pre_ptrT=pre_ptrT_kernel,
                      post_trans=post_trans_kernel, post_ptrT=post_ptrT_kernel)


def histogram(asm):
    c = Counter()
    for line in asm.splitlines():
        m = re.match(r"\s+([a-z][a-z0-9_]*)\b", line)
        if m and any(m.group(1).startswith(p) for p in INTERESTING):
            c[m.group(1)] += 1
    return c


def run(BH, N, d_k, CHUNK):
    k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
    b = torch.rand((BH, N), device=DEVICE, dtype=DTYPE)
    a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
    grid = (N // CHUNK, BH)
    flops = 2.0 * BH * N * CHUNK * d_k

    def go(kern):
        return kern[grid](k, b, a, k.stride(0), k.stride(1), b.stride(0),
                          a.stride(0), a.stride(1), N, d_k, CHUNK)

    # fp64 oracle: block-diagonal A[c] = diag(beta_c) K_c K_c^T
    k64 = k.double().view(BH, N // CHUNK, CHUNK, d_k)
    b64 = b.double().view(BH, N // CHUNK, CHUNK)
    ref = (b64[..., :, None] * (k64 @ k64.transpose(-1, -2))).reshape(BH, N, CHUNK)

    compiled, res, err = {}, {}, {}
    for name, kern in KERNELS.items():
        a.zero_()
        compiled[name] = go(kern)
        torch.cuda.synchronize()
        err[name] = (a.double() - ref).abs().max().item() / ref.abs().max().item()
        res[name] = benchmark(lambda kern=kern: go(kern), flops=flops)
    return res, compiled, err


def main():
    print("Q1: A = diag(beta) K K^T, scale folded into an operand vs. the accumulator")
    print("rel_err is max|measured - fp64 oracle| / max|oracle|")
    print()
    names = list(KERNELS)
    hdr = (f"{'config':<26}" + "".join(f"{n + ' ms':>13}" for n in names)
           + f"{'spills':>16}" + f"{'rel_err pre/post':>20}")
    print(hdr)
    print("-" * len(hdr))
    for N in (2048, 4096):
        for d_k in (64, 128):
            for CHUNK in (16, 32, 64, 128):
                res, comp, err = run(64, N, d_k, CHUNK)
                sp = "/".join(str(comp[n].n_spills) for n in names)
                e = f"{err['pre_trans']:.2e}/{err['post_trans']:.2e}"
                print(f"{f'N={N} d_k={d_k} C={CHUNK}':<26}"
                      + "".join(f"{res[n].ms:>13.4f}" for n in names)
                      + f"{sp:>16}{e:>20}")

    print()
    print("instruction mix  BH=64 N=2048 d_k=128 CHUNK=64")
    print("-" * 60)
    _, comp, _ = run(64, 2048, 128, 64)
    hists = {n: histogram(c.asm["amdgcn"]) for n, c in comp.items()}
    keys = sorted(set().union(*[set(h) for h in hists.values()]))
    print(f"{'mnemonic':<26}" + "".join(f"{n:>12}" for n in names))
    for kk in keys:
        row = [hists[n].get(kk, 0) for n in names]
        if any(row):
            print(f"{kk:<26}" + "".join(f"{v:>12}" for v in row))
    print(f"{'-- n_regs':<26}" + "".join(f"{comp[n].n_regs:>12}" for n in names))
    print(f"{'-- n_spills':<26}" + "".join(f"{comp[n].n_spills:>12}" for n in names))


if __name__ == "__main__":
    main()
