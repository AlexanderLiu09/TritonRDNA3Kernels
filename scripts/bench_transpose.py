"""Transpose-strategy microbenchmark: tl.trans vs. transposed-pointer load.

Question this answers: when a kernel needs B^T for a tl.dot, is it cheaper to
    (A) load the tile row-major and call tl.trans on the register value, or
    (B) build a block pointer with the shape/stride/order axes swapped and load
        the transposed tile directly?

Two representative call sites are measured:

1. Flash-attention scores, S = Q @ K^T. Q is (BLOCK_r, d), K is (BLOCK_c, d),
   and the K tile is re-read once per inner-loop step, so the transpose sits on
   the hot path. Measured both as an isolated dot-only loop and as the full
   flash_attention_fwd kernel from the package.

2. DeltaNet WU chunk-preprocessing, A = K @ K^T. Here the SAME tile is both
   operands, so strategy A loads K once and transposes in registers, while
   strategy B must issue a second (transposed) global load of the same bytes.
   That asymmetry does not exist in the flash-attention case.

A third baseline, `pre_T`, stores K already transposed in HBM as (d, N) and
loads it contiguously. It is not a drop-in option (it needs a layout change
upstream) but it separates "the strided load is slow" from "tl.trans is slow".

Conventions per CLAUDE.md: do_bench returns MILLISECONDS; TFLOP/s uses 1e12.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from trkernels.bench.harness import benchmark
from trkernels.kernels.flash_attention import flash_attention_fwd

DTYPE = torch.float16
DEVICE = "cuda"


# --------------------------------------------------------------------------- #
# Case 1: Q @ K^T, isolated. Identical global traffic and identical tl.dot in
# every variant; the only difference is how the (d, BLOCK_c) operand is formed.
# --------------------------------------------------------------------------- #
@triton.jit
def qk_trans_kernel(q_ptr, k_ptr, o_ptr,
                    stride_q0, stride_q1,
                    stride_k0, stride_k1,
                    stride_o0, stride_o1,
                    N: tl.constexpr, d: tl.constexpr,
                    BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr):
    """Strategy A: load K row-major as (BLOCK_c, d), transpose in registers."""
    pid_r = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_bp = tl.make_block_ptr(q_ptr + pid_bh * stride_q0, (N, d), (stride_q1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, d), (1, 0))
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (N, d), (stride_k1, 1),
                             (0, 0), (BLOCK_c, d), (1, 0))
    o_bp = tl.make_block_ptr(o_ptr + pid_bh * stride_o0, (N, BLOCK_c), (stride_o1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, BLOCK_c), (1, 0))

    q = tl.load(q_bp)
    acc = tl.zeros((BLOCK_r, BLOCK_c), dtype=tl.float32)
    for _ in range(0, N, BLOCK_c):
        k = tl.load(k_bp)
        acc += tl.dot(q, tl.trans(k))
        k_bp = tl.advance(k_bp, (BLOCK_c, 0))
    tl.store(o_bp, acc.to(o_ptr.dtype.element_ty))


@triton.jit
def qk_ptrT_kernel(q_ptr, k_ptr, o_ptr,
                   stride_q0, stride_q1,
                   stride_k0, stride_k1,
                   stride_o0, stride_o1,
                   N: tl.constexpr, d: tl.constexpr,
                   BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr):
    """Strategy B: block pointer with swapped shape/stride/order, load (d, BLOCK_c)."""
    pid_r = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_bp = tl.make_block_ptr(q_ptr + pid_bh * stride_q0, (N, d), (stride_q1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, d), (1, 0))
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (d, N), (1, stride_k1),
                             (0, 0), (d, BLOCK_c), (0, 1))
    o_bp = tl.make_block_ptr(o_ptr + pid_bh * stride_o0, (N, BLOCK_c), (stride_o1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, BLOCK_c), (1, 0))

    q = tl.load(q_bp)
    acc = tl.zeros((BLOCK_r, BLOCK_c), dtype=tl.float32)
    for _ in range(0, N, BLOCK_c):
        k_T = tl.load(k_bp)
        acc += tl.dot(q, k_T)
        k_bp = tl.advance(k_bp, (0, BLOCK_c))
    tl.store(o_bp, acc.to(o_ptr.dtype.element_ty))


@triton.jit
def qk_preT_kernel(q_ptr, k_ptr, o_ptr,
                   stride_q0, stride_q1,
                   stride_k0, stride_k1,
                   stride_o0, stride_o1,
                   N: tl.constexpr, d: tl.constexpr,
                   BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr):
    """Baseline: K already stored (d, N) in HBM, so the (d, BLOCK_c) load is contiguous."""
    pid_r = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_bp = tl.make_block_ptr(q_ptr + pid_bh * stride_q0, (N, d), (stride_q1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, d), (1, 0))
    k_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (d, N), (stride_k1, 1),
                             (0, 0), (d, BLOCK_c), (1, 0))
    o_bp = tl.make_block_ptr(o_ptr + pid_bh * stride_o0, (N, BLOCK_c), (stride_o1, 1),
                             (pid_r * BLOCK_r, 0), (BLOCK_r, BLOCK_c), (1, 0))

    q = tl.load(q_bp)
    acc = tl.zeros((BLOCK_r, BLOCK_c), dtype=tl.float32)
    for _ in range(0, N, BLOCK_c):
        k_T = tl.load(k_bp)
        acc += tl.dot(q, k_T)
        k_bp = tl.advance(k_bp, (0, BLOCK_c))
    tl.store(o_bp, acc.to(o_ptr.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Case 1b: the real flash-attention kernel, with the K load swapped to
# row-major + tl.trans. Byte-for-byte the package kernel otherwise.
# --------------------------------------------------------------------------- #
@triton.jit
def flash_attention_fwd_trans_kernel(q_ptr, k_ptr, v_ptr, o_ptr,
                                     stride_q0, stride_q1, stride_q2,
                                     stride_k0, stride_k1, stride_k2,
                                     stride_v0, stride_v1, stride_v2,
                                     stride_o0, stride_o1, stride_o2,
                                     N_q, N_kv, scale,
                                     d_k: tl.constexpr, d_v: tl.constexpr,
                                     BLOCK_r: tl.constexpr, BLOCK_c: tl.constexpr,
                                     causal: tl.constexpr):
    pid_qo = tl.program_id(0)
    pid_bh = tl.program_id(1)

    if causal:
        idx_r = (pid_qo * BLOCK_r + tl.arange(0, BLOCK_r))[:, None]
        stop = (pid_qo + 1) * BLOCK_r
    else:
        stop = N_kv

    q_bh_start = pid_bh * stride_q0
    k_bh_start = pid_bh * stride_k0
    v_bh_start = pid_bh * stride_v0
    o_bh_start = pid_bh * stride_o0
    qo_N_start = pid_qo * BLOCK_r

    q_block_ptr = tl.make_block_ptr(q_ptr + q_bh_start, (N_q, d_k), (stride_q1, stride_q2),
                                    (qo_N_start, 0), (BLOCK_r, d_k), (1, 0))
    # The one difference from the package kernel: K tile is loaded row-major.
    k_block_ptr = tl.make_block_ptr(k_ptr + k_bh_start, (N_kv, d_k), (stride_k1, stride_k2),
                                    (0, 0), (BLOCK_c, d_k), (1, 0))
    v_block_ptr = tl.make_block_ptr(v_ptr + v_bh_start, (N_kv, d_v), (stride_v1, stride_v2),
                                    (0, 0), (BLOCK_c, d_v), (1, 0))
    o_block_ptr = tl.make_block_ptr(o_ptr + o_bh_start, (N_q, d_v), (stride_o1, stride_o2),
                                    (qo_N_start, 0), (BLOCK_r, d_v), (1, 0))

    q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    l = tl.zeros((BLOCK_r, 1), dtype=tl.float32)
    m = tl.full((BLOCK_r, 1), value=float('-inf'), dtype=tl.float32)
    o_acc = tl.zeros((BLOCK_r, d_v), dtype=tl.float32)

    for start_c in range(0, stop, BLOCK_c):
        idx_c = (start_c + tl.arange(0, BLOCK_c))[None, :]
        neg_inf_mask = (idx_c < N_kv)
        if causal:
            neg_inf_mask = (idx_r >= idx_c) & neg_inf_mask

        k = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")

        S = tl.dot(q, tl.trans(k)) * scale
        S = tl.where(neg_inf_mask, S, float('-inf'))

        S_rowmax = tl.max(S, axis=1, keep_dims=True)
        new_m = tl.where(S_rowmax > m, S_rowmax, m)
        P = tl.exp(S - new_m)
        rescale_factor = tl.exp(m - new_m)

        l = rescale_factor * l + tl.sum(P, axis=1, keep_dims=True)
        o_acc = rescale_factor * o_acc + tl.dot(P.to(v.dtype), v)
        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_c, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_c, 0))
        m = new_m

    o_acc /= l
    tl.store(o_block_ptr, o_acc.to(o_ptr.dtype.element_ty), boundary_check=(0, 1))


def flash_attention_fwd_trans(q, k, v, causal, BLOCK_r=64, BLOCK_c=64):
    q, k, v = [x.contiguous() for x in (q, k, v)]
    B, H, N_q, d_k = q.shape
    N_kv, d_v = v.shape[-2], v.shape[-1]
    q_flat = q.view(-1, N_q, d_k)
    k_flat = k.view(-1, N_kv, d_k)
    v_flat = v.view(-1, N_kv, d_v)
    scale = 1.0 / (d_k ** 0.5)
    o = torch.empty((B * H, N_q, d_v), device=v.device, dtype=v.dtype)
    grid = lambda meta: (triton.cdiv(N_q, meta["BLOCK_r"]), B * H)
    flash_attention_fwd_trans_kernel[grid](
        q_flat, k_flat, v_flat, o,
        q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
        k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
        v_flat.stride(0), v_flat.stride(1), v_flat.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        N_q, N_kv, scale, d_k, d_v, BLOCK_r, BLOCK_c, causal)
    return o.view(B, H, N_q, d_v)


# --------------------------------------------------------------------------- #
# Case 2: DeltaNet WU, A = K @ K^T over chunks. Same tile is both operands.
# --------------------------------------------------------------------------- #
@triton.jit
def kkT_trans_kernel(k_ptr, a_ptr,
                     stride_k0, stride_k1,
                     stride_a0, stride_a1,
                     N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """Strategy A: one load of K, tl.trans for the second operand."""
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)

    k_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (N, d_k), (stride_k1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * stride_a0, (N, CHUNK), (stride_a1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))

    k = tl.load(k_bp)
    a = tl.dot(k, tl.trans(k))
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


@triton.jit
def kkT_ptrT_kernel(k_ptr, a_ptr,
                    stride_k0, stride_k1,
                    stride_a0, stride_a1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """Strategy B: two loads of the same chunk, the second via a transposed block ptr."""
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)

    k_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (N, d_k), (stride_k1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, d_k), (1, 0))
    kT_bp = tl.make_block_ptr(k_ptr + pid_bh * stride_k0, (d_k, N), (1, stride_k1),
                              (0, pid_c * CHUNK), (d_k, CHUNK), (0, 1))
    a_bp = tl.make_block_ptr(a_ptr + pid_bh * stride_a0, (N, CHUNK), (stride_a1, 1),
                             (pid_c * CHUNK, 0), (CHUNK, CHUNK), (1, 0))

    k = tl.load(k_bp)
    k_T = tl.load(kT_bp)
    a = tl.dot(k, k_T)
    tl.store(a_bp, a.to(a_ptr.dtype.element_ty))


@triton.jit
def kkT_rawT_kernel(k_ptr, a_ptr,
                    stride_k0, stride_k1,
                    stride_a0, stride_a1,
                    N: tl.constexpr, d_k: tl.constexpr, CHUNK: tl.constexpr):
    """Strategy B', transposed load via raw index arithmetic (no make_block_ptr).

    This is the form the in-progress WU kernel uses for its loads, so it is
    worth knowing whether it costs anything relative to the block-pointer form.
    """
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rows = (pid_c * CHUNK + tl.arange(0, CHUNK))
    cols = tl.arange(0, d_k)

    k_off = pid_bh * stride_k0 + rows[:, None] * stride_k1 + cols[None, :]
    kT_off = pid_bh * stride_k0 + cols[:, None] + rows[None, :] * stride_k1
    a_off = pid_bh * stride_a0 + rows[:, None] * stride_a1 + tl.arange(0, CHUNK)[None, :]

    k = tl.load(k_ptr + k_off)
    k_T = tl.load(k_ptr + kT_off)
    a = tl.dot(k, k_T)
    tl.store(a_ptr + a_off, a.to(a_ptr.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
def run_qk_micro(BH, N, d, BLOCK_r, BLOCK_c):
    q = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    k = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    k_pre = k.transpose(1, 2).contiguous()          # (BH, d, N)
    o = torch.empty((BH, N, BLOCK_c), device=DEVICE, dtype=DTYPE)
    grid = (N // BLOCK_r, BH)
    flops = 2.0 * BH * N * N * d

    def launch(kern, kt):
        kern[grid](q, kt, o,
                   q.stride(0), q.stride(1),
                   kt.stride(0), kt.stride(1),
                   o.stride(0), o.stride(1),
                   N, d, BLOCK_r, BLOCK_c)

    variants = OrderedDict(
        trans=lambda: launch(qk_trans_kernel, k),
        ptr_T=lambda: launch(qk_ptrT_kernel, k),
        pre_T=lambda: launch(qk_preT_kernel, k_pre),
    )
    # Correctness cross-check: all three must agree on the last row-block output.
    ref = None
    for name, fn in variants.items():
        o.zero_()
        fn()
        torch.cuda.synchronize()
        if ref is None:
            ref = o.clone()
        else:
            assert torch.allclose(o.float(), ref.float(), atol=1e-2, rtol=1e-2), \
                f"{name} disagrees with trans"

    return {name: benchmark(fn, flops=flops) for name, fn in variants.items()}


def run_kkT(BH, N, d_k, CHUNK):
    k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
    a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
    grid = (N // CHUNK, BH)
    flops = 2.0 * BH * N * CHUNK * d_k

    def launch(kern):
        kern[grid](k, a,
                   k.stride(0), k.stride(1),
                   a.stride(0), a.stride(1),
                   N, d_k, CHUNK)

    variants = OrderedDict(
        trans=lambda: launch(kkT_trans_kernel),
        ptr_T=lambda: launch(kkT_ptrT_kernel),
        raw_T=lambda: launch(kkT_rawT_kernel),
    )
    ref = None
    for name, fn in variants.items():
        a.zero_()
        fn()
        torch.cuda.synchronize()
        if ref is None:
            ref = a.clone()
        else:
            assert torch.allclose(a.float(), ref.float(), atol=1e-2, rtol=1e-2), \
                f"{name} disagrees with trans"

    return {name: benchmark(fn, flops=flops) for name, fn in variants.items()}


def run_flash(B, H, N, d, causal, BLOCK_r=64, BLOCK_c=64):
    q = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)
    k = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)
    v = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)

    o_ptr_t = flash_attention_fwd(q, k, v, causal, BLOCK_r, BLOCK_c)
    o_trans = flash_attention_fwd_trans(q, k, v, causal, BLOCK_r, BLOCK_c)
    torch.cuda.synchronize()
    assert torch.allclose(o_ptr_t.float(), o_trans.float(), atol=1e-2, rtol=1e-2)

    # 2 GEMMs of 2*N*N*d each, halved when causal.
    flops = 4.0 * B * H * N * N * d * (0.5 if causal else 1.0)
    return OrderedDict(
        trans=benchmark(lambda: flash_attention_fwd_trans(q, k, v, causal, BLOCK_r, BLOCK_c),
                        flops=flops),
        ptr_T=benchmark(lambda: flash_attention_fwd(q, k, v, causal, BLOCK_r, BLOCK_c),
                        flops=flops),
    )


def report(title, rows, baseline="trans"):
    print()
    print(title)
    print("-" * len(title))
    names = list(rows[0][1].keys())
    header = f"{'config':<34}" + "".join(f"{n + ' ms':>14}" for n in names) \
             + "".join(f"{n + ' TF/s':>14}" for n in names) + f"{'speedup':>26}"
    print(header)
    for cfg, res in rows:
        line = f"{cfg:<34}"
        line += "".join(f"{res[n].ms:>14.4f}" for n in names)
        line += "".join(f"{res[n].tflop_s:>14.2f}" for n in names)
        speedups = " ".join(
            f"{n}={res[baseline].ms / res[n].ms:.2f}x" for n in names if n != baseline)
        line += f"{speedups:>26}"
        print(line)


def main():
    print(f"torch {torch.__version__} | triton {triton.__version__}")
    print(f"device {torch.cuda.get_device_name(0)} | dtype {DTYPE}")
    print("speedup is relative to `trans` (>1 means the alternative is faster)")

    rows = []
    for N in (1024, 2048, 4096):
        for d in (64, 128):
            for BLOCK in (32, 64):
                cfg = f"BH=32 N={N} d={d} BLOCK={BLOCK}"
                rows.append((cfg, run_qk_micro(32, N, d, BLOCK, BLOCK)))
    report("CASE 1: Q @ K^T, isolated dot loop (flash-attention inner loop)", rows)

    rows = []
    for N in (2048, 4096):
        for d_k in (64, 128):
            for CHUNK in (16, 32, 64, 128):
                cfg = f"BH=64 N={N} d_k={d_k} CHUNK={CHUNK}"
                rows.append((cfg, run_kkT(64, N, d_k, CHUNK)))
    report("CASE 2: A = K @ K^T per chunk (DeltaNet WU preprocessing)", rows)

    rows = []
    for N in (1024, 2048, 4096):
        for d in (64, 128):
            for causal in (False, True):
                cfg = f"B=4 H=8 N={N} d={d} causal={causal}"
                rows.append((cfg, run_flash(4, 8, N, d, causal)))
    report("CASE 1b: full flash_attention_fwd (end-to-end)", rows)


if __name__ == "__main__":
    main()
