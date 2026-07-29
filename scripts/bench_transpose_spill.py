"""Is the flash-attention transpose gap a register-pressure effect?

bench_transpose_asm.py showed that neither strategy emits any LDS traffic: the
transpose is folded into the tl.dot operand layout either way. What differs is
VGPR pressure, and the packaged flash-attention kernel at 64x64 tiles is already
past the spill cliff on RDNA3 (wave32, 256 VGPR/lane budget).

This sweeps BLOCK_r x BLOCK_c and reports, for both strategies, the spill count
and the measured latency, so the correlation is visible directly. If the gap
closes wherever spills reach zero, the transpose choice is not intrinsically
expensive, it just costs registers that a saturated kernel does not have.
"""

from __future__ import annotations

import torch
import triton

from trkernels.bench.harness import benchmark
from trkernels.kernels.flash_attention import (
    flash_attention_fwd,
    flash_attention_fwd_kernel,
)

import bench_transpose as bt

DEVICE = "cuda"
DTYPE = torch.float16


def compile_stats(kern, BH, N, d, BLOCK_r, BLOCK_c, causal):
    q = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    k = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    v = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    o = torch.empty((BH, N, d), device=DEVICE, dtype=DTYPE)
    c = kern[(N // BLOCK_r, BH)](q, k, v, o,
                                 q.stride(0), q.stride(1), q.stride(2),
                                 k.stride(0), k.stride(1), k.stride(2),
                                 v.stride(0), v.stride(1), v.stride(2),
                                 o.stride(0), o.stride(1), o.stride(2),
                                 N, N, 1.0 / d ** 0.5, d, d,
                                 BLOCK_r, BLOCK_c, causal)
    return c.n_regs, c.n_spills, c.metadata.shared


def main():
    B, H, N = 4, 8, 2048
    causal = False
    print(f"flash_attention_fwd  B={B} H={H} N={N} causal={causal} dtype={DTYPE}")
    print("spills are compiler-reported scratch slots; ms is do_bench median")
    print()
    hdr = (f"{'d':>4}{'BLOCK_r':>9}{'BLOCK_c':>9}"
           f"{'trans spill':>13}{'ptrT spill':>12}"
           f"{'trans ms':>11}{'ptrT ms':>11}{'ptrT speedup':>14}")
    print(hdr)
    print("-" * len(hdr))

    for d in (64, 128):
        for BLOCK_r, BLOCK_c in ((16, 32), (16, 64), (32, 32), (32, 64),
                                 (64, 32), (64, 64), (64, 128), (128, 64)):
            if BLOCK_r * BLOCK_c * d > 64 * 64 * 128 * 2:
                continue
            q = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)
            k = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)
            v = torch.randn((B, H, N, d), device=DEVICE, dtype=DTYPE)
            try:
                _, s_tr, _ = compile_stats(bt.flash_attention_fwd_trans_kernel,
                                           B * H, N, d, BLOCK_r, BLOCK_c, causal)
                _, s_pt, _ = compile_stats(flash_attention_fwd_kernel,
                                           B * H, N, d, BLOCK_r, BLOCK_c, causal)
                r_tr = benchmark(lambda: bt.flash_attention_fwd_trans(
                    q, k, v, causal, BLOCK_r, BLOCK_c))
                r_pt = benchmark(lambda: flash_attention_fwd(
                    q, k, v, causal, BLOCK_r, BLOCK_c))
            except Exception as e:                      # OOM on LDS, bad tile, etc.
                print(f"{d:>4}{BLOCK_r:>9}{BLOCK_c:>9}   skipped: {type(e).__name__}")
                continue
            print(f"{d:>4}{BLOCK_r:>9}{BLOCK_c:>9}"
                  f"{s_tr:>13}{s_pt:>12}"
                  f"{r_tr.ms:>11.4f}{r_pt.ms:>11.4f}"
                  f"{r_tr.ms / r_pt.ms:>13.2f}x")


if __name__ == "__main__":
    main()
