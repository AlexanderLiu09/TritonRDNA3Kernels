"""Mechanistic analysis behind bench_transpose.py: WHY the two strategies differ.

Prints, per transpose strategy:
  1. IR check: does tt.trans survive lowering, or is it folded into the tl.dot
     operand layout?
  2. AMDGCN instruction mix, using the RDNA3/gfx11 mnemonics. Note that gfx11
     renamed the memory ops relative to GCN/CDNA: it is global_load_b128 and
     ds_load_b128 / ds_store_b128, NOT global_load_dwordx4 / ds_read / ds_write.
     A regex written from CUDA or CDNA habit silently counts zero here.
  3. Compiler-reported VGPR count, scratch spills, and LDS bytes.

Run scripts/bench_transpose.py first for the timings this explains.
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict

import torch

import bench_transpose as bt

DEVICE = "cuda"
DTYPE = torch.float16

# gfx1101 mnemonic prefixes worth counting.
INTERESTING = ("global_", "ds_", "buffer_", "scratch_", "v_wmma", "v_permlane",
               "ds_bpermute", "s_barrier")


def histogram(asm: str) -> Counter:
    c = Counter()
    for line in asm.splitlines():
        m = re.match(r"\s+([a-z][a-z0-9_]*)\b", line)
        if m and any(m.group(1).startswith(p) for p in INTERESTING):
            c[m.group(1)] += 1
    return c


def show(title, compiled: "OrderedDict[str, object]"):
    print()
    print(title)
    print("-" * len(title))
    hists = {n: histogram(c.asm["amdgcn"]) for n, c in compiled.items()}
    names = list(hists)
    keys = sorted(set().union(*[set(h) for h in hists.values()]))
    print(f"{'mnemonic':<26}" + "".join(f"{n:>10}" for n in names))
    for k in keys:
        row = [hists[n].get(k, 0) for n in names]
        if any(row):
            print(f"{k:<26}" + "".join(f"{v:>10}" for v in row))
    print(f"{'-- n_regs':<26}" + "".join(f"{compiled[n].n_regs:>10}" for n in names))
    print(f"{'-- n_spills':<26}" + "".join(f"{compiled[n].n_spills:>10}" for n in names))
    print(f"{'-- LDS bytes':<26}"
          + "".join(f"{compiled[n].metadata.shared:>10}" for n in names))


def qk(N=2048, d=128, BLOCK=64, BH=8):
    q = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    k = torch.randn((BH, N, d), device=DEVICE, dtype=DTYPE)
    k_pre = k.transpose(1, 2).contiguous()
    o = torch.empty((BH, N, BLOCK), device=DEVICE, dtype=DTYPE)
    g = (N // BLOCK, BH)

    def go(kern, kt):
        return kern[g](q, kt, o, q.stride(0), q.stride(1), kt.stride(0), kt.stride(1),
                       o.stride(0), o.stride(1), N, d, BLOCK, BLOCK)

    return OrderedDict(trans=go(bt.qk_trans_kernel, k),
                       ptr_T=go(bt.qk_ptrT_kernel, k),
                       pre_T=go(bt.qk_preT_kernel, k_pre))


def kk(N=2048, d_k=128, CHUNK=64, BH=8):
    k = torch.randn((BH, N, d_k), device=DEVICE, dtype=DTYPE)
    a = torch.empty((BH, N, CHUNK), device=DEVICE, dtype=DTYPE)
    g = (N // CHUNK, BH)

    def go(kern):
        return kern[g](k, a, k.stride(0), k.stride(1), a.stride(0), a.stride(1),
                       N, d_k, CHUNK)

    return OrderedDict(trans=go(bt.kkT_trans_kernel),
                       ptr_T=go(bt.kkT_ptrT_kernel),
                       raw_T=go(bt.kkT_rawT_kernel))


def ir_check():
    print("IR: does tl.trans survive lowering?")
    print("-" * 60)
    for name, c in qk().items():
        ttir, ttgir = c.asm["ttir"], c.asm["ttgir"]
        print(f"  {name:<6}"
              f" tt.trans in ttir: {len(re.findall(r'tt.trans', ttir)):>2}"
              f" | tt.trans in ttgir: {len(re.findall(r'tt.trans', ttgir)):>2}"
              f" | ttg.local_alloc: {len(re.findall(r'ttg.local_alloc', ttgir)):>2}")
    print("  Both strategies stage the tile through LDS regardless; see the")
    print("  ds_store_b128 / ds_load_b128 counts below for whether that differs.")


if __name__ == "__main__":
    ir_check()
    show("Q @ K^T isolated  (N=2048 d=128 BLOCK=64)", qk())
    show("Q @ K^T isolated  (N=2048 d=64  BLOCK=64)", qk(d=64))
    show("WU K @ K^T        (N=2048 d_k=128 CHUNK=64)", kk())
    show("WU K @ K^T        (N=2048 d_k=128 CHUNK=128)", kk(CHUNK=128))
