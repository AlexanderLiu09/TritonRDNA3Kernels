# Phase 0 re-run: native Ubuntu vs WSL2

Re-execution of the Phase 0 study (`results/phase0_gdn_baseline.md`) on the
native Ubuntu boot of the same machine, 2026-08-06. The WSL2 numbers in that
document found that kernel dispatch dominated batch-1 decode, which motivated
the dual boot. This re-run answers three questions: how much of the dispatch
floor was the WSL2 shim, whether the launch-constant findings replicate, and
whether the venv rebuilt on this boot is healthy.

Same card, same wheels, same scripts, same flags. Reproduce:

```
~/venvs/trkernels/bin/python -m pytest tests/test_fla_parity.py
~/venvs/trkernels/bin/python scripts/bench_gdn_baseline.py --batch 1 2 4 8 32
~/venvs/trkernels/bin/python scripts/bench_fla_gdn_sweep.py --batch 1 2 4 8 16 32 64
```

---

## 1. Headline

1. **The dispatch floor halved: 13.9 us on WSL2, 7.0 us native.** The WSL doc
   predicted "single-digit microseconds" on native Linux; measured 6.97 to 7.07
   us at grid 1. Batch-1 decode drops from 26.5 to 21.2 us wall, and its
   dispatch share from 56% to 35%. Dispatch is no longer the majority of a
   batch-1 decode step, but at 179 us per token across 24 GDN layers it is
   still the largest single end-to-end lever.
2. **The kernel itself is exactly as fast as on WSL2.** At batch 32, where
   dispatch is 2% of wall time, work-basis bandwidth agrees to under 1%
   (420.5 us WSL2 vs 423.0 us native). Same GPU, same compiler, only the
   driver path changed. Registers, spills, and LDS are bit-identical in every
   configuration measured.
3. **Every FLA finding replicates.** `num_warps=4` is worth a median 1.25x at
   batch 32 and 64 (WSL2: 1.27x, 1.25x), reaching 73.0% of peak at batch 64
   (WSL2: 73.2%). `num_stages` is flat within 1.1%. `BV=8` remains optimal
   with the identical spill signature (0 / 0 / 20 / 428 / 555 slots at BV 8
   through 128). All 61 parity tests pass. The upstream `num_warps` case now
   has confirmation on two driver stacks.
4. **The venv rebuild is healthy.** Full suite: 6685 passed, 120 failed, the
   failures exactly the known `test_delta_net_WU.py` set (kernel body
   deliberately absent). Same counts as WSL2, in 212 s instead of 348 s.
5. **One anomaly: prefill at T=2048 is reproducibly 11 to 14% slower than
   WSL2** (4.09 to 4.27 ms vs 3.69 ms at batch 1), while T=512 and T=8192 are
   both 5 to 13% faster. Section 6 traces the likely mechanism to FLA's
   timing-based autotune choosing per-boot winners.

---

## 2. Environment delta

| | WSL2 (phase 0 record) | native Ubuntu (this run) |
|---|---|---|
| Boot | WSL2 on Windows, `/dev/dxg` shim | Ubuntu 24.04, kernel 6.8.0-137-generic |
| System ROCm | 7.2.4 userspace | 7.2.1 (`/opt/rocm-7.2.1`) |
| torch / triton | 2.9.1+rocm7.2.1 / 3.5.1+rocm7.2.1 | identical wheels from `~/wheels/` |
| GPU visibility | `HSA_ENABLE_DXG_DETECTION=1` | `HIP_VISIBLE_DEVICES=0` (masks the Raphael gfx1036 iGPU; the 7800 XT is device 0) |
| Display | Windows desktop on the card | desktop on the card (HDMI is on the 7800 XT, not the iGPU) |
| `~/sam-poc` | present | absent on this boot |

The venv was rebuilt on this boot from `~/wheels/` following the recipe in the
WSL doc section 2; the installed freeze matches `requirements-trkernels.txt`
(torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1 with exactly one
`triton*.dist-info`, editable FLA 0.5.2 at `~/projects/flash-linear-attention`,
einops 0.8.2). `torch.cuda` reports gfx1101 with 30 WGPs. `~/models` is empty
on this boot, so `assert_matches_gguf` and the llama.cpp int8 baseline are
unavailable here; neither is needed for Phase 0.

Method notes: identical scripts and flags as the WSL run, all timings through
`trkernels.bench.harness.benchmark` (do_bench, L2 flush on, decimal units).
The baseline ran twice back to back; run 2 is reported and run 1 agreed within
1% except batch 2 decode (4%) and the grid-4096 floor (9.1 vs 11.1 us). The
sweep ran three full rounds with per-cell medians, matching the WSL section
8.1 protocol. The only script change was prose: two WSL2-specific sentences in
`bench_gdn_baseline.py` were made boot-agnostic before running.

---

## 3. The dispatch floor

Empty kernel that stores one integer, same as WSL section 6.

| grid | WSL2 us | native us (run 1 / run 2) |
|---|---|---|
| 1 | 13.85 | 6.97 / 7.07 |
| 512 | 14.87 | 7.36 / 7.35 |
| 4096 | 16.75 | 11.11 / 9.12 |

The floor is 2.0x lower. It is still not free: 7 us per launch times 24 GDN
layers is 179 us of pure dispatch per decoded token before the 8 attention
layers and every weight matmul add theirs. The grid-4096 point is the noisiest
measurement in this study (9 to 11 us across runs); grids 1 and 512 are stable
to 0.1 us.

---

## 4. Decode

`fused_recurrent_gated_delta_rule` at `T=1`, one GDN layer, bf16, FLA default
launch constants. "work" subtracts the grid-512 floor of the same run.

| batch | wall us WSL2 | wall us native | speedup | GB/s native | dispatch share WSL2 -> native | work us WSL2 -> native |
|---|---|---|---|---|---|---|
| 1 | 26.5 | 21.2 | 1.25x | 199.0 (31.9%) | 56.2% -> 35.1% | 11.6 -> 13.8 |
| 2 | 39.9 | 38.0 | 1.05x | 222.1 (35.6%) | 37.4% -> 19.6% | 25.0 -> 30.6 |
| 4 | 69.9 | 64.9 | 1.08x | 260.2 (41.7%) | 21.3% -> 11.5% | 55.1 -> 57.4 |
| 8 | 141.7 | 136.9 | 1.03x | 246.5 (39.5%) | 10.5% -> 5.4% | 126.8 -> 129.5 |
| 32 | 435.4 | 430.4 | 1.01x | 313.7 (50.3%) | 3.4% -> 1.7% | 420.5 -> 423.0 |

Two readings:

1. The wall-time gains are exactly dispatch-shaped: large at batch 1, gone by
   batch 32. At batch 32 the two boots agree to 1%, which is the cleanest
   evidence that kernel execution itself did not change.
2. The small-batch "work" column moved the other way (11.6 -> 13.8 us at batch
   1) even though wall time fell. That column is wall minus a separately
   measured floor, and the subtraction inherits the floor's measurement error,
   which differs per boot. At batch 1 it is an estimate with a couple of
   microseconds of slack on either stack; the batch-32 row, where the
   correction is 2%, is the number to trust for kernel speed.

The kernel occupies 86 registers, 0 spills, 256 B LDS at every batch size,
unchanged from WSL2. The FLA Python wrapper again costs nothing measurable
over a direct kernel launch.

GDN-only decode ceiling at batch 1 (24 layers, everything else free): 1965
tok/s, up from 1572 on WSL2. Of the 507 us per token behind that number, 179
us is dispatch (WSL2: 357 us of 636), so the dispatch-only cap rises from
about 2800 to about 5600 tok/s.

---

## 5. Prefill

`chunk_gated_delta_rule`, bf16. Native column is run 2; run 1 in parentheses
where it differs meaningfully.

| batch | T | WSL2 ms | native ms | native vs WSL2 | Mtok/s/layer native |
|---|---|---|---|---|---|
| 1 | 512 | 0.774 | 0.692 | 1.12x | 0.74 |
| 1 | 2048 | 3.691 | 4.093 (4.272) | 0.90x | 0.50 |
| 1 | 8192 | 27.515 | 24.255 | 1.13x | 0.34 |
| 2 | 512 | 1.393 | 1.235 | 1.13x | 0.83 |
| 2 | 2048 | 7.007 | 7.847 (7.984) | 0.89x | 0.52 |
| 2 | 8192 | 49.238 | 46.977 | 1.05x | 0.35 |

The 512 -> 8192 per-token degradation is 2.2x, same as WSL2: the sequential
inter-chunk state scan still dominates long prompts. The prefill path remains
far from compute bound (1.6 to 3.9 TFLOP/s against the ~24 TFLOP/s this
repo's Flash Attention forward reaches).

The T=2048 slowdown is reproducible (both runs, both batches) and sits next
to speedups at T=512 and T=8192, so it is not general regression noise.
Mechanism, probed with `TRITON_PRINT_AUTOTUNING=1`: unlike the decode path,
the chunk path autotunes several of its kernels, and the autotune cache is
keyed so that the first shape to run selects the winner that later shapes
reuse (T=2048 triggered no re-autotune after T=512 had run). Selection is
timing-based, so each boot elects its own winners; on this boot
`l2norm_fwd_kernel` chose `BT=16, num_warps=16` and
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` chose `BV=32, num_warps=4,
num_stages=1`. The WSL2 winners were never recorded and its 14 us floor
distorted every candidate timing there, so an exact accounting is not
recoverable. The practical conclusion for Phase 4 stands either way:
timing-based autotune on this card is worth auditing per shape, and 10 to 15%
swings between plausible configs are on the table for the chunk path.

---

## 6. Launch-constant sweep

Same protocol as WSL section 8: three full rounds, per-cell median, every
configuration correctness-checked against FLA's default output and final
state before timing. Zero of the 252 timed configurations failed the check.

### 6.1 `num_warps`: the finding holds, at the same magnitude

| batch | w=1 GB/s WSL2 -> native | w=4 GB/s WSL2 -> native | best vs default WSL2 -> native |
|---|---|---|---|
| 1 | 159.5 -> 198.9 | 161.3 -> 201.0 | 1.013x -> 1.038x |
| 2 | 205.7 -> 235.2 | 214.7 -> 260.9 | 1.110x -> 1.109x |
| 4 | 241.9 -> 261.6 | 262.9 -> 287.4 | 1.087x -> 1.099x |
| 8 | 236.5 -> 246.2 | 285.7 -> 293.5 | 1.208x -> 1.192x |
| 16 | 244.0 -> 248.2 | 303.0 -> 304.3 | 1.242x -> 1.226x |
| 32 | 309.7 -> 315.0 | 392.3 -> 394.0 | 1.267x -> 1.251x |
| 64 | 365.5 -> 363.1 | 456.8 -> 455.6 | 1.250x -> 1.255x |

From batch 16 up, where dispatch is amortized, the two boots agree to under
1% in absolute GB/s in both columns. The small-batch rows differ only because
the native wall time carries half the dispatch. Registers fall 86 -> 56 -> 42
across warps 1 -> 2 -> 4 with zero spills, identical to WSL2, so the
occupancy mechanism is unchanged. `num_warps=4` reaches 73.0% of peak at
batch 64 (WSL2: 73.2%). The upstream PR case is strictly stronger: the same
1.25x, now measured on two driver stacks.

### 6.2 `num_stages`: still no effect

Median ratio vs FLA's `num_stages=3`: batch 1 spans 0.997x to 1.011x, batch
32 spans 1.000x to 1.004x. Flat within noise, matching WSL section 8.2. The
`deltanet_plan.md` 4c prediction of an RDNA3 `num_stages` leak remains
unsupported for this kernel.

### 6.3 `BV`: FLA's 8 is still right

Batch 32, `num_warps=1`, `num_stages=3`, medians.

| BV | NV | GB/s WSL2 -> native | vs default WSL2 -> native | regs | spills |
|---|---|---|---|---|---|
| 8 (FLA) | 16 | 307.1 -> 313.2 | 1.000x | 86 | 0 |
| 16 | 8 | 245.9 -> 249.4 | 0.801x -> 0.795x | 148 | 0 |
| 32 | 4 | 246.0 -> 271.4 | 0.801x -> 0.866x | 256 | 20 |
| 64 | 2 | 181.4 -> 173.3 | 0.591x -> 0.553x | 256 | 428 |
| 128 | 1 | 128.1 -> 121.3 | 0.417x -> 0.387x | 256 | 555 |

Same ordering, same catastrophic spilling past BV=32, bit-identical register
and spill counts. The BV=32 row is somewhat less bad natively (0.87x vs
0.80x) but nowhere near competitive.

---

## 7. What this changes for Phase 1

Updates to the WSL doc's section 11, in the same order:

1. **Batch-1 decode is no longer majority-dispatch, but the rewrite bound
   moved up, not down.** Dispatch is 35% of a 21.2 us step. A perfect kernel
   body would still cost the 7.4 us floor, so the achievable batch-1 speedup
   is bounded near 21.2 / 7.4 = 2.9x, up from 1.9x on WSL2. There is more
   room for a kernel to matter here than the WSL numbers suggested, though
   the tokens still live at larger batch and in launch count.
2. **The honest comparison bar is unchanged**: FLA at `num_warps=4`, which is
   394 GB/s at batch 32 and 455.6 GB/s (73.0% of peak) at batch 64. Beating
   `num_warps=1` is still beating a bug.
3. **Launch count remains the end-to-end lever, at half the previous
   weight.** 179 us of dispatch per token across the 24 GDN layers caps
   decode near 5600 tok/s before any other work (WSL2: 357 us, 2800 tok/s).
   HIP graph capture and fusing the width-4 causal conv into the recurrence
   are still the biggest end-to-end wins available; they are just no longer
   worth 2x on their own.
4. **The `num_warps` PR is confirmed portable.** Same magnitude, two driver
   stacks, bit-identical occupancy telemetry. Section 8.1 of the WSL doc plus
   section 6.1 here is the evidence pack.
5. **New for Phase 4**: the chunk path's timing-based autotune elects
   different winners per boot (section 5), so RDNA3 tuning work should pin
   and audit those choices per shape rather than trusting one boot's cache.

---

## 8. Loose ends

1. `plan.md` (sections 6a, 7) and `ARCHITECTURE.md` still describe the WSL2
   environment and profiling constraints; the native boot relaxes the
   profiling story (rocprofv3/omniperf are expected to work here) but none of
   that is re-verified yet. Update when Phase 1 profiling starts.
2. `~/sam-poc` does not exist on this boot, so the two-venv framing in
   CLAUDE.md/AGENTS.md/ARCHITECTURE.md is now WSL-only history.
3. `~/models` is empty here: the GGUF cross-check and the llama.cpp int8 9B
   system baseline need either the WSL boot or a re-download.
4. The grid-4096 dispatch floor varies 9 to 11 us across runs; grids 1 and
   512 are stable. Nothing downstream depends on the 4096 point.
5. do_bench in this Triton build returns the mean, not the median, and
   `warmup`/`rep` are millisecond budgets, not iteration counts. Both boots
   share this, so every comparison above is like for like, but older prose
   saying "median" (e.g. `bench_transpose_spill.py`) overstates the
   statistic.
