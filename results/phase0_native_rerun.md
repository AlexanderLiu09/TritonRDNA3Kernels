# Phase 0 re-run: native Ubuntu vs WSL2, matched at ROCm 7.2.4

Re-execution of the Phase 0 study (`results/phase0_gdn_baseline.md`) on the
native Ubuntu boot, 2026-08-06. This document supersedes the interim native
run taken earlier the same day on system ROCm 7.2.1 (preserved in git at
commit `7842a6f`): the system was upgraded to ROCm 7.2.4 at 17:49 via
`apt full-upgrade` specifically so both boots run identical userspace, and
everything below was re-measured on the matched stack. Section 3 records what
the 7.2.1 -> 7.2.4 upgrade itself changed (nothing measurable), which is what
makes the WSL2-vs-native attribution clean.

Same card, same wheels, same scripts, same flags as the WSL2 study.
Reproduce:

```
~/venvs/trkernels/bin/python -m pytest tests/test_fla_parity.py
~/venvs/trkernels/bin/python scripts/bench_gdn_baseline.py --batch 1 2 4 8 32
~/venvs/trkernels/bin/python scripts/bench_fla_gdn_sweep.py --batch 1 2 4 8 16 32 64
```

---

## 1. Headline

1. **The dispatch floor halved: 13.9 us on WSL2, 7.0 us native, and it is the
   driver path, not the ROCm version.** With both boots now on ROCm 7.2.4
   userspace, the WSL2 shim is the only remaining stack difference, and the
   7.2.1 -> 7.2.4 upgrade moved no number by more than run-to-run noise.
   Batch-1 decode drops from 26.5 to 21.4 us wall; its dispatch share from
   56% to 35%.
2. **The kernel itself is exactly as fast as on WSL2.** At batch 32, where
   dispatch is 2% of wall time, work time agrees to about 1% (420.5 us WSL2
   vs 425.2 us native). Registers, spills, and LDS are bit-identical in every
   configuration measured.
3. **Every FLA finding replicates on the matched stack.** `num_warps=4` is
   worth a median 1.26x at batch 32 and 64 (WSL2: 1.27x, 1.25x), reaching
   73.4% of peak at batch 64 (WSL2: 73.2%). `num_stages` is flat within
   0.4%. `BV=8` is optimal at every batch size measured, 1 through 64
   (section 6.3), and also wins the full BV x num_warps x num_stages cross
   product at batches 32 and 64 (section 6.4); the 428/555-slot spill
   signature at BV >= 64 turns out to be specific to `num_warps=1`. All 61
   parity tests pass; the upstream `num_warps` case is now confirmed on two
   driver stacks and two ROCm point releases.
4. **The venv is healthy after the upgrade.** Full suite: 6685 passed, 120
   failed, exactly the known `test_delta_net_WU.py` set. The suite wall time
   (176 s vs 212 s on 7.2.1 vs 348 s on WSL2) is not a benchmark: the 7.2.1
   session started with a cold Triton compile cache, so only the controlled
   numbers below should be compared.
5. **The prefill T=2048 anomaly survives the matched stack**: 4.07 to 4.27 ms
   across five native runs vs 3.69 ms on WSL2 (11 to 14% slower), while
   T=512 and T=8192 are 5 to 13% faster natively. It is not a ROCm-version
   effect and not an autotune coin flip; section 5 has the full accounting.
6. **New tooling finding: FLA's chunk kernels persist their autotune
   elections to disk, keyed without the ROCm runtime version.** Elections
   made on 7.2.1 silently survived the upgrade and were reused by the first
   7.2.4 runs, with the election printout suppressed on cache hits. The
   elections were cleared and re-run on 7.2.4 for this document; the winners
   came out identical, so no number changed, but the mechanism is a real
   confounder class for any future stack change. Details in section 5.1.

---

## 2. Environment

| | WSL2 (phase 0 record) | native Ubuntu (this run) |
|---|---|---|
| Boot | WSL2 on Windows, `/dev/dxg` shim | Ubuntu 24.04, kernel 6.8.0-137-generic |
| System ROCm | 7.2.4 userspace | **7.2.4** (`/opt/rocm-7.2.4`, rocm-core 7.2.4.70204, upgraded 2026-08-06 17:49) |
| torch / triton | 2.9.1+rocm7.2.1 / 3.5.1+rocm7.2.1 | identical wheels from `~/wheels/` |
| GPU visibility | `HSA_ENABLE_DXG_DETECTION=1` | `HIP_VISIBLE_DEVICES=0` (masks the Raphael gfx1036 iGPU; the 7800 XT is device 0) |
| Display | Windows desktop on the card | desktop on the card (HDMI is on the 7800 XT) |
| `~/sam-poc` | present | absent on this boot |

Two facts that make the comparison meaningful:

1. **The system runtime is what actually runs.** The benchmark process maps
   `/opt/rocm-7.2.4/lib/libamdhip64.so.7.2.70204` and
   `libhsa-runtime64.so.1.18.70204`; the torch wheel does not shadow them
   with bundled copies. So the ROCm version under test is genuinely 7.2.4 on
   both boots, and the interim 7.2.1 numbers genuinely ran on a different
   runtime.
2. **The kernel driver did not change.** The in-tree amdgpu module of kernel
   6.8.0-137 serves both the 7.2.1 and 7.2.4 measurements (no DKMS package),
   so the upgrade isolated userspace exactly.

The venv is unchanged from the 7.2.1 session and matches
`requirements-trkernels.txt` (torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1,
editable FLA 0.5.2 at `~/projects/flash-linear-attention`, einops 0.8.2);
`torch.cuda` reports gfx1101 with 30 WGPs. `~/models` remains empty on this
boot (GGUF cross-check and llama.cpp baseline unavailable here).

Method: identical to the WSL2 study; all timings through
`trkernels.bench.harness.benchmark` (do_bench, L2 flush on, decimal units).
Baseline ran three times (runs 1-2 back to back, run 3 after re-electing
autotune configs on 7.2.4); decode tables report run 2, with the three-run
spread noted where it exceeds 1%. The sweep ran three full rounds with
per-cell medians, matching the WSL section 8.1 protocol.

---

## 3. What the 7.2.1 -> 7.2.4 upgrade changed: nothing measurable

Interim native numbers (system ROCm 7.2.1, git `7842a6f`) against this run:

| quantity | 7.2.1 native | 7.2.4 native |
|---|---|---|
| floor, grid 1 / 512 us | 6.97-7.07 / 7.35-7.36 | 6.98-7.03 / 7.38-7.39 |
| batch-1 decode wall us | 21.1-21.2 | 21.2-22.1 |
| batch-32 decode work us | 420.8-423.0 | 422.7-425.2 |
| num_warps best vs default, batch 32 / 64 | 1.251x / 1.255x | 1.259x / 1.265x |
| w=4 GB/s at batch 64 | 455.6 | 458.1 |
| prefill B=1 T=2048 ms | 4.09-4.27 | 4.07-4.21 |
| parity / full suite | 61 pass / 6685+120 known | 61 pass / 6685+120 known |

Every difference is inside the run-to-run spread of either stack. Conclusion:
the WSL2-vs-native gap measured in this document is attributable to the
driver path (the `/dev/dxg` shim), not to the ROCm point release, and the
interim 7.2.1 numbers were not biased by the version mismatch.

---

## 4. The dispatch floor

Empty kernel that stores one integer, same as WSL section 6. Native values
are stable across all three runs to 0.1 us.

| grid | WSL2 us | native 7.2.4 us |
|---|---|---|
| 1 | 13.85 | 6.98-7.03 |
| 512 | 14.87 | 7.38-7.39 |
| 4096 | 16.75 | 9.19-9.21 |

The floor is 2.0x lower. It is still not free: 7.4 us per launch times 24 GDN
layers is 177 us of pure dispatch per decoded token before the 8 attention
layers and every weight matmul add theirs.

---

## 5. Decode and prefill

Decode: `fused_recurrent_gated_delta_rule` at `T=1`, one GDN layer, bf16, FLA
default launch constants. "work" subtracts the grid-512 floor of the same
run.

| batch | wall us WSL2 | wall us native | speedup | GB/s native | dispatch share WSL2 -> native | work us WSL2 -> native |
|---|---|---|---|---|---|---|
| 1 | 26.5 | 21.4 | 1.24x | 197.4 (31.6%) | 56.2% -> 35.2% | 11.6 -> 13.9 |
| 2 | 39.9 | 36.3 | 1.10x | 232.2 (37.2%) | 37.4% -> 20.7% | 25.0 -> 28.8 |
| 4 | 69.9 | 64.4 | 1.09x | 262.2 (42.0%) | 21.3% -> 11.7% | 55.1 -> 56.8 |
| 8 | 141.7 | 137.0 | 1.03x | 246.3 (39.5%) | 10.5% -> 5.5% | 126.8 -> 129.5 |
| 32 | 435.4 | 432.7 | 1.01x | 312.0 (50.0%) | 3.4% -> 1.7% | 420.5 -> 425.2 |

Three-run spread: batch 1 wall 21.2-22.1 us, batch 4 wall 64.4-66.9 us,
others within 1%. The wall-time gains are dispatch-shaped (large at batch 1,
gone by batch 32), and the batch-32 agreement is the evidence that kernel
execution did not change between boots. The small-batch "work" column is
wall minus a separately measured floor and inherits that floor's measurement
error; the batch-32 row is the number to trust for kernel speed. The kernel
occupies 86 registers, 0 spills, 256 B LDS at every batch size, and the FLA
Python wrapper costs nothing measurable over a direct launch, both unchanged.

GDN-only decode ceiling at batch 1: 1947 tok/s, up from 1572 on WSL2. Of the
514 us per token behind it, 177 us is dispatch (WSL2: 357 of 636), so the
dispatch-only cap rises from about 2800 to about 5650 tok/s.

Prefill: `chunk_gated_delta_rule`, bf16. Native column is run 3, taken after
the autotune elections were re-made on 7.2.4 (section 5.1); the bands span
all five native runs of the day.

| batch | T | WSL2 ms | native ms (band) | native vs WSL2 | Mtok/s/layer native |
|---|---|---|---|---|---|
| 1 | 512 | 0.774 | 0.696 (0.680-0.698) | 1.11x | 0.74 |
| 1 | 2048 | 3.691 | 4.207 (4.070-4.272) | 0.88x | 0.49 |
| 1 | 8192 | 27.515 | 24.115 (23.991-24.531) | 1.14x | 0.34 |
| 2 | 512 | 1.393 | 1.254 (1.230-1.261) | 1.11x | 0.82 |
| 2 | 2048 | 7.007 | 7.893 (7.829-7.984) | 0.89x | 0.52 |
| 2 | 8192 | 49.238 | 47.458 (46.550-47.458) | 1.04x | 0.35 |

The 512 -> 8192 per-token degradation is 2.2x, same as WSL2 (sequential
inter-chunk state scan). The path remains far from compute bound (1.6 to 3.9
TFLOP/s vs the ~24 TFLOP/s this repo's Flash Attention forward reaches).

The T=2048 rows are the one place native loses to WSL2, reproducibly, on
matched ROCm, with elections verified identical across both native stacks.
What remains unknowable is the WSL2 side: its elections were never recorded,
and its 14 us floor distorted every candidate timing the autotuner took
there, so WSL2 may simply have elected a config that happens to win at
T=2048, or the shim may shift relative kernel speeds. Either way the honest
statement is: on identical userspace, the chunk path is 11-14% slower at
T=2048 and 4-14% faster at the other four shapes.

### 5.1 Autotune elections persist on disk, keyed without the ROCm version

Found while chasing the T=2048 row; worth recording because it is a
confounder class, exactly what this re-run was meant to exclude.

1. Unlike the decode path (hardcoded constants, never autotuned), FLA's
   chunk kernels autotune, and this Triton build persists each election as
   `<kernel>.autotune.json` under `~/.triton/cache/`. The cache key is the
   Triton version, backend hash, kernel source hash, cache-invalidating env
   vars, and tuning key. **The ROCm runtime version is in none of them.**
2. On a disk-cache hit the autotuner is silent even with
   `TRITON_PRINT_AUTOTUNING=1` (the print fires only for fresh elections),
   so reuse is invisible unless you look for it.
3. Timeline on this machine: elections for the benchmark shapes were written
   at 14:48-14:56, before the 17:49 ROCm upgrade; the first 7.2.4 runs
   (baseline runs 1-2) silently reused those 7.2.1-elected configs.
4. Remedy: all `*.autotune.json` files were deleted and the elections re-run
   on 7.2.4 with printing on. The winners came out identical kernel by
   kernel: `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` BV=32,
   num_warps=4, num_stages=1; `chunk_fwd_kernel_o` BK=32, BV=32,
   num_warps=2; `l2norm_fwd_kernel` BT=16, num_warps=16; kkt solve BK=32,
   num_warps=1; recompute_w_u num_warps=8, num_stages=2; cumsum
   num_warps=2. Baseline run 3, taken on the fresh elections, matches runs
   1-2, so no reported number was contaminated.
5. Two rules for later phases: elections are also shared across sequence
   length (T=2048 reuses the winners timed at whatever shape ran first), so
   Phase 4 tuning should audit elections per shape; and any stack change
   (driver, ROCm, kernel) should start by clearing `*.autotune.json`, since
   nothing else will.

---

## 6. Launch-constant sweep

Same protocol as WSL section 8: three full rounds, per-cell median, every
configuration correctness-checked against FLA's default output and final
state before timing. Zero of the 252 timed configurations failed.

### 6.1 `num_warps`: holds, same magnitude

| batch | w=1 GB/s WSL2 -> native | w=4 GB/s WSL2 -> native | best vs default WSL2 -> native |
|---|---|---|---|
| 1 | 159.5 -> 198.7 | 161.3 -> 202.2 | 1.013x -> 1.040x |
| 2 | 205.7 -> 235.0 | 214.7 -> 261.1 | 1.110x -> 1.111x |
| 4 | 241.9 -> 261.4 | 262.9 -> 287.4 | 1.087x -> 1.099x |
| 8 | 236.5 -> 245.8 | 285.7 -> 293.4 | 1.208x -> 1.194x |
| 16 | 244.0 -> 247.0 | 303.0 -> 307.2 | 1.242x -> 1.244x |
| 32 | 309.7 -> 314.9 | 392.3 -> 396.4 | 1.267x -> 1.259x |
| 64 | 365.5 -> 362.2 | 456.8 -> 458.1 | 1.250x -> 1.265x |

From batch 16 up the two boots agree to about 1% in absolute GB/s in both
columns; the small-batch rows differ only because native wall time carries
half the dispatch. Registers fall 86 -> 56 -> 42 across warps 1 -> 2 -> 4
with zero spills, identical to WSL2. `num_warps=4` reaches 73.4% of peak at
batch 64 (WSL2: 73.2%). The evidence pack for the upstream PR is now: same
1.25-1.27x on WSL2/ROCm 7.2.4, native/7.2.1, and native/7.2.4.

### 6.2 `num_stages`: still no effect

Median ratio vs `num_stages=3`: batch 1 spans 0.997x-1.000x, batch 32 spans
0.996x-1.001x. Flat, matching WSL section 8.2; the `deltanet_plan.md` 4c
prediction of an RDNA3 `num_stages` leak remains unsupported for this
kernel.

### 6.3 `BV`: FLA's 8 is right at every batch size

The WSL2 comparison exists only at batch 32 (`num_warps=1`, `num_stages=3`,
medians):

| BV | NV | GB/s WSL2 -> native | vs default WSL2 -> native | regs | spills |
|---|---|---|---|---|---|
| 8 (FLA) | 16 | 307.1 -> 314.0 | 1.000x | 86 | 0 |
| 16 | 8 | 245.9 -> 249.6 | 0.801x -> 0.795x | 148 | 0 |
| 32 | 4 | 246.0 -> 270.6 | 0.801x -> 0.863x | 256 | 20 |
| 64 | 2 | 181.4 -> 175.6 | 0.591x -> 0.559x | 256 | 428 |
| 128 | 1 | 128.1 -> 122.1 | 0.417x -> 0.388x | 256 | 555 |

The full-batch picture, from a second three-round native set (median GB/s,
ratio vs BV=8 in parentheses; `num_warps=1`, `num_stages=3`):

| BV | regs | spills | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 86 | 0 | 201.7 | 236.1 | 262.9 | 245.4 | 245.5 | 313.8 | 358.9 |
| 16 | 148 | 0 | 198.5 (0.98) | 225.0 (0.96) | 205.5 (0.78) | 195.7 (0.80) | 191.6 (0.78) | 247.1 (0.79) | 286.2 (0.80) |
| 32 | 256 | 20 | 177.7 (0.88) | 195.1 (0.84) | 171.6 (0.66) | 183.5 (0.75) | 200.9 (0.82) | 273.2 (0.87) | 323.4 (0.90) |
| 64 | 256 | 428 | 77.4 (0.38) | 109.9 (0.46) | 116.6 (0.45) | 125.8 (0.51) | 156.6 (0.64) | 187.3 (0.60) | 193.1 (0.54) |
| 128 | 256 | 555 | 37.6 (0.19) | 62.9 (0.27) | 84.1 (0.32) | 103.4 (0.42) | 114.4 (0.47) | 129.9 (0.41) | 133.2 (0.37) |

Four readings:

1. `BV=8` is fastest at all seven batch sizes; there is no crossover hiding
   at any batch. Registers and spills are identical at every batch, as they
   must be (compile-time constants).
2. The heavily spilled configs are *worst at batch 1*, not best: raising BV
   lowers NV, and at batch 1 `BV=128` launches only `(1, 32)` = 32
   workgroups on 30 WGPs, so the spill traffic has no parallelism left to
   hide behind. Large-BV small-batch is doubly starved.
3. The spilled rows are the noisiest cells across run sets (BV=64 at batch
   32: 175.6 in the first native set vs 187.3 here); the ordering never
   changes.
4. Consistency of this second set with the first: its `num_warps`
   best-vs-default medians are 1.034/1.101/1.099/1.206/1.255/1.280/1.279x
   across batches 1-64, agreeing with section 6.1 within about 2%, and
   `num_stages` stays flat at batch 32 (1.000-1.008x). At batch 1 the
   `num_stages` medians wandered as low as 0.94x, which is dispatch noise on
   a 512-workgroup launch and one more reason to read only the large-batch
   rows of any sweep.

### 6.4 Cross product: `BV=8, num_warps=4` wins outright; the spill story is warp-dependent

The 1-D sweeps hold the other knobs at FLA's defaults, so they never test
BV against `num_warps=4`. The `--grid` mode (5 BV x 3 warps x 4 stages = 60
configs) was run at batches 32 and 64, three rounds; the table shows
configurations that made every round's top 15, by median GB/s.

| batch | config | GB/s | % peak | regs | spills | LDS |
|---|---|---|---|---|---|---|
| 32 | BV=8 w=4 s=3 | 398.9 | 63.9% | 42 | 0 | 256 |
| 32 | BV=8 w=4 s=4/2/1 | 388.5-395.4 | 62-63% | 42 | 0 | 256 |
| 32 | BV=8 w=2 (all s) | 336.8-342.9 | 54-55% | 56 | 0 | 256 |
| 64 | BV=8 w=4 (all s) | 457.6-459.0 | 73.3-73.6% | 42 | 0 | 256 |
| 64 | BV=64 w=4 (all s) | 397.9-399.9 | 64% | 139 | 0 | 1024 |

1. The overall winner is exactly FLA's default with `num_warps=4` and
   nothing else changed: `BV=8`, any `num_stages` (the four stages variants
   sit within 1.3% at both batches). The upstream recommendation stays a
   one-knob change.
2. The BV >= 64 spill catastrophe of section 6.3 is a `num_warps=1`
   artifact. At `num_warps=4` the same BV=64 tile compiles to 139 registers,
   zero spills, and 1 KB of LDS: splitting the tile across four waves
   shrinks the per-lane accumulator below the spill threshold, at the cost
   of LDS staging. It still loses 13-15% to `BV=8 w=4`, but from occupancy,
   not spilling.
3. Practical rule extended from the WSL study: `n_spills` is a function of
   the launch constants jointly, not of BV alone, so a spill check must be
   re-done whenever `num_warps` changes.

---

## 7. What this changes for Phase 1

Updates to the WSL doc's section 11, now on matched stacks:

1. **Batch-1 decode is no longer majority-dispatch, but the body-only
   headroom is 1.0 to 1.3x, not the 2.9x a dispatch-only bound suggests.**
   Dividing the 21.4 us wall by the 7.4 us floor gives 2.9x only if the
   kernel body could take zero time. It cannot: the step must move about
   4.22 MB (2 x 2.10 MB state read and write, plus ~20 KB activations;
   cross-check: 197.4 GB/s x 21.4 us = 4.22 MB). At the 458 GB/s this
   kernel demonstrated, that is 9.2 us of unavoidable memory time, so the
   wall floor is 7.4 + 9.2 = 16.6 us against 21.4 measured: at most 1.29x.
   Even that is optimistic, because 458 GB/s was demonstrated at 32768
   workgroups while batch 1 launches 512, where measured work-basis
   bandwidth is 304 GB/s, and 4.22 MB / 304 GB/s = 13.9 us is exactly the
   measured work time: the body already sits at its byte floor for the
   bandwidth it achieves. Batch-1 wins therefore come from deleting
   launches (fusing the conv, HIP graphs) and deleting bytes (for example a
   lower-precision state, a numerics tradeoff), not from body tuning, and
   kernel body quality is graded at batch 8 and up. The WSL2 doc's "near
   1.9x" carried the same overstatement; its byte-floor bound was nearer
   1.1x.
2. **The honest comparison bar is unchanged**: FLA at `num_warps=4`, 396
   GB/s at batch 32 and 458 GB/s (73.4% of peak) at batch 64.
3. **Launch count remains the end-to-end lever, at half the previous
   weight**: 177 us of dispatch per token caps decode near 5650 tok/s before
   any other work (WSL2: 357 us, ~2800). HIP graph capture and fusing the
   width-4 causal conv are still the biggest end-to-end wins.
4. **The `num_warps` PR is confirmed portable** across two driver stacks and
   two ROCm point releases, with bit-identical occupancy telemetry.
5. **New for Phase 4**: autotune elections persist on disk without stack
   versioning (section 5.1). Tuning work should clear or pin
   `~/.triton/cache/**/*.autotune.json` around any stack change and audit
   elections per shape.

---

## 8. Loose ends

1. `plan.md` (sections 6a, 7) and `ARCHITECTURE.md` still describe the WSL2
   environment and its profiling constraints; the native boot should relax
   the profiling story (rocprofv3/omniperf), unverified so far. Revisit when
   Phase 1 profiling starts.
2. `~/sam-poc` does not exist on this boot; the two-venv framing in older
   docs is WSL-only history.
3. `~/models` is empty here: the GGUF cross-check and llama.cpp int8 9B
   baseline need either the WSL boot or a re-download.
4. The WSL2 side of the T=2048 prefill anomaly is unfalsifiable until
   someone records the autotune elections on that boot (boot into WSL, clear
   `*.autotune.json`, run the T=2048 prefill with
   `TRITON_PRINT_AUTOTUNING=1`, compare against section 5.1).
5. do_bench in this Triton build returns the mean, not the median, and
   `warmup`/`rep` are millisecond budgets, not iteration counts. Shared by
   every measurement on both boots, so comparisons are like for like.
