# Phase 1 sanity bench: delta_net_recurrent vs FLA fused_recurrent

Preliminary (non-frozen) benchmark of the hand-written recurrent Gated
DeltaNet decode kernel against FLA 0.5.2's `fused_recurrent_gated_delta_rule`
at Qwen3.5 dimensions. Native Ubuntu boot, ROCm 7.2.4, RX 7800 XT (gfx1101),
2026-08-12. This is the per-kernel workflow's sanity check (plan.md section
5.5) and the performance half of the Phase 1 exit criterion in
`deltanet_plan.md`; the methodology-frozen, cross-kernel-comparable numbers
remain Phase 6 work.

Reproduce:

```
~/venvs/trkernels/bin/python -m pytest tests/test_delta_net_recurrent.py
~/venvs/trkernels/bin/python scripts/bench_delta_net_recurrent.py
```

The warp-sweep tables below use the Phase 0 protocol (3 full rounds,
per-cell medians, min-max bands), run via the same script's functions.

---

## 1. Headline

1. **The v1 kernel is at parity with tuned FLA.** At the matched best
   configurations (num_warps 4 or 8, identical BV=8 tiling, identical
   telemetry class), the two kernels are within about 1.6% of each other at
   every stable batch size, alternating which one leads. That meets the
   Phase 1 exit criterion "at or near FLA's fused_recurrent at Qwen3.5-4B
   dims".
2. **Correctness is stronger than tolerance-level.** On identical inputs the
   outputs are bitwise identical to FLA in several gate cells (relative
   Frobenius error exactly 0.0), and at worst 1.2e-5 on o and 5.7e-8 on the
   fp32 state across all gate cells and both l2norm settings.
3. **num_warps=8, which Phase 0's sweep never tried, is the best
   configuration for BOTH kernels at batch 8 and up.** Ours: 303/396/465
   GB/s at batch 8/32/64. FLA: 300/402/461. The Phase 0 tuned bar (FLA w=4)
   is beaten by w=8 on FLA itself by 1.5 to 2% at batch 32/64. This extends
   the upstream num_warps finding: the shipped w=1 default leaves not 1.25x
   but up to 1.28x on the table at batch 32 (402.5 vs 313.6).
4. **At num_warps=1 our kernel beats FLA's kernel body by 11 to 17% at every
   batch size** (section 5), the one config-matched gap that is far outside
   the bands. The likely mechanism is the block-pointer address arithmetic
   (results/transpose_study.md section 6): at one wave per workgroup there
   is no occupancy to hide address-ALU latency, which is where the two
   kernels differ most.
5. **Small-batch cells (B <= 4) are bimodally unstable on this desktop**, and
   per-config rankings there should not be trusted yet (section 6). This
   explains a contradictory pair of single-round observations that motivated
   the multi-round protocol.

![GB/s vs num_warps](phase1_recurrent_warps.png)
![GB/s vs batch](phase1_recurrent_batches.png)

---

## 2. What was compared, and why it is a matched task

1. Ours: `src/trkernels/kernels/deltanet/delta_net_recurrent.py`, direct
   launch (wrapper adds nothing measurable; api and raw rows agreed to
   under 1% in the full-script run). BLOCK_COL=8.
2. FLA: `fused_recurrent_gated_delta_rule_fwd_kernel` via the Phase 0
   direct-launch replica (`bench_gdn_baseline.launch_fused_recurrent`),
   BV=8, num_stages=3.
3. Both receive identical post-activation inputs (beta through sigmoid, g
   through logsigmoid, k L2-normalized, fp32 state) from
   `bench_gdn_baseline.make_gdn_inputs`. FLA's in-kernel activation branches
   are constexpr-eliminated in this configuration, so the timed binaries
   perform the same task. Verified, not assumed: the correctness gate runs
   before any timing.
4. Primary tables run with in-kernel q/k L2 norm OFF on both sides, matching
   the recorded Phase 0 configuration. With the norm ON on both sides (the
   production Qwen shape) parity holds (0.99x at batch 1 and 32); the norm
   costs about 3% at batch 1 and nothing at batch 32.
5. State conventions are symmetric after the S_in/S_out change: both kernels
   read an untouched initial state and write a separate final state; no
   wrapper copies.
6. Byte model, floors (per the roofline-check convention): a batch-1 step
   moves 4.22 MB, a 6.8 us floor at the 624 GB/s anchor, plus a measured
   dispatch floor of 7.4 to 8.7 us across the day's runs. Batch-1 wall times
   of 19 to 22 us sit close to the sum, which is why no batch-1 claim
   beyond parity is available to any kernel body.

---

## 3. Correctness gate (identical inputs, ours vs FLA)

| cell | o rel err | state rel err |
|---|---|---|
| B=1, l2norm off | 0.0 (bitwise) | 5.7e-8 |
| B=4, l2norm off | 1.2e-5 | 5.7e-8 |
| B=1, l2norm on | 0.0 (bitwise) | 5.7e-8 |
| B=4, l2norm on | 6.1e-7 | 5.7e-8 |

Tolerances were 1e-2 (bf16 o) and 1e-4 (fp32 state); the margins are 3 to 7
orders of magnitude. The 52-test oracle suite passes separately.

---

## 4. Tuned comparison, medians of 3 rounds (GB/s, min-max in parens)

| batch | ours w=4 | FLA w=4 | ours w=8 | FLA w=8 |
|---|---|---|---|---|
| 1 | 161.9 (116-203) | 120.9 (117-152) | 219.1 (157-220) | 213.3 (169-216) |
| 2 | 260.5 (194-262) | 195.7 (187-238) | 217.9 (214-252) | 233.7 (193-264) |
| 4 | 280.4 (242-281) | 286.6 (238-288) | 274.7 (250-296) | 295.8 (243-296) |
| 8 | 287.0 (277-288) | 294.7 (284-297) | 303.3 (286-305) | 299.6 (293-305) |
| 32 | 388.1 (370-388) | 394.4 (394-399) | 396.2 (394-404) | 402.5 (401-403) |
| 64 | 448.3 (441-452) | 453.8 (452-463) | 465.4 (462-469) | 460.6 (453-464) |

Reading guide: at batch 8/32/64 the bands are tight and the w=8 column wins
for both kernels; the batch 1 to 4 w=4 cells are contaminated by the
slow-mode of section 6 (visible as the wide bands) and should not be ranked.
Ours w=8 vs FLA w=8 at the stable batches: +1.2%, -1.6%, +1.0%. That is
parity, not a win; the run-to-run spread of either kernel is the same size.

Full 8-config sweep:

| batch | impl | w=1 | w=2 | w=4 | w=8 |
|---|---|---|---|---|---|
| 1 | ours | 207.5 (197-209) | 200.8 (195-207) | 161.9 (116-203) | 219.1 (157-220) |
| 1 | fla | 197.3 (189-200) | 194.8 (191-209) | 120.9 (117-152) | 213.3 (169-216) |
| 2 | ours | 263.6 (255-268) | 237.7 (237-263) | 260.5 (194-262) | 217.9 (214-252) |
| 2 | fla | 229.8 (229-233) | 240.3 (240-246) | 195.7 (187-238) | 233.7 (193-264) |
| 4 | ours | 303.9 (298-313) | 275.1 (272-276) | 280.4 (242-281) | 274.7 (250-296) |
| 4 | fla | 261.9 (255-263) | 272.5 (265-273) | 286.6 (238-288) | 295.8 (243-296) |
| 8 | ours | 287.3 (282-288) | 257.6 (241-261) | 287.0 (277-288) | 303.3 (286-305) |
| 8 | fla | 246.3 (245-247) | 261.3 (261-261) | 294.7 (284-297) | 299.6 (293-305) |
| 32 | ours | 352.0 (351-357) | 337.5 (328-338) | 388.1 (370-388) | 396.2 (394-404) |
| 32 | fla | 313.6 (313-314) | 344.4 (337-345) | 394.4 (394-399) | 402.5 (401-403) |
| 64 | ours | 399.8 (397-400) | 388.0 (380-388) | 448.3 (441-452) | 465.4 (462-469) |
| 64 | fla | 360.5 (355-361) | 394.6 (389-395) | 453.8 (452-463) | 460.6 (453-464) |

Registers (identical LDS 256 B, zero spills everywhere): ours 91/60/42/33
across w=1/2/4/8, FLA 86/56/42/31.

---

## 5. The one real config-matched gap: num_warps=1

| batch | ours w=1 | FLA w=1 | ours/FLA |
|---|---|---|---|
| 1 | 207.5 (197-209) | 197.3 (189-200) | 1.052x |
| 2 | 263.6 (255-268) | 229.8 (229-233) | 1.147x |
| 4 | 303.9 (298-313) | 261.9 (255-263) | 1.161x |
| 8 | 287.3 (282-288) | 246.3 (245-247) | 1.166x |
| 32 | 352.0 (351-357) | 313.6 (313-314) | 1.123x |
| 64 | 399.8 (397-400) | 360.5 (355-361) | 1.109x |

1. This comparison is floor-proof: same launch count, same bytes, same grid,
   same warp count, so dispatch and byte floors cancel and the gap is kernel
   body only. Bands are tight on both sides at every batch.
2. Candidate mechanism, not yet proven: the block-pointer form emits a
   constant-size address descriptor where FLA's raw pointer arithmetic
   materializes per-element address tensors (transpose_study.md section 6
   measured 2x to 5.8x address-ALU differences from exactly this choice).
   At w=1 a workgroup has a single wave, so no other wave hides that ALU
   latency; at w=4/8 the gap closes because both kernels become
   occupancy-rich enough to hide it and converge on the bandwidth wall.
3. Consequence: it is a finding about kernel construction on RDNA3, not a
   deployable win, because neither kernel should run at w=1. It also
   quantifies what FLA's shipped default (w=1) costs beyond occupancy.
4. Curiosity in the same data: at batch 2 to 4, ours-at-w=1 is the fastest
   stable cell of ANY configuration measured (303.9 at batch 4 vs 295.8 for
   FLA's best). Small-batch instability (section 6) says do not lean on
   this; it is flagged for the Phase 6 frozen re-run.

---

## 6. Small-batch measurement instability (affects B <= 4 only)

1. Symptom: individual (kernel, warp, batch) cells at batch 1 to 4 randomly
   measure a "slow mode" of roughly 1.5 to 2x the usual latency (for
   example, batch-1 w=4 cells at 27 to 36 us against the usual 20 to 22 us),
   and the affected cell differs between sessions. In one session it hit
   ours w=8 at batch 1 (36 us); in the 3-round protocol run it hit the w=4
   cells of BOTH kernels while w=8 measured clean. It is therefore a
   property of the measurement environment, not of any warp count.
2. Supporting evidence: the dispatch floor itself drifted 7.4 to 8.7 us
   between sessions the same day, and the desktop compositor runs on this
   card (phase0_native_rerun.md section 2), which is most visible in
   kernels whose total runtime is ~20 us.
3. Batch 8 and up is unaffected: bands there are 1 to 3%.
4. Rule adopted for this doc: per-config rankings at batch <= 4 are treated
   as unresolved. Parity claims at those batches rest on the overlapping
   bands, which is all they support.
5. For Phase 6: re-run the sweep on an idle desktop (or with the display on
   the iGPU), more rounds, and record the floor before and after each
   round.

---

## 7. Decisions and follow-ups

1. **Adopt num_warps=8 as the wrapper default** (was 4): best or tied at
   every stable batch, 33 regs, no spills. One-line change plus a test run.
2. **Dev log / upstream note**: the FLA num_warps PR evidence pack gains a
   point: w=8 beats its w=4 by a further 1.5 to 2% at batch 32/64 on
   gfx1101, and the total default-to-best gap at batch 32 is 1.28x.
3. **The w=1 body gap (section 5)** is the first genuinely new
   characterization finding of Phase 1; schedule an ISA diff (address-ALU
   instruction counts, the transpose-study method) to confirm the
   mechanism before writing it up.
4. Remaining Phase 1 scope: the width-4 causal conv kernel (standalone
   first), then activation fusion behind constexprs with the same bench
   re-run at matched flags.
5. The l2norm-on configuration is the production shape; when the activation
   fusion lands, the production comparison becomes fully fused ours vs
   fully fused FLA, and this doc's tables remain the unfused anchor.
