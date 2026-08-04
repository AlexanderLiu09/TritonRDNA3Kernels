# triton-rdna3-kernels: project pipeline

A staged plan for hand-written Triton kernels on AMD RDNA3 (Radeon RX 7800 XT,
gfx1101, native), culminating in a forward-pass Gated DeltaNet kernel that is
validated inside the current open model it powers. Each stage introduces exactly
one new idea on top of the previous one, so the hard capstone is reached by
accretion rather than by a leap.

## 0. Thesis and what "done" means

1. The ecosystem is CUDA-first. The differentiator of this repo is that every
   kernel is developed, tested, and benchmarked on ROCm/RDNA3, with the diffs
   from CUDA assumptions documented: WMMA instead of MFMA, wave32 instead of
   wave64, LDS budget, and re-tuned tile/chunk sizes.
2. The sharpened through-line: this is a from-scratch RDNA3 implementation of the
   current linear-attention architecture (Gated DeltaNet), dropped into and
   characterized on the actual SOTA open model that uses it (the Qwen3.5 hybrid
   family), on consumer AMD hardware nobody tunes for. That reframes the work
   from "portfolio reproduction of known kernels" to "the hard current thing, on
   the hardware the ecosystem ignores, validated in situ." It is also the framing
   that matches an ML-systems lab's interests (backend portability, specialized
   hardware, quantization and attention kernels).
3. Success is **correctness plus characterization** first, with throughput as a
   real second-order goal pursued honestly. The discipline is about which
   baseline you measure against, not about avoiding speed:
   - Not a credible win, do not claim one: beating a vendor library on hardware
     it is tuned for. Dense GEMM will not beat hipBLASLt/rocBLAS; a well-covered
     AOTriton FlashAttention config on gfx1101 is a match-at-best target.
   - A legitimate win, and the intellectual core of the project: beating a
     CUDA-tuned kernel running on RDNA3. FLA out of the box is tuned for a config
     space that is not this hardware's, so a kernel hand-tuned for wave32, WMMA,
     and the LDS budget can beat FLA-on-RDNA3. That is not overclaiming, that is
     the finding, and it is the whole point of the re-tuning story.
   - Local end-to-end speed is legitimately on the table, but only in the right
     regime and against a fair baseline. Prefill (long prompt) is compute-bound on
     real GEMMs and is not winnable. Decode (single-user, batch 1, token by token)
     is memory-bandwidth-bound on streaming weights from HBM, and that is a regime
     where these kernels have leverage: the w4a16 weight-traffic reduction and the
     GDN-vs-FLA-on-RDNA3 opening both cash out in decode. A batch-1 decode
     tokens/sec win is claimable if the baseline is honest (the best available path
     on the same card: HF default, torch.compile, a real int4 kernel for the
     quantized comparison, FLA for the GDN layers). A "win" over bf16 eager, or any
     strawman baseline, is not.
   - The honest absolute metric is fraction of the roofline (the ~624 GB/s HBM
     peak for memory-bound kernels, WMMA peak for compute-bound ones), not a
     headline ratio against an arbitrary baseline.
   The deliverable remains a correct RDNA3 implementation of a current
   architecture and an honest characterization of what is different on this
   hardware, now with a fair-baseline local decode speedup as a real target on top
   of that (point 6, Phase 5, Section 9).
4. Every kernel ships with (a) a correctness test against a trusted reference and
   (b) a benchmark with a disclosed methodology. Numbers are single-card RDNA3 on
   native gfx1101.
5. **In-situ validation principle.** Where a kernel has a host in a real model,
   its strongest correctness claim is not a unit test but "dropped into the real
   model, output quality (perplexity) is unchanged." Where it does not, the
   synthetic oracle stands. This principle is what Phase 5 cashes in.
6. **Honest-baseline guardrail (binding on the writeup).** An end-to-end decode
   speedup is a real target (point 3), so the guardrail is about the baseline and
   the regime, not a ban. Report in-model results with an honest per-op latency
   breakdown, name the exact baseline and regime (batch size, prefill vs decode,
   context length), and never claim a prefill win or a win over a strawman
   baseline. State small or negative net effects plainly. A batch-1 decode win
   over a fair baseline is a headline; a win over bf16 eager is not.

## 0a. Current status

**`deltanet_plan.md` supersedes this document for Phases 4b and 5.** It reorders
that work decode-first: the recurrent decode kernel owns the headline tokens/sec
number, and the chunkwise kernel becomes a parallel learning track rather than a
prerequisite. Read it before starting anything in Phase 4b or Phase 5 below.

1. Phases 0, 1, and 2 are complete.
2. Phase 3 (FlashAttention forward) is complete: kernel, wrapper, docstrings,
   decode support, and tests all landed. Note the Qwen3.5 softmax layers use
   `head_dim = 256`, not 128, so that configuration still needs a spill check
   before the Phase 5 module swap.
3. Phase 4a is partially done. The host-looped `naive_linear_attention.py` is
   implemented and tested; the fused in-kernel-loop `linear_attention.py` is
   still a stub.
4. Phase 4b is in progress with the kernels stubbed. Oracles, the (B, T, H, d)
   layout migration, and a 240-parameter test suite exist;
   `deltanet/delta_net_WU.py` has its kernel body commented out, so
   `test_delta_net_WU.py::test_compute_WU_A_matrix` fails on every parametrization.
5. **The FLA compile scout is done**, and it changes the Phase 4b/5 plan. Findings:
   - FLA 0.5.2's ops run correctly on native gfx1101. Our fp32 oracles match
     `fused_recurrent_gated_delta_rule` and `chunk_gated_delta_rule` at Qwen3.5
     dimensions; see `tests/test_fla_parity.py`.
   - There is no `fla/configs/` directory in this version, and `gfx11`, `RDNA`,
     and `wave32` appear nowhere in the FLA source. Its only AMD signal is
     `IS_AMD = (device_platform == 'hip')`, which does not separate CDNA from
     RDNA3.
   - The decode kernel is **not autotuned**. `fused_recurrent.py` hardcodes
     `BV = min(8, next_pow2(V))`, `num_warps=1`, `num_stages=3`. Sweeping all
     three on this card (`scripts/bench_fla_gdn_sweep.py`) gives a split verdict:
     - `num_stages` does nothing measurable, 1.000x at every batch size. Section
       4c of `deltanet_plan.md` predicted this was the RDNA3 leak. It is not.
     - `BV = 8` is already optimal. Every larger value is slower, and 64 and 128
       spill badly (428 and 555 slots).
     - **`num_warps = 1` is a real leak, worth up to 1.27x.** Setting it to 4
       drops registers from 86 to 42, roughly doubling occupancy, and lifts
       achieved bandwidth from 49.6% to 62.9% of peak at batch 32 and from 58.6%
       to 73.2% at batch 64. The win appears from batch 4 upward and is invisible
       at batch 1, where dispatch dominates. This is the upstream PR: make
       `num_warps` device-aware rather than adding a config directory.
   - The real constraint at batch 1 is **kernel dispatch**, not the kernel. An
     empty Triton launch costs about 14 microseconds on this WSL2 stack, which
     is 57% of the wall time of a batch-1 GDN decode step. Subtracting it, FLA's
     kernel body runs at 53 to 59% of the 624 GB/s anchor. Across 24 GDN layers
     that is roughly 358 microseconds per token of pure dispatch, capping decode
     near 2800 tokens/sec before any arithmetic. See Section 6a; this is the
     WSL2 measurement hazard, now quantified.
6. The Qwen3.5 `config.json` read (Phase 5) is done and independently confirmed
   against the local GGUF. Constants live in `src/trkernels/utils/qwen35.py`,
   which can re-derive and re-check them via `assert_matches_gguf`.

## 1. Hardware and environment (constraints that shape every kernel)

1. GPU: AMD RX 7800 XT, RDNA3, **native gfx1101** (Navi 32). No GFX override.
   Disclose "native gfx1101" in published numbers; it is a stronger claim than
   the historical gfx1100 override.
2. Stack: ROCm 7.2.4 on WSL2, Ubuntu 24.04. PyTorch and Triton from validated
   AMD ROCm wheels. GPU visibility under WSL2 comes from
   `HSA_ENABLE_DXG_DETECTION=1` (the `/dev/dxg` path), not a GFX override.
3. `tl.dot` lowers to **WMMA**, not the MFMA matrix cores on CDNA (MI300).
   Expect lower peak matmul throughput and different optimal tiling.
4. Wavefront is **wave32**. A Triton "warp" here is 32 lanes.
5. On-chip scratchpad is **LDS**, and it is tighter than the MI300/A100 budgets
   that public autotune configs assume. Chunk and tile sizes will need
   re-tuning; that re-tuning is itself a documented finding.
6. Peak HBM bandwidth anchor: GDDR6 at 19.5 Gbps effective on a 256-bit bus,
   so $f_{\text{mem}} \times \text{bus}/8 \approx 624$ GB/s. Memory-bound
   kernels are judged as a fraction of this.
7. **VRAM budget: 16 GB.** This gates in-situ model work. A 9B model in BF16
   (~20 GB of weights) does not fit; the fits-in-16GB in-situ target is the
   smaller family member (see Phase 5). After BF16 4B correctness succeeds,
   Transformers INT8 9B is a secondary module-swap target: quantized weights do
   not change the BF16 GDN activation/FP32-state contract. GGUF/llama.cpp remains
   separate because it does not expose the PyTorch module boundary.

## 2. Pipeline overview

```mermaid
flowchart LR
  P0[Phase 0: vector_add + harness] --> P1[Phase 1: RMSNorm / softmax / SwiGLU]
  P1 --> P2[Phase 2: matmul then w4a16]
  P2 --> P3[Phase 3: FlashAttention fwd]
  P3 --> P4a[Phase 4a: chunkwise linear attention]
  P4a --> P4b[Phase 4b: DeltaNet fwd]
  P4b --> P5[Phase 5: Gated DeltaNet fwd + in-situ in Qwen3.5]
  P5 --> P6[Phase 6: autotune + FLA comparison + writeup]
```

The chain is load-bearing: Phase 2 (`tl.dot` to WMMA) is the substrate for the
dense batched matmuls inside the chunkwise forms, and Phase 3 (tiling plus
online state carry) is the skeleton that Phases 4a through 5 specialize. Phase 5
is where the linear-attention kernel meets the real model.

## 3. Phases

### Phase 0: pipeline validation
1. **Goal**: prove the whole path works on real silicon, not the interpreter.
2. **New concept**: launch/grid model on device; a reusable benchmark harness.
3. **Kernels**: `vector_add`.
4. **Oracle**: `torch` elementwise add.
5. **Metric**: GB/s (3 arrays moved: read x, read y, write out), reported as a
   fraction of ~624 GB/s peak.
6. **Reading**: Triton tutorial 01.
7. **Done when**: editable install resolves and `import trkernels` works outside
   the puzzle venv; the test passes on device; the harness prints a sane GB/s;
   a real `@triton.jit` kernel JITs and launches (not under `TRITON_INTERPRET=1`).
8. **Status**: complete.

### Phase 1: memory-bound fusion
1. **Goal**: legible early wins from fusing memory-bound ops.
2. **New concept**: per-row reductions and normalization; masked loads with
   correct identity values.
3. **Kernels**: `rmsnorm` (first), `softmax`, `swiglu`.
4. **Oracle**: `torch` references (`F.rms_norm` / manual, `softmax`, SwiGLU).
5. **Metric**: GB/s vs eager.
6. **Reading**: Liger-Kernel RMSNorm (STUDY) before writing yours; Triton
   tutorial 02 (softmax).
7. **Done when**: all three pass and beat eager on the bandwidth metric at a
   representative shape.
8. **Status**: complete. All three benchmark at ~70 to 78% of the ~624 GB/s
   anchor; `BLOCK_SIZE=1` (one row per program) confirmed optimal for the
   memory-bound reductions on RDNA3.

### Phase 2: tiled and quantized GEMM
1. **Goal**: the dense matmul substrate, then the quantized centerpiece.
2. **New concept**: 2D tiling to WMMA via `tl.dot`; in-kernel dequant.
3. **Kernels**: `matmul` (FP16), then `matmul_w4a16` (4-bit weight, 16-bit
   activation, dequant fused in-kernel).
4. **Oracle**: `torch.matmul`; for w4a16, a dequant-then-matmul reference built
   from the ARMOR bit-packing (`pack_int4_into_int32`).
5. **Metric**: TFLOP/s ($2MNK$ flops). For w4a16, also note the reduced weight
   memory traffic, which is where the real win lives.
6. **Reading**: Triton tutorial 03; AWQ; Marlin (STUDY, CUDA-only, the port gap
   to WMMA is part of the writeup).
7. **Done when**: dense matmul is correct (will not beat hipBLASLt, do not claim
   it); w4a16 is correct and shows the memory-traffic advantage.
8. **Status**: complete.

### Phase 3: FlashAttention forward
1. **Goal**: online-softmax attention with tiling and cross-block state carry.
2. **New concept**: carrying running `(m, l, acc)` across KV blocks.
3. **Kernels**: `flash_attention` forward.
4. **Oracle**: `torch.nn.functional.scaled_dot_product_attention` (dispatches to
   AOTriton FA on ROCm).
5. **Metric**: TFLOP/s and latency vs SDPA.
6. **Reading**: FlashAttention 1 and 2; Triton tutorial 06.
7. **Done when**: forward matches SDPA to tolerance, causal and non-causal.
8. **RDNA3 note**: even plain FA is rough on gfx11 (compiler stack-frame limits,
   no CK backward). Forward only. Expect to cap block sizes for LDS/registers.
9. **Concurrent task (FLA compile scout).** Independently of the FA kernel, run
   the FLA scout now: does flash-linear-attention's chunk path compile and run on
   native gfx1101 at all? This is cheap, it is on nobody's critical path yet, and
   its outcome forks Phases 4 to 6. Record which configs (if any) fail to
   compile; the autotune pruning pattern is itself a finding. Do not build the
   FLA comparison plan until this returns.

### Phase 4a: chunkwise linear attention forward
1. **Goal**: the chunkwise skeleton in its simplest form, no gates, no delta.
2. **New concept**: carrying a **matrix** state $S$ across chunks; decomposing
   output into an intra-chunk (causal) contribution plus an inter-chunk (state
   read) contribution.
3. **Kernels**: `linear_attention_chunk` forward.
4. **Oracle**: a simple recurrent linear-attention reference (write the naive
   $O(T)$ recurrence in PyTorch; the chunkwise kernel must match it under the
   same explicit input/state/cast dtype contract). Measure output and final-state
   relative Frobenius error separately, starting at $10^{-3}$ for FP16 and
   $10^{-2}$ for BF16, with a denominator floor and maximum-absolute-error log.
   FP64 is an optional small-shape algebra diagnostic, not a completion gate.
   FLA's plain linear-attention path is a secondary cross-check, contingent on
   the scout.
5. **Metric**: latency at fixed $(B, H, T, d)$ and chunk size $C$.
6. **Reading**: FLA chunkwise linear attention; the GLA blog/paper for the chunk
   decomposition notation. Match their notation in code and writeup.
7. **Done when**: chunkwise output matches the recurrent reference across a sweep
   of $T$ and chunk size $C$, including $T$ not divisible by $C$.

### Phase 4b: DeltaNet forward
1. **Goal**: add the delta rule, isolating the one genuinely new primitive.
2. **New concept**: the **WY representation / UT transform**, i.e. a per-chunk
   inverse of a lower-triangular matrix (a triangular solve inside each chunk).
   This is what softmax and plain linear attention do not have.
3. **Kernels**: `deltanet_chunk` forward.
4. **Oracle**: FLA's recurrent DeltaNet form as ground truth. Test the chunkwise
   kernel against it; do not trust the chunkwise form against itself.
5. **Metric**: latency; correctness is the headline here, not speed.
6. **Reading**: "Parallelizing Linear Transformers with the Delta Rule over
   Sequence Length" (Yang et al., NeurIPS 2024) and Songlin Yang's DeltaNet blog
   series for the exact UT-transform construction. Use their notation verbatim.
7. **Done when**: matches the recurrent DeltaNet reference to tolerance; the
   per-chunk triangular solve is numerically stable across chunk sizes.

### Phase 5: Gated DeltaNet forward, validated in Qwen3.5 (capstone)
1. **Goal**: the current architecture, on RDNA3, correct and characterized, and
   then dropped into the real model that uses it.
2. **New concept**: data-dependent decay/gating ($\alpha_t$ decay, $\beta_t$
   update) folded into the chunked matmuls on top of a working delta mechanism.
3. **Kernels**: `gated_deltanet_chunk` forward.
4. **Oracle (correctness)**: FLA's recurrent Gated DeltaNet form as ground truth,
   over a sweep of sequence lengths and chunk sizes.
5. **In-situ target (the capstone payoff).** The Qwen3.5 hybrid family is a 3:1
   interleave of Gated DeltaNet linear-attention layers and full/gated attention
   layers (roughly three-quarters of the token-mixing layers are Gated DeltaNet).
   That means this kernel has a real, current host, and one that runs locally.
   - **Primary correctness path**: use Qwen3.5-4B in BF16 for the first in-situ
     module swap. Its inspected configuration uses 16 projected Q/K heads and 32
     value heads, both with head dimension 128; the reference repeats each Q/K
     head twice before the core. Core Q/K/V and output are BF16, while the
     recurrent state is FP32 with shape `[B,32,128,128]`. Re-read `config.json`
     when pinning the model revision; the checked-in config remains the spec.
   - **Secondary scale path**: after BF16 4B passes, load Qwen3.5-9B through
     Transformers with an INT8 weight backend such as bitsandbytes and repeat the
     module-swap validation. Compare against the same stock INT8 9B model. Run a
     load-and-one-forward scout first because bitsandbytes support for consumer
     RDNA is a preview path and WSL2 behavior must be measured. INT8 changes the
     weight-linears/backend, not the GDN core contract: projected activations stay
     BF16 and recurrent state stays FP32.
   - **No GGUF module swap**: a Q8 GGUF under llama.cpp does not expose the
     PyTorch module boundary required for this Triton integration. Treat a
     llama.cpp port as a separate, out-of-scope backend project.
   - **Match their variant, not a cousin.** The inspected 4B/9B architecture is
     32 layers in a repeated 3-GDN/1-full-attention pattern, with causal conv
     width 4 and dense FFNs. Preserve the exact Q/K normalization, gating, and
     layout behavior from the pinned Transformers implementation.
   - **Skip the vision tower.** These are VL models; run language-model-only to
     keep the VRAM budget for the language stack.
6. **Metric**: correctness vs the recurrent reference is the headline. For in
   situ: perplexity unchanged versus the stock model on a small eval set, plus an
   honest per-op latency breakdown (Section 6a). Then attempt the real thing: a
   batch-1 decode tokens/sec measurement with the kernels swapped in, against a
   fair baseline (Section 0.3, point 3). To move the end-to-end needle the swap
   must cover the dominant decode cost (the weight matmuls via w4a16, then the GDN
   layers), not just RMSNorm. Report the baseline and regime explicitly; a decode
   win over a fair baseline is a headline, a win over bf16 eager is not.
7. **Reading**: "Gated Delta Networks: Improving Mamba2 with Delta Rule" (Yang et
   al., 2024) for the gated recurrence and the chunkwise gated algorithm; the
   Qwen3.5 / Qwen3-Next model card and `config.json` for the exact deployed
   variant. Note that vLLM serves this family using FLA's Triton GDN kernels, so
   FLA-in-vLLM is the existing production reference on this axis.
8. **Numerical note**: with many GDN layers in sequence, per-layer error
   compounds, so perplexity-unchanged is a genuinely demanding bar. Budget for it
   being harder to pass than the synthetic oracle.
9. **Stretch (optional, writeup only)**: note how KDA / Gated DeltaNet-2 extend
   this with channel-wise gates. Do not implement unless Phase 5 lands early; the
   channel-wise variants add complexity exactly where the stack is most fragile.

### Phase 6: characterization, optimization, and writeup
1. **Goal**: the dedicated end-loaded period. All kernels are correct by now, so
   this phase freezes the harness, benchmarks everything under one consistent
   methodology, does the optimization work, and assembles the writeup. This is
   where the per-kernel dev-log notes (Section 5, step 6) become a coherent
   results narrative, and where the throughput work from Section 0.3 happens.
2. **Frozen-methodology bench sweep.** Re-benchmark every kernel with the matured
   harness at saturation-checked, matched shapes, so the results table is
   internally comparable. Place each kernel on the roofline (fraction of the ~624
   GB/s HBM peak or of WMMA peak). This is the honest absolute measure.
3. **Optimization.** Pick the highest-value kernels (the Gated DeltaNet capstone
   first, the dense matmul second) and optimize properly: autotune chunk/tile/warp
   configs for gfx1101, chase the roofline, and try to beat FLA-on-RDNA3 where the
   config-space gap allows (Section 0.3). Timeline discipline: do not optimize
   every kernel; the memory-bound Phase 1 kernels are already near the bandwidth
   ceiling and are not worth further tuning time.
   - **Deferred: unpredicated fast path for aligned `N`.** `boundary_check` with
     `padding_option="zero"` costs 3 to 16 percent on the DeltaNet chunk kernels,
     independent of transpose strategy (`results/transpose_study.md` section
     9.1). Add a `constexpr` flag selecting bare `tl.load` when
     `N % CHUNK_SIZE == 0`, keeping the boundary-checked path for the ragged
     tail. Correctness-neutral, so it is tuning work, not a Phase 4b blocker.
     Same treatment likely applies to `flash_attention.py` and the Phase 4a
     linear-attention kernels, which carry the same boundary checks.
4. **FLA comparison (contingent on the Phase 3 scout).** Frame set by
   measurement, not decided in advance. Three distinct comparisons, only the
   second is a headline:
   - within-FLA agreement (chunk vs recurrent) as a gate, not a result;
   - **your kernel vs FLA's chunk kernel**, same card, matched and
     numerically-verified shapes, ideally on the real Qwen3.5 GDN layer config;
   - **config-space experiment**: FLA autotunes over a CUDA/CDNA-shaped config
     list, so extend that list with RDNA3-appropriate configs (smaller chunk for
     LDS, `num_warps` for wave32) and measure whether the added configs win. If
     they do, the finding is "FLA's kernel is fine, its search space is the
     bottleneck," shown by intervention. This is a cleaner result than a
     from-scratch bake-off.
5. **Writeup**:
   - the RDNA3 vs CUDA diff (wave32, WMMA tiling, LDS-limited chunk size),
   - the re-tuning deltas from FLA's CUDA-tuned defaults,
   - the roofline placement per kernel and any speed win over FLA-on-RDNA3,
   - the in-situ Qwen3.5 result (correctness, per-op breakdown, honest net),
   - an honest limitations section (single card, forward only, WSL2 profiling
     caveats).
6. **Cross-platform (rented NVIDIA).** Run the same kernels on rented NVIDIA to
   get the RDNA3-vs-CUDA delta. Scope discipline: this box is for running the
   same kernels for comparison, not for writing new NVIDIA-specific kernels.
7. **Optional**: a blog post on RDNA3 vs CUDA kernel differences.

## 4. Division of labor: hand-written vs scaffolded

The kernels are hand-written. Infrastructure is scaffolded (optionally via
Claude Code) to protect the timeline.

1. **Hand-written by me** (`src/trkernels/kernels/*`): every `@triton.jit` body
   and its launch wrapper. These are the point of the project. Also mine: the
   in-situ **module-swap wiring** (the `nn.Module` wrappers that call my kernels
   with the model's exact forward signature), because that boundary is the kernel
   contract and getting it right is part of understanding the kernel.
2. **Scaffolded** (infra, safe to delegate):
   - `src/trkernels/bench/harness.py`: the `do_bench` wrapper, GB/s and TFLOP/s
     conversions, peak-bandwidth anchor, plotting.
   - `tests/`: test scaffolding and the `torch` / FLA reference oracles.
   - the in-situ harness *around* the swap: model load, perplexity eval, and
     per-layer shape extraction (the swap wiring itself is hand-written, point 1).
   - `env_check.py`, `scripts/bench_all.py`, repo plumbing, CI.
3. **Reviewed, not trusted**: scaffolded benchmark math is reviewed by hand,
   especially the ms-to-seconds conversion, decimal-unit constants ($10^9$,
   $10^{12}$), the byte/flop counts, and the L2 flush behavior of `do_bench`.

## 5. Per-kernel workflow loop

1. Read the spec for the kernel and the matching reading in `RESOURCES.md`.
2. Write the `@triton.jit` body and the Python wrapper by hand.
3. `pytest tests/test_<kernel>.py` until correctness passes against the oracle.
4. If the kernel has a model host, run the in-situ check (perplexity unchanged).
5. Run a quick sanity benchmark to confirm the kernel is in the right ballpark.
   The rigorous, methodology-frozen, cross-kernel-comparable benchmarking is
   deferred to the characterization phase (Phase 6), so every number shares one
   matured harness and one saturation-checked methodology. Per-kernel benching
   against an evolving harness produces numbers that are not comparable to each
   other, which defeats the point of the results table.
6. Log the qualitative surprise (the gotcha, the RDNA3-specific behavior, what
   broke and why) cheaply and immediately in a running dev log or the commit
   message, while it is fresh. The polished, benched writeup is assembled in
   Phase 6. The split is deliberate: fresh qualitative notes do not survive
   batching, but quantitative results must be batched for methodological
   consistency.

## 6. Oracles and metrics (summary)

1. Phase 0 to 3: oracle is a `torch` reference; metric is GB/s (memory-bound) or
   TFLOP/s (compute-bound).
2. Phase 4a: oracle is a dtype-matched naive recurrent linear-attention
   reference; correctness is output/state relative Frobenius error plus maximum
   absolute error, and the performance metric is latency. FP64 is only an
   optional algebra diagnostic.
3. Phase 4b and 5: oracle is FLA's **recurrent** form (not its chunk kernel);
   metric is latency, with correctness as the headline.
4. Phase 5 in situ: oracle is the stock Qwen3.5 model's output; metric is
   perplexity delta plus a per-op latency breakdown.

## 6a. In-situ measurement methodology (WSL2-safe)

1. `torch.profiler` and `rocprofv3`/omniperf are unreliable under WSL2, so do not
   build the per-op breakdown on them.
2. Extract the real per-layer shapes from the loaded model, then microbenchmark
   each op at those exact shapes with the existing `do_bench` harness.
3. Separately time the full forward with `torch.cuda.Event` (maps to HIP events
   and is reliable under WSL2). This gives honest per-op numbers and an honest
   net, without trusting a flaky profiler.
4. For the end-to-end decode claim (Section 0.3, Phase 5): measure batch-1
   tokens/sec over a fixed generation length, warm up first, hold context length
   fixed, and run baseline and swapped kernels in the same harness on the same
   card. Separate prefill time from decode time so the decode number is clean; the
   decode number is the honest one, prefill is not a target. Disclose the baseline
   (HF default, torch.compile, a real int4 path, or FLA for the GDN layers) in the
   result.

## 7. RDNA3 risk register

1. Compiler rough edges on gfx11 (register pressure, stack-frame limits seen in
   Triton FA on NAVI). Mitigation: cap block/chunk sizes, simplify before
   optimizing.
2. LDS-limited chunk size (FLA typically uses chunk ~64 even on CUDA). Expect to
   re-tune downward; document it.
3. No reliable backward on gfx11 for several attention stacks. Scope is forward
   only across Phases 3 to 5.
4. Profiling (rocprofv3, omniperf) is spotty under WSL2. For serious occupancy
   data, a bare-metal Linux boot is more reliable. In-situ per-op numbers use the
   Section 6a workaround instead.
5. Environment fragility: the ROCm PyTorch/Triton wheels are validated and must
   not be overwritten by PyPI wheels. Interpreter/puzzle work stays in a separate
   venv; FLA baseline work stays in `fla-test` on local wheels.
6. **FLA compile risk (gates Phase 6).** FLA's heavy chunk kernels are exactly
   the ones most likely to hit gfx11 compiler edges. If FLA does not build, the
   comparison degrades and "FLA's chunk kernels do not build on gfx1101 out of
   the box" becomes the documented result and the concrete justification for the
   from-scratch kernel. Resolved by the Phase 3 scout.
7. **VRAM budget (gates Phase 5 in situ).** 16 GB. Use the 4B family member in
   BF16 for primary in-situ correctness; the 9B in BF16 does not fit. Attempt
   Transformers INT8 9B only after a bitsandbytes ROCm/WSL2 feasibility scout,
   and compare it against the same stock INT8 model.

## 8. Candidate extensions (not committed; gated on access and scope)

These are parked deliberately. They are not numbered phases and should not
displace the spine. Recorded here so the scoping decisions are not relitigated.

1. **ARMOR block-diagonal kernel (blocked on checkpoint access).** Block-diagonal
   weights decompose a dense GEMM into independent smaller GEMMs and skip the
   off-diagonal blocks, a pure FLOP reduction with no special hardware feature,
   so it wins on RDNA3. It stays in Triton (a batched/blocked dense GEMM, the
   dual-batched pattern from Phase 2) and is unforgeable because it is my own
   published work. The interesting content is the tension between the theoretical
   FLOP saving and WMMA tile underfill as blocks shrink; that tradeoff is the
   characterization finding. This is the on-brand RDNA3 win if pursued.
2. **ARMOR 2:4 cross-platform contrast (blocked on checkpoint access).** 2:4
   structured sparsity is accelerated by NVIDIA sparse tensor cores (via `mma.sp`
   / cuSPARSELt) and on AMD only on CDNA3 (MI300), not on RDNA3. So on this card
   it is a negative result by construction. The legitimate finding is the
   contrast: the same ARMOR 2:4 checkpoint, measuring what 2:4 buys on NVIDIA
   (using the vendor path, PyTorch semi-structured / cuSPARSELt, not a
   hand-written competitive kernel) versus why it buys nothing on RDNA3 and
   precisely which hardware feature is absent. Scoping decision, binding: 2:4 is a
   cross-platform contrast measured with vendor tooling, not a from-scratch
   kernel competing with cuSPARSELt/Sparse-Marlin. The competitive-kernel version
   abandons the AMD edge, leaves the Triton toolchain, and enters a crowded
   expert arena; do not do it.

## 9. Explicitly out of scope (drift guards)

1. A local decode speedup is a real target, not out of scope. What is out of
   scope is claiming it dishonestly: no prefill speedup claim (compute-bound, not
   winnable), and no win asserted against a strawman baseline such as bf16 eager.
   The claimable version is a batch-1 decode tokens/sec win over the best
   available path on the same card, with baseline and regime disclosed (Section 0,
   points 3 and 6).
2. The rented NVIDIA box (Phase 6) runs the same kernels for comparison. It does
   not become a 2:4 or CUDA-kernel-writing sub-project.
3. Backward kernels remain out of scope across Phases 3 to 5 (one deliberate
   RMSNorm backward, if done, is a separate learning exercise, not a phase).

## 10. Reference map

1. Phases 0 to 1: Triton tutorials 01 to 02; Liger-Kernel (STUDY).
2. Phase 2: Triton tutorial 03; AWQ; Marlin / Sparse-Marlin (STUDY).
3. Phase 3: FlashAttention 1 and 2; Triton tutorial 06.
4. Phases 4a to 5: flash-linear-attention (STUDY and oracle); DeltaNet blog
   series and paper; Gated DeltaNet paper. Match their notation.
5. Phase 5 in situ: the Qwen3.5 / Qwen3-Next model card and `config.json`;
   FLA-in-vLLM as the production reference for the GDN layers.
6. Cross-cutting: AMD ROCm Triton kernel-dev tutorial; RDNA3 practical
   reference; AOTriton releases for gfx1101 support tracking.
