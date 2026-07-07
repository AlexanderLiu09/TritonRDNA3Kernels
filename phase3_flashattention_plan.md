# Phase 3: FlashAttention forward — plan + reading

## Context
Phase 2 (matmul + w4a16) is done. Phase 3 (plan.md) is FlashAttention forward. It
is the highest-leverage phase: its skeleton (tiling + carrying running state
across KV blocks) is what Phases 4a-5 (chunkwise linear attention, DeltaNet,
Gated DeltaNet capstone) specialize. Approach is concept-first, then guided
milestones. Kernel bodies are hand-written (CLAUDE.md scope); the SDPA oracle and
test harness are scaffolded.

## The one new concept: online softmax
Naive attention materializes the full `N x N` score matrix `S = QK^T` and its
softmax `P`, which is `O(N^2)` HBM traffic. FlashAttention never materializes it:
it tiles and computes the softmax incrementally.

Per query row, keep running state:
- `m`  = running max of scores seen so far (init `-inf`)
- `l`  = running sum of `exp(score - m)` (the denominator, init 0)
- `acc`= running unnormalized output `(Br, d)` (init 0)

For each KV block `j`:
1. `S_ij = (Q_i @ K_j^T) * scale`            -> (Br, Bc)   [tl.dot -> WMMA]
2. (causal only) mask key_index > query_index to `-inf`
3. `m_new = max(m, rowmax(S_ij))`
4. `P_ij  = exp(S_ij - m_new)`               -> (Br, Bc)
5. rescale old state to the new max, `alpha = exp(m - m_new)`:
   - `l   = l  * alpha + rowsum(P_ij)`
   - `acc = acc* alpha + P_ij @ V_j`          [second tl.dot -> WMMA]
6. `m = m_new`

At the end: `O_i = acc / l`, then store.

Step 5's `alpha = exp(m_old - m_new)` retroactively re-bases everything already
accumulated onto the new maximum, making the block-by-block result equivalent to
a full-row softmax while staying numerically stable and `O(N)` in memory. The two
`tl.dot`s (`Q@K^T` and `P@V`) reuse the Phase 2 WMMA substrate; the running-state
carry + rescale is the only genuinely new idea.

## Tiling (FA2 layout)
- Split `Q` into row blocks `Q_i` (Br rows). One program per `Q_i` -> grid is
  parallel over query blocks. Each program owns `O_i` (Br, d).
- Split `K, V` into blocks `K_j, V_j` (Bc rows); inner loop streams over `j`.
- Keep `m, l, acc` and `exp` in fp32; load Q/K/V as fp16/bf16; fold `1/sqrt(d)`
  into `Q` or apply to `S`.

## Milestones (one new idea each; review + ping between)
1. **M1 - non-causal, single head, no batch.** Get the `(m, l, acc)` carry +
   rescale correct against non-causal SDPA. Isolates the online softmax.
2. **M2 - causal masking.** Triangular mask on the diagonal block; skip
   above-diagonal KV blocks (loop `j` only up to the diagonal); below-diagonal
   unmasked. Correct against causal SDPA.
3. **M3 - batch and heads.** Add `(B, H)` as grid dims; stride bookkeeping for the
   `(B, H, N, d)` layout.
4. **M4 - benchmark + characterization.** TFLOP/s + latency vs SDPA; tune `Br/Bc`
   down for the gfx1101 LDS/register budget and document the re-tune delta.

## Division of labor
- Hand-written (you): `flash_attention_fwd` `@triton.jit` body + launch wrapper in
  `src/trkernels/kernels/flash_attention.py` (new file).
- Scaffolded (me): SDPA oracle + `tests/test_flash_attention.py` (causal +
  non-causal; a few `(B, H, N, d)` shapes including `N` not a multiple of the
  block; fp32-accumulate tolerance), reusing `trkernels.bench.harness.benchmark`
  for M4.
- I guide/review each milestone.

## RDNA3 constraints to bake in
- **Forward only** (no reliable backward on gfx11).
- **Cap `Br`/`Bc`** for LDS/registers (`acc` is `(Br, d)` fp32 in registers, plus
  `S`/`P` tiles in LDS). Expect `Br=Bc=64` or `32`, tuned down from CUDA's 128;
  the re-tune is itself a documented finding (plan.md sections 1.5, 7).
- **Oracle:** `torch.nn.functional.scaled_dot_product_attention` (dispatches to
  AOTriton FA on ROCm). Metric: TFLOP/s and latency vs SDPA.
- Attention flops for the metric: `~4 * B * H * N^2 * d` (the two matmuls),
  disclosed in the writeup.

## Recommended reading (before writing the kernel)
1. **Online softmax — Milakov & Gimelshein, "Online normalizer calculation for
   softmax" (arXiv:1805.02867).** The cleanest derivation of the running-max /
   running-sum recurrence and the rescale factor. Read this first; it is the
   mathematical core of everything above.
2. **FlashAttention — Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient
   Exact Attention with IO-Awareness" (arXiv:2205.14135).** Focus on the IO-aware
   tiling argument and the `(m, l)` online-softmax formulation (Algorithm 1). This
   is the "why."
3. **FlashAttention-2 — Dao, 2023, "FlashAttention-2: Faster Attention with Better
   Parallelism and Work Partitioning" (arXiv:2307.08691).** This is the algorithm
   to actually implement: parallelize over query blocks, keep the rescale out of
   the inner loop where possible, fewer non-matmul ops. Focus on the work
   partitioning and the forward-pass pseudocode.
4. **Triton tutorial 06, Fused Attention**
   (https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html).
   The reference Triton kernel structure: block pointers, the two-loop, the online
   softmax expressed in Triton. Closest thing to a template; read it last, after
   the math, and note where you'll shrink block sizes for gfx1101.
5. **RDNA3 / ROCm caveats (skim):** AMD ROCm Triton kernel-dev notes and the
   AOTriton FA status for gfx1101 — for the compiler stack-frame limits and why
   scope is forward-only. Context for M4, not needed for M1.

## Verification
1. `python -m pytest tests/test_flash_attention.py -q` - causal and non-causal
   pass against SDPA across the shape sweep at the chosen tolerance.
2. `python tests/test_flash_attention.py` (M4) - prints TFLOP/s + latency vs SDPA
   and the chosen `Br/Bc`.
3. Reuse the existing harness; do not re-derive ms->s or the flop count.

## Starting point
Read (1) and (3) at minimum, then ping me. I scaffold the SDPA oracle + test
harness, and we start M1 with the online-softmax guidance above.
