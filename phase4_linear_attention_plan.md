# Phase 4a: Chunkwise Linear Attention Forward, Plan and Reading

## Context

Phase 3 is complete: the FlashAttention forward kernel is correct across its causal and non-causal sweep. Phase 4a reuses its load-bearing idea, state carried across sequence blocks, but replaces the online-softmax state `(m, l, acc)` with a matrix-valued linear-attention state. The goal is a correct forward-only, chunkwise linear-attention kernel on native RDNA3.

This is deliberately plain linear attention. Do not add a gate, a delta update, or a WY/UT transform here. Those are the new ideas for Phases 4b and 5.

The kernel body and launch wrapper in `src/trkernels/kernels/` are hand-written. The PyTorch oracle, tests, and benchmark scaffold are safe infrastructure work.

## Mathematical contract

Use the following row-vector convention throughout the Phase 4a kernel, oracle, tests, and writeup:

$$
S_t = S_{t-1} + k_t^\top v_t,
\qquad
o_t = q_t S_t.
$$

For $q, k \in \mathbb{R}^{d_k}$ and $v, o \in \mathbb{R}^{d_v}$, the state is $S \in \mathbb{R}^{d_k \times d_v}$. The update includes the current token, so the intra-chunk causal mask is lower triangular including its diagonal.

For a chunk $i$ of $C$ tokens, with its incoming state $S_{[i]}$, write

$$
O_{[i]} = Q_{[i]} S_{[i]} + \left((Q_{[i]}K_{[i]}^\top) \odot L\right)V_{[i]},
\qquad
S_{[i+1]} = S_{[i]} + K_{[i]}^\top V_{[i]},
$$

where $L$ is the $C \times C$ lower-triangular mask. The first term is the inter-chunk state read; the second is the causal intra-chunk contribution. This is the complete Phase 4a decomposition.

The final partial chunk must use masks, not padding as semantic data. It must match the same recurrence for every `T`, including `T % C != 0`.

## Milestones

### M0: Freeze the reference contract

1. Add a naive recurrent PyTorch oracle to `tests/test_linear_attention.py`. Compute the recurrence in fp32, then narrow the output to the input dtype.
2. Use inputs shaped `(B, H, T, d_k)` for Q/K and `(B, H, T, d_v)` for V, matching the FlashAttention project convention.
3. Make `initial_state` and `output_final_state` explicit in the oracle even if the first kernel launch only exposes the zero-state case. This keeps the chunk-boundary state contract visible from the beginning.
4. Establish the test sweep before writing the device kernel:
   - fp16 and bf16;
   - `d_k != d_v`, as well as the square case;
   - `T < C`, `T = C`, multiple chunks, and `T % C != 0`;
   - at least one non-power-of-two `T`;
   - batch and head dimensions greater than one.

Done when the oracle has its own CPU-visible unit checks and the GPU test scaffold is ready to call `linear_attention_chunk_fwd`.

### M1: One chunk, one head, zero initial state

1. Implement the smallest device case: `B=H=1`, one full chunk, `d_k=d_v`.
2. Materialize neither the full $T \times T$ attention matrix nor per-token $S_t$ states in HBM.
3. Compute the masked intra-chunk term and store the output.
4. Check against the recurrent oracle with a short sequence, including the diagonal contribution from the current token.

Done when one full chunk matches the recurrent oracle. Do not optimize tiles or change chunk size at this milestone.

### M2: Carry the matrix state across chunks

1. Compute each chunk's $K_{[i]}^\top V_{[i]}$ update and carry the resulting $d_k \times d_v$ state to the next chunk.
2. Add the inter-chunk state-read term `Q_[i] S_[i]`.
3. Verify sequences of two and then several full chunks against the recurrence.
4. Test a nonzero initial state and compare the final state, if exposed by the public wrapper.

Done when the output and final state match the recurrent oracle across multiple chunks. This is the core Phase 4a milestone.

### M3: Generalize the launch contract and ragged tail

1. Flatten `(B, H)` into the launch grid only after M2 is correct.
2. Support independent `d_k` and `d_v` dimensions.
3. Add the masked final chunk. Test `T=1`, `T<C`, and lengths such as `T=200` or `T=257` with `C=64`.
4. Re-run the full dtype and shape matrix against the fp32 recurrent oracle.

Done when all dense forward cases pass, including non-divisible sequence lengths and `d_k != d_v`.

### M4: Secondary FLA agreement and sanity timing

1. Keep the PyTorch recurrent oracle as the primary truth.
2. Where its public API and convention match, compare a few representative shapes against FLA's recurrent and chunk linear-attention paths. The FLA scout has already established that its forward GDN machinery is usable on gfx1101; this is a cross-check, not a replacement oracle.
3. Run one quick latency sanity benchmark at a representative shape and record the result in `results/notes.txt`. Do not claim a speed result or tune here.

Done when the kernel agrees with the primary oracle, the FLA cross-check does not reveal a convention mismatch, and its latency is in a plausible range.

## RDNA3 constraints

1. Keep `d_k`, `d_v`, and matmul tile dimensions compatible with the 16x16x16 WMMA path where possible.
2. The state is $d_k \times d_v$ fp32, so its register and LDS footprint grows quadratically with head dimension. Start with a conservative chunk size, likely 32 or 64, and simplify before tuning.
3. Do not materialize every recurrent state. Store or carry only chunk-boundary states, exactly as the chunkwise derivation requires.
4. Forward only. FLA's chunk backward compiler failure on gfx1101 is documented and outside this project's scope.
5. Do not add PID swizzling, `tl.multiple_of` hints, or an autotune search here. Those are Phase 6 A/B experiments after correctness is frozen.

## Reading order

1. **Songlin Yang, “DeltaNet Explained, Part II.”** Read the section “Chunkwise Parallel Form for Linear Attention” first. It presents the exact state-checkpoint, inter-chunk, and masked intra-chunk decomposition used in this phase. Stop before the WY section on the first pass. <https://sustcsonglin.github.io/blog/2024/deltanet-2/>
2. **FLA source, locally.** Read `fla/ops/linear_attn/naive.py` first, then `chunk.py`, in the separate `flash-linear-attention` checkout. Read for notation, tensor layout, and the decomposition, not as a kernel to transplant.
3. **GLA paper.** Focus on the hardware-efficient chunkwise linear-attention algorithm and its state/checkpoint notation. Gates are not part of Phase 4a, but this is the best bridge from plain linear attention to the later Gated DeltaNet work. <https://proceedings.mlr.press/v235/yang24ab.html>
4. **NeurIPS DeltaNet paper.** Read its chunkwise-algorithm sections after the plain recurrence is comfortable. It motivates why Phase 4a is the necessary substrate for the WY/UT transform in Phase 4b. <https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Paper-Conference.pdf>
5. **Songlin Yang, “DeltaNet Explained, Part I,” then the remainder of Part II.** These are the recommended runway immediately before Phase 4b, not a reason to add delta logic to this phase. <https://sustcsonglin.github.io/blog/2024/deltanet-1/>

## Verification

1. `pytest tests/test_linear_attention.py -q` passes the recurrent-oracle output sweep on the GPU.
2. The tests compare in fp32 using a relative Frobenius norm. Start with the established project tolerances: `1e-3` for fp16 and `1e-2` for bf16, then tighten only if the empirical error supports it.
3. Record the chosen state orientation and whether outputs are pre-update or post-update. A transpose or off-by-one convention mismatch is the main Phase 4a failure mode.
4. Only after correctness passes, run a quick benchmark. The Phase 6 frozen methodology remains the source of comparable performance numbers.

## Starting point

Read the linear-attention section of Songlin Yang's Part II and FLA's naive reference. Then fix the recurrence, state orientation, and diagonal convention on paper. Scaffold the PyTorch oracle and test matrix before writing M1.
