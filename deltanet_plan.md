# Gated DeltaNet Kernel Project — Plan

*Working plan for hand-writing (Gated) DeltaNet kernels on RDNA3, integrating them into a local Qwen3.5 model, and beating decode tok/s. Last updated: 2026-08-04.*

*Notation convention: **row vectors**, matching the implementation (PyTorch/FLA, row-major). Tokens are rows; state $S \in \mathbb{R}^{d_k \times d_v}$; you read memory by left-multiplying with a row vector, $o_t = q_t S_t$.*

---

## 0. The setup

- **Hardware:** consumer AMD RDNA3 GPU (architecture code `gfx11`), **16 GB VRAM**.
- **Software:** FLA (`flash-linear-attention`) v0.5.2, Triton, ROCm.
- **Target model (primary):** Qwen3.5-4B in bf16. Dense (not MoE), ~8 GB of weights, fits on the 16 GB card with headroom for activations + KV cache.
- **Target model (stretch):** Qwen3.5-9B in int8.
- **Goal hierarchy (your words):**
  1. A challenging, educational project — depth matters.
  2. Performance good enough to put on a resume / show to labs.
  3. Concrete target: beat decode tok/s vs. Hugging Face and llama.cpp (you run both locally).

The rest of this doc is organized so that these three goals are pursued in a way that **compounds** rather than competing.

---

## 1. The one mental model that makes everything cohere

There are two runtime regimes, and they run **two different kernels**:

- **Decode** (generate one token at a time) → the **recurrent** kernel. You keep a state matrix $S$ per head; each new token decays the state, applies the delta correction, writes the new key/value, and reads out the query. Constant work per token. **This kernel determines decode tok/s — your actual goal.**
- **Prefill** (ingest the whole prompt at once) → the **chunkwise** kernel. This is the complex one with the matrix inverse. It exists purely to expose parallelism over the prompt.

**Three consequences that dissolve the "hand-write vs. open a PR" fork:**

1. **To win a decode-tok/s benchmark you do not need the chunkwise kernel.** You need *a* prefill to build the initial state, but that can be the trivial "loop the recurrent update over the prompt" version — slower, but numerically identical. Decode tok/s is measured on the generation phase, so a naive prefill doesn't hurt the number. The chunkwise kernel is a **parallel learning track**, not a blocker for the headline number.

2. **"Beat HF decode" ≈ "beat FLA's `fused_recurrent_gated_delta_rule` on RDNA3."** In Hugging Face, the Qwen GDN decode path *is* that FLA kernel. FLA ships per-GPU tuned configs under `fla/configs/{GPU}/` with a fallback to generic Triton autotuning when there's no match — so on RDNA3 it is almost certainly running on defaults never tuned for `gfx11`. **That gap is your win, and closing it is the FLA PR.** The decode victory and the upstream contribution are nearly the same work.

3. **The previous "hand-writing is infeasible" comment was scoped to exactly one sub-goal:** hand-writing a from-scratch chunkwise kernel that *out-throughputs FLA's optimized one*. That's a losing race. It says nothing about (a) writing correct educational kernels, (b) beating an *untuned* RDNA3 decode path, or (c) improving FLA's RDNA3 configs — all feasible, all reinforcing.

---

## 2. Target-model facts (Qwen3.5-4B / 9B)

Confirmed from public sources; **verify the exact numbers against the model's `config.json` before coding** (head counts especially).

- **Family:** Qwen3.5 "Small" series is dense — 0.8B, 2B, 4B, 9B. All share the same architecture.
- **Hybrid layout:** ~3:1 ratio — **75% Gated DeltaNet (linear attention) layers, 25% full softmax-attention layers.** → *Your Flash Attention kernel is a required component of the same model, not a throwaway warmup.*
- **Head dims (per search; confirm in config):** `head_dim` $= 128$; key/query heads $= 16$, value heads $= 32$. The value side is wider — likely GQA-style sharing where each key head feeds two value heads. This sets your per-head state shape $S \in \mathbb{R}^{d_k \times d_v}$, so pin it down first.
- **Short causal conv:** `linear_conv_kernel_dim = 4`. GDN (like Mamba2) applies a **short depthwise causal 1-D convolution** (width 4) to $Q/K/V$ *before* the recurrence. **This is an extra kernel component you must implement for correctness** — cheap, but easy to forget.
- **Context / misc:** 262K native context; multi-token prediction (MTP) for faster inference (relevant to benchmarking — see Phase 0); natively multimodal, but you'll target the text LM path.
- **Fit (16 GB card):** 4B bf16 is ~8 GB of weights → fits with ~8 GB left for activations, the 25%-of-layers attention KV cache, and the (small, constant-size) GDN state. 9B in int8 is ~9 GB → also fits (you already run it). Note 9B in *bf16* (~18 GB) does **not** fit — the 9B path must be int8. → **End-to-end decode tok/s is realistic on your hardware**, and because the model is dense, the GDN kernel meaningfully moves the end-to-end number (no MoE routing to dominate it). Because linear-attention layers keep memory flat, your usable decode context is limited mainly by the 25% attention layers' KV cache — a live illustration of why the hybrid exists.
- **9B int8 (stretch):** int8 pulls in dequantization inside the kernels and makes the "multiplication-only inverse approximation for quantized GDN" line of work directly relevant (see References). This is also your like-for-like target vs. llama.cpp, which you already run at int8 9B.

---

## 3. The math, briefly

**Convention (matches the implementation).** Tokens are **rows**. For token $t$: query and key $q_t, k_t \in \mathbb{R}^{1 \times d_k}$, value $v_t \in \mathbb{R}^{1 \times d_v}$. Stacked over a chunk of length $C$: $Q, K \in \mathbb{R}^{C \times d_k}$ and $V \in \mathbb{R}^{C \times d_v}$. State $S \in \mathbb{R}^{d_k \times d_v}$. You **read** memory by left-multiplying with a row vector, and you **write** with an outer product $k_t^\top v_t$. This is the PyTorch/FLA row-major layout.

**Vanilla linear attention** memory is a running sum of key–value outer products:

$$
S_t = S_{t-1} + k_t^\top v_t, \qquad o_t = q_t S_t .
$$

That is a prefix-sum → parallelizes trivially (this is why your "naive linear attention" warmup was easy).

**The delta rule** fixes linear attention's interference problem (similar keys pile up and can't be corrected). Before writing, it reads what memory currently predicts for this key, $\hat{v}_t = k_t S_{t-1}$, computes the error $v_t - k_t S_{t-1}$, and writes the scaled correction $\beta_t\, k_t^\top (v_t - k_t S_{t-1})$. Collecting terms:

$$
S_t = \big(I - \beta_t\, k_t^\top k_t\big)\, S_{t-1} + \beta_t\, k_t^\top v_t .
$$

The $\big(I - \beta_t\, k_t^\top k_t\big)$ factor is the "erase the old association" step. It multiplies the running state by a **data-dependent matrix**, which is what breaks the easy parallelization.

**Gated DeltaNet = DeltaNet + a scalar decay gate** $\alpha_t \in (0,1)$ that shrinks *all* of old memory each step (global forgetting, like Mamba2), on top of delta's targeted correction:

$$
S_t = \alpha_t \big(I - \beta_t\, k_t^\top k_t\big)\, S_{t-1} + \beta_t\, k_t^\top v_t .
$$

The gate decays the *transition* of old state; the fresh write $\beta_t\, k_t^\top v_t$ is not decayed. Implement DeltaNet first, then add $\alpha$ — it's an incremental change.

**Chunkwise form and the inverse.** Within a chunk, define the strictly lower-triangular matrix (zeros on and above the diagonal → causality) and its inverse:

$$
A = \operatorname{tril}\!\big(\operatorname{diag}(\beta)\, K K^\top,\ -1\big), \qquad A_{tj} = \beta_t\,(k_t \cdot k_j)\ \text{ for } j < t, \qquad T = (I + A)^{-1} .
$$

Now form the two $S_0$-**independent** factors — these are exactly the `w` and `u` tensors in FLA and in the DeltaNet blog:

$$
W = T\, \operatorname{diag}(\beta)\, K \in \mathbb{R}^{C \times d_k}, \qquad U = T\, \operatorname{diag}(\beta)\, V \in \mathbb{R}^{C \times d_v} .
$$

Neither depends on the incoming state $S_0$, so **every chunk computes its own $W, U$ in parallel**. The state enters afterward through a cheap sequential scan over chunks: the values actually written are $U' = U - W S_0$, and from them (verified numerically to ~1e-16 against the token-by-token recurrence):

$$
S_{\text{new}} = S_0 + K^\top U', \qquad O = Q S_0 + \operatorname{tril}\!\big(Q K^\top,\ 0\big)\, U' .
$$

**Where the $-\,W S_0$ term comes from (reviewer's question).** The blog's $U = T\,\operatorname{diag}(\beta)\,V$ targets the raw values $V$, so it only cancels the *intra-chunk* interference. But the true target for token $t$ is $v_t - k_t S_0$ — the delta rule must also correct for what the *incoming* state already predicts for each key. Carrying that extra $-\,k_t S_0$ through the same solve contributes $-\,T\,\operatorname{diag}(\beta)\,K\,S_0 = -\,W S_0$, so the fully-corrected value is

$$
U' = U - W S_0 = T\,\operatorname{diag}(\beta)\,\big(V - K S_0\big) .
$$

The blog's $W/U$ split and this single folded formula are algebraically identical; the split is what FLA uses because $W$ and $U$ parallelize across all chunks while only the tiny $-\,W S_0$ correction is sequential. (When $S_0 = 0$ — the first chunk — the two coincide, which is the case the blog usually shows first.)

Because $A$ is strictly lower-triangular it is **nilpotent** ($A^{C} = 0$), so $I + A$ is always invertible and $(I+A)^{-1} = I - A + A^2 - \cdots \pm A^{C-1}$ is a finite series. Net effect: the sequential recurrence becomes **one matmul to build $A$, one triangular solve/inverse, a few matmuls** — all GPU-friendly.

Gating (GDN) decorates $A$, $W$, $U$, and the output with cumulative-decay factors $\gamma_t = \prod_{i \le t}\alpha_i$ (same idea as GLA/Mamba2); build the ungated version first.

*Note: the output uses $\operatorname{tril}$ **including** the diagonal because token $t$ reads the state after its own write ($o_t = q_t S_t$); if your reference instead reads pre-write ($o_t = q_t S_{t-1}$), use strict lower ($-1$). The inclusive form is the one verified above.*

---

## 4. Design decisions (your open questions, resolved)

### 4a. How to compute $(I + A)^{-1}$

You never need the explicit inverse — you need it *applied* to two right-hand sides, $\operatorname{diag}(\beta)K$ (giving $W$) and $\operatorname{diag}(\beta)V$ (giving $U$). Stack them and solve once against $\operatorname{diag}(\beta)\,[\,K \mid V\,]$.

- **Forward substitution (start here):** solve $(I + A)\, X = B$ row by row — $X_i = B_i - \sum_{j<i} A_{ij}\, X_j$. Simple, numerically clean, no explicit inverse. Cost: **sequential along the chunk** ($C$ dependent steps), fine when $C$ is small (16–64) and you have many chunks × heads × batch running in parallel.
- **Blocked / recursive inverse (later, if needed):** split $I + A$ into $2\times2$ blocks of size $C/2$; the unit-lower-triangular inverse has a closed form (invert the two diagonal blocks recursively, one matmul for the off-diagonal block). Drops sequential depth from $C$ to $\log_2 C$ and turns most work into matmuls.
- **Decision:** substitution first for correctness; switch to blocked only if profiling shows the solve is a bottleneck at large $C$.

### 4b. Fusion, and what FLA actually does

- **"Fusion"** = doing several logical steps in one kernel launch, keeping intermediates in fast on-chip memory instead of writing them to VRAM and reading them back.
- **Trade-off:** fusing saves VRAM round-trips and launch overhead, but holds more data live → more registers (VGPR) and scratchpad (LDS) → fewer wavefronts fit → lower **occupancy** → can *hurt* if it spills. (Glossary in §6.)
- **What FLA does:** it does **not** write one mega-fused chunkwise kernel. It **stages** the chunkwise path into a handful of kernels (triangular-solve / WY-prep, a separate state kernel `chunk_gated_delta_rule_fwd_h`, an output kernel) precisely because full fusion would blow the register/LDS budget. It reserves aggressive fusion for the **recurrent decode** path (`fused_recurrent_*`), where per-step work is tiny and fusion is a clear win.
- **Decision:** **stage the chunkwise path, fuse the recurrent path.** Mirror FLA's kernel boundaries. Read `fla/ops/gated_delta_rule/chunk.py` — it's the single most useful file for this project.

### 4c. RDNA3 reality

- **Forward works on `gfx11`; backward does not.** You're doing inference, so forward-only is your lane. (Don't plan to train on this card. Fixing `gfx11` backward is a possible larger contribution later.)
- **Is the fused pipeline "supported"?** Reframe to "what runs, and how fast" — an empirical question answered by running FLA's own tests/benchmarks on your card. Three things decide it:
  - Does Triton emit **WMMA** for your matmuls (RDNA3's matrix instruction)? If not, matmuls run on the slower vector path.
  - Do FLA's autotune configs contain valid RDNA3 entries? (Likely not → your PR.)
  - Does **`num_stages`** behave? NVIDIA-tuned high values are often counterproductive on RDNA3 — a prime silent perf leak and a likely PR fix.

---

## 5. The roadmap

Each phase has an **exit criterion** so nothing is left half-finished, and each feeds the next.

### Phase 0 — Lock the benchmark and baselines
- **Primary (rigorous) claim = op-level:** your kernel vs. FLA's `fused_recurrent_gated_delta_rule` (decode) and `chunk_gated_delta_rule` (prefill), at Qwen3.5-4B's exact head dims, on your card, fixed shapes. Same framework (Triton/ROCm), so this isolates *your kernel* from everything else.
- **System baseline #1 — HF, bf16 4B:** fits your 16 GB card and is dense, so end-to-end decode tok/s vs. stock HF (which runs FLA under the hood) is a legitimate target. Same-framework, like-for-like.
- **System baseline #2 — llama.cpp, int8 9B:** you already run this on WSL, so it's your most concrete "real user experience" number. Caveat: it's a *different stack* (GGML/GGUF kernels, int8, different GPU backend), so beating it is a **systems** claim, not a kernel-isolated one. To make it apples-to-apples, compare your kernels on the *same* int8 9B model (the Phase-4 int8 path) — not bf16 4B against int8 9B.
- Keep each comparison honest: same model, same precision, same batch, MTP on/off consistent on both sides.
- **Exit:** a harness reporting tok/s (and numeric parity) for FLA's kernels at Qwen3.5 dims on your card, plus recorded HF and llama.cpp end-to-end baselines you're aiming to beat.

### Phase 1 — Recurrent decode kernel (DeltaNet → GDN)
- Build the single-step update + readout. **Include the width-4 causal conv** on $Q/K/V$. Correctness first against a slow, obviously-correct pure-PyTorch reference; then optimize. Add the $\alpha$ gate last.
- **Exit:** matches reference within fp tolerance; at or near FLA's `fused_recurrent` at Qwen3.5-4B dims. **This kernel owns your headline number.**

### Phase 2 — Prefill
- **2a (unblocks end-to-end):** recurrent prefill — loop the Phase-1 update over the prompt. Correct, simple, enough to run the model.
- **2b (the challenge):** chunkwise prefill — (i) DeltaNet chunkwise with substitution inverse, correctness first; (ii) swap to blocked inverse only if profiling demands; (iii) add $\alpha$ for full GDN. Stage the kernels, mirroring FLA.
- **Exit:** 2a runs end-to-end correctly; 2b matches 2a numerically and beats FLA's `chunk` on prefill throughput.

### Phase 3 — Integrate and measure
- Swap kernels into the HF model: **GDN kernels into the 75% linear layers, your Flash Attention forward into the 25% full-attention layers.** Verify end-to-end numerics (logits / perplexity match stock within tolerance) *before* trusting any speed number.
- **Exit:** your op-level number, plus end-to-end decode tok/s on Qwen3.5-4B.

### Phase 4 — Autotune and upstream
- Autotune everything, **including the Flash Attention forward you deferred** — this is the right moment.
- Systematize the RDNA3 configs you discovered (block sizes, wave32 vs wave64, `num_stages`) into a PR adding `fla/configs/gfx11.../` entries and/or fixing defaults. Writing and profiling your own kernels is how you *earn* the knowledge that makes this PR good — which is why the two tracks were never really a fork.
- **Exit:** tuned repo + submitted PR. Optional stretch: `gfx11` backward support.

---

## 6. Glossary (no unexplained jargon)

- **Recurrent form:** process tokens one at a time, carrying a state matrix $S$. Used for decode.
- **Chunkwise form:** process a block of tokens at once using matmuls + the triangular inverse. Used for prefill/training.
- **Prefix-sum:** a running cumulative sum; trivially parallelizable. Vanilla linear attention is one; delta is not.
- **Row-vector convention:** tokens stored as rows; read memory via $o_t = q_t S_t$; write via the outer product $k_t^\top v_t$. Matches PyTorch/FLA row-major layout (the alternative, column vectors, transposes every equation).
- **WY representation:** the numerical-linear-algebra trick of writing a product of rank-1 updates compactly via a triangular matrix and its inverse. The heart of the chunkwise algorithm.
- **Nilpotent matrix:** a matrix $A$ with $A^k = 0$ for some $k$. Here it guarantees $(I + A)^{-1} = I - A + A^2 - \cdots$ is a finite series and always exists.
- **Forward substitution:** solving a triangular system $(I + A)\, X = B$ row by row without forming the explicit inverse.
- **VGPR (Vector General-Purpose Registers):** per-lane private registers — fastest storage, scarce.
- **LDS (Local Data Share):** on-chip scratchpad shared by a workgroup (= NVIDIA "shared memory"); fast, ~64 KB/workgroup on RDNA3.
- **Global memory:** the GPU's main VRAM — high capacity, high latency.
- **Occupancy:** how many wavefronts are resident at once. High occupancy hides memory latency; capped by VGPR/LDS use.
- **Wavefront (wave32 / wave64):** AMD's lock-step lane group of 32 or 64 lanes (= NVIDIA "warp"). Triton's `num_warps` maps onto this.
- **WMMA (Wave Matrix Multiply-Accumulate):** RDNA3's matrix-multiply instruction — the consumer-GPU analog of NVIDIA Tensor Cores / CDNA's MFMA.
- **MFMA (Matrix Fused Multiply-Add):** the matrix instruction on AMD's *data-center* CDNA GPUs (not what you have; contrast to WMMA).
- **`num_stages`:** a Triton autotune knob for software pipelining (how many loop iterations to prefetch/overlap). Behaves differently on RDNA3 than NVIDIA — a common misfire.

---

## 7. Open decisions / next up

- **How much to invest in Phase 2b (chunkwise).** It's the deepest learning and the strongest "I can build hard kernels" signal, but it's off the critical path to the decode number. You can get the number first (0 → 1 → 3) and keep 2b as the flagship engineering story.
- **Confirm the exact head config** (key/value head counts, state shape $d_k \times d_v$) from `config.json` before writing Phase 1.
- **Next working session:** dive into implementation — start with Phase 1 (recurrent decode kernel + PyTorch reference), or walk `fla/ops/gated_delta_rule/chunk.py` line by line first.

---

## References

- Qwen3.5 architecture overview — https://huggingface.co/blog/mlabonne/qwen35
- Qwen3-Next hybrid architecture (vLLM) — https://vllm.ai/blog/2025-09-11-qwen3-next
- Qwen/Qwen3.5-4B model card — https://huggingface.co/Qwen/Qwen3.5-4B
- Qwen/Qwen3.5-9B model card — https://huggingface.co/Qwen/Qwen3.5-9B
- FLA `gated_delta_rule/chunk.py` — https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py
- FLA config / env system (`ENVs.md`) — https://github.com/fla-org/flash-linear-attention/blob/main/ENVs.md
- Multiplication-only inverse approximation for quantized GDN (relevant to int8 9B) — https://arxiv.org/pdf/2606.06034
