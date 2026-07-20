# Phase 4a Plan: Chunkwise Causal Linear Attention

## 1. Objective

Implement and understand a forward-only Triton kernel for **chunkwise causal linear attention** on an AMD Radeon RX 7800 XT (`gfx1101`).

The implementation should be developed in two stages:

1. **Single-chunk Triton kernel with a wrapper-level chunk loop**
2. **Persistent multi-chunk Triton kernel with the chunk loop inside the kernel**

The first version isolates and validates the single-chunk state transition. The second version reduces launch overhead and repeated state memory traffic while reusing the same mathematical logic.

This phase should establish the matrix-state recurrence needed for later DeltaNet and Gated DeltaNet kernels without introducing their additional WY/UT or gating machinery yet.

---

## 2. Mathematical Definition

Ignore feature maps for now, or assume they have already been applied to \(Q\) and \(K\).

For token \(t\), causal linear attention is defined by:

\[
S_t = S_{t-1} + k_t^\top v_t
\]

\[
o_t = q_t S_t
\]

Using row-vector conventions:

\[
q_t, k_t \in \mathbb{R}^{1 \times d_k}
\]

\[
v_t, o_t \in \mathbb{R}^{1 \times d_v}
\]

\[
S_t \in \mathbb{R}^{d_k \times d_v}
\]

The rank-one update has shape:

\[
k_t^\top v_t:
(d_k \times 1)(1 \times d_v)
\rightarrow
d_k \times d_v
\]

The current token is included in its own output because the state update occurs before \(o_t\) is evaluated.

---

## 3. Tensor Conventions

Use the following logical shapes:

\[
Q, K \in \mathbb{R}^{B \times H \times N \times d_k}
\]

\[
V, O \in \mathbb{R}^{B \times H \times N \times d_v}
\]

\[
S \in \mathbb{R}^{B \times H \times d_k \times d_v}
\]

For one batch/head pair, token vectors are stacked along rows:

```text
Q or K

                         d_k
                  ───────────────►
                ┌───────────────────┐
token 0         │       q_0         │
token 1         │       q_1         │
token 2         │       q_2         │
                │        ...        │
token N - 1     │      q_{N-1}      │
                └───────────────────┘

                 sequence dimension ↓
```

Likewise:

```text
V or O

                         d_v
                  ───────────────►
                ┌───────────────────┐
token 0         │       v_0         │
token 1         │       v_1         │
                │        ...        │
                └───────────────────┘
```

Store the state logically as:

```text
S[b, h, d_k, d_v]
```

The \(d_v\) dimension should preferably be contiguous because the planned kernel parallelizes over blocks of state/output columns.

### 3.1 Logical and physical layout contract

Keep `[B, H, N, D]` as the canonical logical interface for this kernel and for
the other attention kernels in the repository. There is no reason to rewrite
the kernel mathematics around Qwen's `[B, N, H, D]` convention.

At the Qwen boundary, create a metadata-only view:

```python
q_bhnd = q_bnhd.permute(0, 2, 1, 3)
```

The resulting tensor is normally noncontiguous. The kernel must therefore use
the supplied logical `(batch, head, token, feature)` strides instead of assuming
`stride_n == d`. It must not call `permute(...).contiguous()` in the timed path;
that would insert a full Q/K/V copy.

For output, allocate the physical tensor in Qwen's layout and pass a permuted
view to the kernel:

```python
out_bnhd = torch.empty((B, N, H, d_v), device=q.device, dtype=q.dtype)
out_bhnd = out_bnhd.permute(0, 2, 1, 3)

# Kernel writes through out_bhnd using its real strides.
return out_bnhd
```

This preserves the kernel's `[B,H,N,D]` interface while returning a physically
`[B,N,H,D]` output without a transpose-copy.

For Phase 4a, Q, K, and V presented to the low-level kernel have an aligned head
count `H`. Qwen's unequal projected head counts are handled by the adapter
described in Section 21 before the core transition is called.

---

## 4. Chunkwise Formulation

Split the sequence into chunks of at most \(C\) tokens.

For chunk \(i\):

\[
Q_i, K_i \in \mathbb{R}^{C_i \times d_k}
\]

\[
V_i, O_i \in \mathbb{R}^{C_i \times d_v}
\]

where \(C_i \le C\), particularly for the final partial chunk.

Let \(S_i\) be the state entering chunk \(i\). Then:

\[
O_i
=
Q_i S_i
+
\left[
\operatorname{tril}(Q_i K_i^\top)
\right]V_i
\]

and:

\[
S_{i+1}
=
S_i + K_i^\top V_i
\]

The output has two components:

### Inter-chunk contribution

\[
Q_i S_i
\]

This represents every token before the current chunk, compressed into the entering matrix state.

### Intra-chunk contribution

\[
\left[
\operatorname{tril}(Q_i K_i^\top)
\right]V_i
\]

This represents causal interactions among tokens inside the current chunk.

For a four-token chunk, the causal structure is:

```text
             K0    K1    K2    K3
           ┌─────┬─────┬─────┬─────┐
Q0         │  ✓  │     │     │     │
           ├─────┼─────┼─────┼─────┤
Q1         │  ✓  │  ✓  │     │     │
           ├─────┼─────┼─────┼─────┤
Q2         │  ✓  │  ✓  │  ✓  │     │
           ├─────┼─────┼─────┼─────┤
Q3         │  ✓  │  ✓  │  ✓  │  ✓  │
           └─────┴─────┴─────┴─────┘
```

The diagonal is included.

---

## 5. Core Parallelization Strategy

### 5.1 Why not parallelize over Q row blocks?

In FlashAttention, each query-row block owns independent online-softmax state. Therefore, query rows are a natural grid dimension.

In linear attention, all query rows in a batch/head use the same evolving matrix state:

\[
S_0 \rightarrow S_1 \rightarrow S_2 \rightarrow \cdots
\]

If separate programs owned different Q row blocks, they would either:

- independently recompute the entire state scan, or
- require unsupported inter-program synchronization.

Therefore, Q row blocks should initially be processed sequentially inside each program rather than used as an independent grid axis.

### 5.2 Parallelize over state/output columns

The state columns are independent:

\[
S_{:,j}
\mathrel{+}=
K_i^\top V_{i,:,j}
\]

Likewise, output column \(j\) depends only on state column \(j\) and value column \(j\).

Split the \(d_v\) dimension into blocks of size `BLOCK_SV_COL`:

```text
Full state S

                              d_v
             ┌────────┬────────┬────────┬────────┐
             │   P0   │   P1   │   P2   │   P3   │
             │        │        │        │        │
       d_k   │        │        │        │        │
             │        │        │        │        │
             └────────┴────────┴────────┴────────┘
                 BV       BV       BV       BV
```

Each program owns:

\[
S_{\text{tile}}
\in
\mathbb{R}^{d_k \times BLOCK\_SV\_COL}
\]

and computes the corresponding output columns:

\[
O[:,v_0:v_1]
\]

A conceptual grid is:

\[
\left(
\left\lceil \frac{d_v}{BLOCK\_SV\_COL} \right\rceil,
B \cdot H
\right)
\]

The exact grid-axis ordering may vary, but ownership should remain:

```text
one program = one batch/head + one d_v tile
```

---

## 6. Blocking Within a Chunk

Keep the following quantities separate:

- `CHUNK_SIZE`: mathematical sequence chunk size
- `BLOCK_QO_ROW`: number of Q/output rows processed at once
- `BLOCK_KV_ROW`: number of K/V token rows processed at once
- `BLOCK_SV_COL`: number of state/value/output columns owned by a program

Example:

```text
CHUNK_SIZE  = 64
BLOCK_QO_ROW = 16
BLOCK_KV_ROW = 16
BLOCK_SV_COL = 16
```

One chunk is divided as follows:

```text
Q chunk                            K/V chunk

┌──────────────────┐             ┌──────────────────┐
│ Q block 0        │             │ KV block 0       │
├──────────────────┤             ├──────────────────┤
│ Q block 1        │             │ KV block 1       │
├──────────────────┤             ├──────────────────┤
│ Q block 2        │             │ KV block 2       │
├──────────────────┤             ├──────────────────┤
│ Q block 3        │             │ KV block 3       │
└──────────────────┘             └──────────────────┘
```

Blocking controls live tensor sizes and register pressure. It does not alter the chunkwise mathematics.

---

## 7. Single-Chunk Kernel Contract

The first Triton kernel should implement only one chunk transition:

\[
(Q_i,K_i,V_i,S_i)
\longrightarrow
(O_i,S_{i+1})
\]

Its responsibilities are:

1. Load the incoming state tile.
2. Compute the output for one sequence chunk.
3. Update the state using that chunk.
4. Store the outgoing state tile.

The kernel should accept a chunk length \(C_i \le CHUNK\_SIZE\), since the final chunk may be partial.

The model-facing operation should expose semantics similar to:

```text
chunk_forward(
    q_chunk,
    k_chunk,
    v_chunk,
    state_in,
    valid_chunk_length
) -> output_chunk, state_out
```

This is a conceptual interface, not a required Python signature.

The public operation is **functional**: callers may rely on `state_in` remaining
unchanged and must use the returned `state_out`. The first implementation should
therefore use distinct input and output state buffers. After correctness is
established, an explicitly documented `inplace_state=True` path may alias the
two buffers to remove allocation/ping-pong overhead. In-place operation requires
a separate equivalence test; it must not silently become the default contract.

---

## 8. Single-Chunk Kernel Logic

Each program owns:

```text
one flattened batch/head
one BLOCK_SV_COL-wide output/state tile
```

The program begins with:

```text
load S_i[:, v_start:v_end]
```

### 8.1 Output phase

For each Q row block in the chunk:

\[
Q_b
\in
\mathbb{R}^{BLOCK\_QO\_ROW \times d_k}
\]

Start the output accumulator with the inter-chunk term:

\[
A
=
Q_b S_{\text{tile}}
\]

Shapes:

```text
[BLOCK_QO_ROW, d_k]
            @
[d_k, BLOCK_SV_COL]
            ↓
[BLOCK_QO_ROW, BLOCK_SV_COL]
```

Then loop over K/V row blocks in the same chunk.

For each K/V block:

\[
K_b
\in
\mathbb{R}^{BLOCK\_KV\_ROW \times d_k}
\]

\[
V_b^{tile}
\in
\mathbb{R}^{BLOCK\_KV\_ROW \times BLOCK\_SV\_COL}
\]

Compute:

\[
P_b = Q_b K_b^\top
\]

with shape:

```text
[BLOCK_QO_ROW, d_k]
            @
[d_k, BLOCK_KV_ROW]
            ↓
[BLOCK_QO_ROW, BLOCK_KV_ROW]
```

Apply the causal and validity masks, then accumulate:

\[
A
\mathrel{+}=
P_b V_b^{tile}
\]

with shape:

```text
[BLOCK_QO_ROW, BLOCK_KV_ROW]
            @
[BLOCK_KV_ROW, BLOCK_SV_COL]
            ↓
[BLOCK_QO_ROW, BLOCK_SV_COL]
```

After every K/V block has been processed, store the output block.

### 8.2 State-update phase

Only after every Q row block has computed its output using the original entering state should the state be updated.

Loop over K/V token-row blocks again:

\[
S_{\text{tile}}
\mathrel{+}=
K_b^\top V_b^{tile}
\]

Shapes:

```text
[d_k, BLOCK_KV_ROW]
            @
[BLOCK_KV_ROW, BLOCK_SV_COL]
            ↓
[d_k, BLOCK_SV_COL]
```

K and V are blocked along matching token rows because that is the shared reduction dimension.

V is additionally restricted to the current program's \(d_v\) column tile.

K is **not** blocked by columns to match V's column block. The dimensions play different roles:

```text
K columns  -> rows of S       -> d_k
V columns  -> columns of S    -> d_v
K/V rows   -> reduction axis  -> tokens
```

Finally, write the updated state tile.

---

## 9. Correct Ordering Constraint

Every Q row block in chunk \(i\) must use the same entering state \(S_i\).

Correct order:

```text
enter chunk with S_i
        │
        ├── compute Q block 0 output using S_i
        ├── compute Q block 1 output using S_i
        ├── compute Q block 2 output using S_i
        └── compute all remaining Q blocks using S_i
        │
        ▼
update state with K_i^T V_i
        │
        ▼
leave chunk with S_{i+1}
```

Do not update the state after an early Q block. Otherwise, later Q blocks would see current-chunk information through both the state and the intra-chunk term.

---

## 10. Wrapper-Level Sequence Loop

The first full-sequence implementation should iterate over chunks in the Python wrapper:

```text
S_initial
    │
    ▼
┌───────────────────┐
│ chunk kernel 0    │ ──► O_0
└───────────────────┘
    │ S_1
    ▼
┌───────────────────┐
│ chunk kernel 1    │ ──► O_1
└───────────────────┘
    │ S_2
    ▼
┌───────────────────┐
│ chunk kernel 2    │ ──► O_2
└───────────────────┘
    │
    ▼
S_final
```

The wrapper should:

1. Determine each chunk's sequence range.
2. Launch the single-chunk kernel.
3. Pass the updated state into the next launch.
4. Write each output chunk into the correct section of the output tensor.
5. Return the complete output and final state.

The wrapper must not introduce CPU synchronization between chunks. Launches on the same GPU stream execute in order, so the next chunk can consume the state written by the previous chunk.

### Advantages

- isolates single-chunk mathematics;
- simplifies pointer and masking logic;
- makes nonzero-state tests natural;
- provides a reusable streaming primitive;
- makes later persistent-kernel debugging easier;
- remains mathematically compatible with DeltaNet, Gated DeltaNet, and Qwen integration.

### Costs

- one kernel launch per chunk;
- state loaded and stored for every chunk;
- repeated state global-memory traffic;
- Python dispatch overhead for long sequences;
- potentially many launches across multiple model layers.

This version is intended primarily as the first correct Triton implementation and as an intermediate reference.

---

## 11. Persistent In-Kernel Sequence Loop

After the single-chunk version is correct, implement a second kernel that moves the chunk loop inside Triton.

Conceptually:

```text
load initial state tile once

for every sequence chunk:
    run the already-validated single-chunk transition logic

store final state tile once
```

The persistent version should preserve the same external operation semantics:

\[
(Q,K,V,S_{\text{initial}})
\longrightarrow
(O,S_{\text{final}})
\]

### Advantages

- one kernel launch for the sequence segment;
- state loaded once and stored once;
- lower state-memory traffic;
- lower launch overhead;
- likely more suitable for long prefill sequences and final Qwen integration.

### Costs

- more complex kernel;
- more difficult final-chunk masking;
- longer-lived state;
- greater compiler/control-flow complexity;
- potentially more challenging behavior on `gfx1101`.

The single-chunk wrapper implementation should remain as a debugging and correctness baseline.

---

## 12. Grouped-Chunk Fallback

An optional middle ground is to process a fixed number of chunks per launch:

\[
G = \text{chunks per kernel invocation}
\]

For example:

```text
launch 0: chunks 0-3
launch 1: chunks 4-7
launch 2: chunks 8-11
```

Possible values:

\[
G \in \{1,2,4,8,\text{all chunks}\}
\]

This creates an additional tuning axis between:

- launch overhead;
- state-memory traffic;
- compiler complexity;
- kernel duration.

Do not implement this before the wrapper-loop version is correct. However, it is
the required fallback if the full persistent kernel hits `gfx1101` compiler,
register-pressure, or kernel-duration problems. Time-box the all-chunks
persistent attempt as described in Section 22; a working grouped version is more
valuable than spending an open-ended period forcing `G=all` to compile.

---

## 13. Pointer Strategy for the First Kernel

Use `tl.make_block_ptr` for all regular rectangular Q, K, V, O, and state
accesses in the baseline kernel. This keeps address construction separate from
the causal mathematics while still accepting arbitrary logical strides.

### State

Use a state block pointer with:

```text
parent tensor: [d_k, d_v]
owned tile:    [d_k, BLOCK_SV_COL]
offset:        [0, col_start]
```

The state tile is loaded once and stored once per single-chunk launch.

### Q, K, V, and O

Construct two-dimensional block pointers for the following logical views:

```text
Q[token, key_feature]
K[token, key_feature]
V[token, value_feature]
O[token, value_feature]
```

For the logically transposed K operand, swap the block-pointer `shape`,
`strides`, `offsets`, and `block_shape` so the load is viewed as
`[feature, token]`; do not physically transpose K.

Use `boundary_check` with zero padding for rectangular sequence/feature tails.
The causal mask is not a load-boundary condition and remains an explicit mask on
the computed `QK^T` tile.

Manual pointer arithmetic is the fallback only if:

- the installed Triton version cannot express a required block-pointer view;
- a particular noncontiguous layout fails to lower correctly; or
- a measured manual-pointer variant produces materially better generated code.

Do not mix pointer styles merely as an experiment during the first correctness
pass. Keep a single block-pointer baseline, then compare pointer variants after
the wrapper implementation passes.

---

## 14. Masking Requirements

Treat the following as separate masks.

### 14.1 Causal mask

```text
key_position <= query_position
```

This is applied to the \(QK^\top\) tile.

### 14.2 Query validity

```text
query_position < valid_chunk_length
```

Invalid Q rows must not produce output stores.

### 14.3 Key/value validity

```text
key_position < valid_chunk_length
```

Invalid K/V rows must not contribute to:

- \(QK^\top\);
- intra-chunk output;
- \(K^\top V\);
- final state.

### 14.4 Output/state-column validity

```text
value_column < d_v
```

This is needed when:

\[
d_v \bmod BLOCK\_SV\_COL \ne 0
\]

### 14.5 Block tails

The design should not silently assume:

\[
CHUNK\_SIZE \bmod BLOCK\_QO\_ROW = 0
\]

or:

\[
CHUNK\_SIZE \bmod BLOCK\_KV\_ROW = 0
\]

unless those restrictions are deliberately enforced by assertions in the wrapper.

---

## 15. Dtype Policy

### 15.1 Required baseline contract

The first correct and performance-relevant implementation uses this fixed
contract:

| Quantity | Storage/operand dtype | Accumulation/result dtype |
| --- | --- | --- |
| Q, K, V inputs | BF16 | n/a |
| incoming and outgoing state S | FP32 | FP32 while live |
| `Q @ S` | Q remains BF16; cast the loaded S tile from FP32 to BF16 immediately before `tl.dot` | FP32 |
| `Q @ K^T` | BF16 x BF16 | FP32 temporary `P_fp32` |
| causal/validity masking of P | FP32; invalid entries become `0.0`, not `-inf` | FP32 |
| `P @ V` | explicitly cast masked `P_fp32` to BF16, then BF16 x BF16 | FP32 |
| `K^T @ V` state update | BF16 x BF16 | FP32 |
| output O | cast final FP32 output accumulator to BF16 on store | BF16 |

In pseudocode, the required numerical path is:

```text
S_live_fp32 = load(state_in_fp32)

S_dot_bf16 = cast(S_live_fp32, bf16)
O_inter_fp32 = dot(Q_bf16, S_dot_bf16, out_dtype=fp32)

P_fp32 = dot(Q_bf16, transpose(K_bf16), out_dtype=fp32)
P_fp32 = where(causal_and_valid, P_fp32, 0.0_fp32)
P_bf16 = cast(P_fp32, bf16)
O_intra_fp32 = dot(P_bf16, V_bf16, out_dtype=fp32)

O_fp32 = O_inter_fp32 + O_intra_fp32
store(output_bf16, cast(O_fp32, bf16))

dS_fp32 = dot(transpose(K_bf16), V_bf16, out_dtype=fp32)
S_live_fp32 += dS_fp32
store(state_out_fp32, S_live_fp32)
```

Use an explicitly FP32 zero accumulator, or explicitly request FP32 output,
for every dot product. Do not rely on inferred result dtypes.

The two explicit BF16 conversions—`S_live_fp32 -> S_dot_bf16` and
`P_fp32 -> P_bf16`—are intentional. They keep the three dense products on the
low-precision WMMA path while retaining FP32 state storage and FP32
accumulation. In particular, do not feed FP32 `P` into the second dot in the
baseline: that changes both lowering and the numerical contract.

This baseline matches the Phase 5 target: Qwen3.5-4B uses BF16 model tensors and
declares its recurrent SSM state dtype as FP32. Section 21 records the exact
model configuration. It also matches the key precision boundary used by FLA's
current
[`chunk_delta_h`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py)
path: final state is allocated in FP32, while live state blocks are converted to
the low-precision dot operand dtype when multiplied by low-precision chunk
tensors.

### 15.2 Diagnostic precision variant

If an algebraic or ordering bug needs isolation, use a PyTorch-only FP64
reference on small shapes. This is optional once the equations are validated.
An optional Triton diagnostic may use FP32 operands, but it is not the primary
kernel and is not expected to use the desired RDNA3 WMMA path. These diagnostics
separate algebraic errors from BF16 rounding effects.

### 15.3 Later dtype sweep

Only after the BF16/FP32 baseline passes should the following alternatives be
tested:

1. FP16 Q/K/V/O with FP32 stored state and the analogous FP16 casts before dot;
2. BF16 stored state, to measure the accuracy and memory-traffic tradeoff;
3. FP32 dot operands as a correctness diagnostic, not a performance target.

Do not make all combinations part of the first kernel. The primary acceptance
path is BF16 inputs/output, FP32 stored state, and FP32 accumulators.

### 15.4 Lowering gate

Before expanding the correctness matrix, inspect Triton IR and AMD assembly for
one representative shape (`d_k=d_v=128`, `CHUNK_SIZE=16` or `32`,
`BLOCK_SV_COL=16`). Confirm that all four low-precision matrix products lower
to the intended gfx1101 WMMA path and that unexpected FP32 operand dots have not
appeared.

---

## 16. Known Tradeoffs

### 16.1 Repeated K/V reads

In the straightforward blocked design:

```text
for each Q block:
    scan all K/V blocks

then:
    scan K/V blocks again for the state update
```

This creates redundant K/V memory reads.

It is an intentional first-version tradeoff for:

- simpler logic;
- lower live-tensor pressure;
- easier correctness debugging.

### 16.2 Redundant QK computation across \(d_v\) programs

Each \(d_v\)-tile program independently computes the same \(QK^\top\) tiles, even though \(QK^\top\) does not depend on the output-column tile.

This is the cost of independent state-column ownership and avoiding cross-program reductions.

Do not optimize this before profiling.

### 16.3 Persistent state register pressure

Each program owns:

\[
[d_k, BLOCK\_SV\_COL]
\]

state elements.

This can be expensive on RDNA3, particularly when the live state or accumulators are FP32.

Initial tuning should therefore begin with conservative values such as:

```text
BLOCK_SV_COL = 16
CHUNK_SIZE   = 16 or 32
BLOCK_QO_ROW = 16
BLOCK_KV_ROW = 16
```

These are starting experiments, not fixed final choices.

---

## 17. Later Optimization Experiments

Only after the baseline is correct:

### 17.1 Fuse the state update into the final Q-block K/V scan

Once the last Q block has consumed the old state through \(Q_bS_i\), no later Q block needs \(S_i\).

It may therefore be possible to update the state during that final K/V scan and eliminate the dedicated second scan.

This should be compared against the clean two-pass baseline.

### 17.2 Use one output accumulator

The baseline may hold separate inter- and intra-chunk accumulators for clarity. Later, investigate whether they can share one accumulator without obscuring correctness or harming lowering.

### 17.3 Accumulate directly into the live state

The baseline may use a separate full-size state-update accumulator. Later, test whether direct accumulation into the live state reduces register pressure or changes generated code favorably.

### 17.4 Compare a manual-pointer variant

The baseline uses block pointers. Only after correctness, test manual-pointer
versions of accesses for which there is a concrete compiler or performance
reason, and compare:

- readability;
- compiler output;
- register usage;
- performance.

### 17.5 Tune chunks per launch

Compare wrapper-loop, grouped-chunk, and full persistent versions.

---

## 18. Correctness Reference

Use one required dtype-matched reference and one optional high-precision
diagnostic.

### 18.1 Optional FP64 algebra diagnostic

If the recurrence/chunkwise equations are being changed or an ordering bug is
suspected, run both formulations on small FP64 tensors:

```text
state = initial_state

for t in sequence:
    state = state + outer(k_t, v_t)
    output_t = q_t @ state
```

This isolates algebra, causal masking, and state-update ordering from BF16/FP16
rounding. It is not the kernel acceptance test and is not a Phase 4a completion
requirement once the equations have already been validated.

### 18.2 Required kernel-dtype reference

The Triton acceptance reference must reproduce the Section 15 cast boundaries:

```text
Q, K, V are quantized to BF16 at the interface
S is stored and updated in FP32
S is rounded to BF16 before Q @ S
Q @ K^T accumulates in FP32
masked P is rounded to BF16 before P @ V
K^T @ V accumulates into FP32 state
O is rounded to BF16 only at the final store
```

In PyTorch, emulate a low-precision dot by converting each BF16 operand back to
FP32 for `matmul`, accumulating in FP32, and applying the documented BF16
rounding only at the operand/output boundaries. This is not intended to emulate
every instruction-level WMMA rounding detail; it makes the major precision
boundaries explicit and reproducible.

The Triton implementation must match both:

- the complete output tensor;
- the final state.

The wrapper-level chunk implementation should also satisfy the composition invariant:

```text
processing two chunks in sequence
```

must match:

```text
calling the one-chunk transition twice,
passing the first final state into the second call
```

The persistent kernel must match the wrapper-level Triton version as well as the recurrent PyTorch reference.

### 18.3 Error metric and starting tolerances

Measure output and final-state errors separately using relative Frobenius norm:

\[
e_{rel}(X, X_{ref}) =
\frac{\lVert X-X_{ref}\rVert_F}
{\max(\lVert X_{ref}\rVert_F, \epsilon)}.
\]

Use a small denominator floor such as `epsilon=1e-8` to avoid unstable relative
errors when the reference is nearly zero. Starting tolerances are:

```text
FP16: 1e-3
BF16: 1e-2
```

These are initial acceptance thresholds, not guarantees for every sequence
length. Sweep N and chunk size, record how error grows, and only relax a
tolerance when the growth is explained by the intended reduction/cast order.

Also record maximum absolute error. Relative Frobenius error can average over a
large tensor and hide one badly corrupted output row or state column.

### 18.4 Required invariants

Add the following tests in addition to random reference comparisons:

1. **Chunk-partition invariance:** the same input processed with different chunk
   sizes produces equivalent output and final state within the length-dependent
   tolerance.
2. **State independence from Q:** changing only Q changes O but not the final
   state.
3. **Zero K:** O equals `Q @ S_initial` under the Section 15 dtype contract, and
   the final state equals the initial state.
4. **Zero V:** O again equals `Q @ S_initial`, and the state is unchanged.
5. **Final-state identity:** the final state matches
   `S_initial + K^T @ V` independent of chunk partitioning.
6. **Composition:** two chained transition calls match one wrapper call over the
   concatenated chunks.
7. **In-place equivalence:** if the optional in-place state path is implemented,
   it matches the functional two-buffer path.

Record maximum absolute error and relative Frobenius error as functions of
sequence length. Do not choose a single tolerance from one short sequence and
apply it without validation to all lengths.

---

## 19. Testing Progression

Use a staged test matrix.

### Stage 1: Single token

- \(N=1\)
- zero initial state
- verify self-contribution and final state

### Stage 2: One full chunk

- \(N=CHUNK\_SIZE\)
- one batch/head
- \(d_k=d_v\)
- zero initial state

### Stage 3: Nonzero initial state

This isolates the inter-chunk term \(QS_i\).

### Stage 4: Multiple wrapper-level chunks

Verify state propagation across launches.

### Stage 5: Unequal dimensions

Test:

\[
d_k \ne d_v
\]

This catches assumptions that output/state shapes are square.

### Stage 6: Partial final chunk

Test:

\[
N \bmod CHUNK\_SIZE \ne 0
\]

### Stage 7: Block tails

Test:

\[
CHUNK\_SIZE \bmod BLOCK\_QO\_ROW \ne 0
\]

and:

\[
CHUNK\_SIZE \bmod BLOCK\_KV\_ROW \ne 0
\]

unless these are explicitly unsupported configurations.

### Stage 8: Value-column tail

Test:

\[
d_v \bmod BLOCK\_SV\_COL \ne 0
\]

### Stage 9: Multiple batches and heads

Verify flattened batch/head indexing.

### Stage 10: Noncontiguous tensors

Confirm that explicit stride arguments are honored. Required cases are:

- native `[B, H, N, D]` development tensors;
- a noncontiguous `[B, N, H, D] -> [B, H, N, D]` logical view without making a
  contiguous copy;
- a sliced sequence with a nonzero storage offset.

Generic support for every possible strided view is not a Phase 4a completion
requirement. The required noncontiguous path is the one needed by the Qwen
adapter.

### Stage 11: Dtype sweep

First require the exact Section 15 baseline:

- BF16 Q/K/V and BF16 O;
- FP32 initial/final state;
- FP32 dot and state accumulators;
- explicit BF16 casts of the live state and P before their low-precision dots.

After it passes, test FP16 inputs/output with FP32 state. BF16 state storage and
FP32-operand dots are experiments, not required baseline configurations.

### Stage 12: Persistent kernel equivalence

Compare:

- recurrent PyTorch;
- wrapper-loop Triton;
- persistent-loop Triton.

### Stage 13: Qwen target-shape smoke test

Run at least:

```text
B = 1
H = 32                   # after Q/K head expansion
d_k = 128
d_v = 128
N in {1, 16, 32, 128, 512, 2048}
input/output = BF16
state = FP32
```

Both `[B, H, N, D]` and Qwen-style `[B, N, H, D]` physical layouts must produce
the same result without an inserted contiguous copy in the timed path.

---

## 20. Benchmarking Plan

Phase 4a benchmarking is a **design-selection smoke benchmark**, not the final
autotuning campaign. The frozen, saturation-checked sweep remains in Phase 6.
Here the measurements only need to determine whether the implementation is
viable and which structure should be carried into Phase 4b.

Benchmark the following implementations:

1. Naive recurrent PyTorch reference
2. Wrapper-loop single-chunk Triton
3. Persistent multi-chunk Triton
4. Optional grouped-chunk variant
5. Relevant external baseline if available and functional on native `gfx1101`

Sweep:

- batch size;
- number of heads;
- sequence length;
- \(d_k\);
- \(d_v\);
- chunk size;
- Q-row block size;
- K/V-row block size;
- state/output-column block size;
- the required BF16-input/FP32-state baseline first;
- FP16 input as a secondary comparison;
- alternative state dtype only as an explicitly labeled experiment.

Measure:

- runtime;
- effective throughput;
- launch count;
- register usage;
- occupancy;
- LDS usage;
- generated WMMA instructions;
- correctness error;
- sensitivity to tails.

For the first decision pass, restrict compilation to:

```text
d_k = d_v = 128
CHUNK_SIZE in {16, 32, 64}
BLOCK_QO_ROW in {16, 32}
BLOCK_KV_ROW in {16, 32}
BLOCK_SV_COL = 16 initially
num_warps in {4, 8}
```

Prune any configuration that fails compilation, spills excessively, or is
incorrect before measuring it. Expand `BLOCK_SV_COL` only after the 16-column
state tile is stable.

Important comparison regimes:

```text
short sequence / few chunks
long sequence / many chunks
small state
large state
prefill-like processing
streaming or segmented processing
```

Expected hypothesis:

- wrapper-loop version is easiest to validate and may be reasonable for short or streaming workloads;
- persistent version should become increasingly attractive as the number of chunks grows.

Also measure or estimate the fraction of time attributable to redundant
`QK^T`. Because each value-column program recomputes the same `QK^T`, the work is
repeated `ceil(d_v / BLOCK_SV_COL)` times—eight times for the Qwen target
`d_v=128`, `BLOCK_SV_COL=16`. If this dominates, record a decomposed/shared-P
kernel as a possible later experiment; do not implement it before the baseline
is correct.

---

## 21. Phase 5/6 and Qwen Integration Compatibility

### 21.1 Inspected Qwen3.5-4B target

The target is specifically `Qwen/Qwen3.5-4B`. Its current official
[`config.json`](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)
and the current Transformers
[`Qwen3_5GatedDeltaNet`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
establish the following contract:

| Property | Qwen3.5-4B value |
| --- | --- |
| model activation/weight dtype | BF16 |
| hidden size | 2560 |
| transformer layers | 32 |
| token-mixer pattern | 3 linear-attention layers, then 1 full-attention layer |
| linear/full layer counts | 24 Gated DeltaNet, 8 full attention |
| projected Q/K heads | 16 |
| projected value heads | 32 |
| key head dimension | 128 |
| value head dimension | 128 |
| causal depthwise-convolution width | 4 |
| recurrent state dtype | FP32 (`mamba_ssm_dtype`) |
| dense FFN intermediate size | 9216 |

The model first produces:

```text
Q_projected: [B, N, 16, 128]
K_projected: [B, N, 16, 128]
V_projected: [B, N, 32, 128]
```

Q, K, and V share a depthwise causal convolution of width 4 followed by SiLU.
The implementation then repeats every Q/K head twice:

```text
repeat_factor = num_value_heads / num_key_heads = 32 / 16 = 2

Q_core: [B, N, 32, 128]
K_core: [B, N, 32, 128]
V_core: [B, N, 32, 128]
```

Therefore the low-level linear-attention/Gated-DeltaNet core can retain one
aligned head dimension `H=32`; it should **not** directly implement unequal-head
mapping. The Qwen adapter owns the factor-2 Q/K expansion. Initially use
`repeat_interleave` exactly as the reference does. A stride/broadcast-based
alternative may be optimized later, but must match the repeated reference.

For the Qwen target, the recurrent state entering the core is:

```text
S: [B, 32, 128, 128], dtype=FP32
```

and the core output before gated RMSNorm/output projection is:

```text
O_core: [B, N, 32, 128], dtype=BF16
```

The Gated DeltaNet implementation also:

- L2-normalizes Q and K over the 128-wide key dimension inside the core;
- scales Q by `1 / sqrt(128)`;
- uses `beta` and decay `g` with shape `[B, N, 32]`;
- computes `g` in FP32;
- applies a separate value-side gate `z` and gated RMSNorm after the core.

Those operations belong to Phases 4b/5, not the Phase 4a plain-linear-attention
equations. Phase 4a accepts already prepared Q/K/V and validates the shared
matrix-state skeleton. The adapter boundary must nevertheless preserve the
Qwen shapes, physical `[B, N, H, D]` layout, and BF16-input/FP32-state dtype
contract above.

### 21.2 Secondary Qwen3.5-9B INT8 deployment

Keep BF16 Qwen3.5-4B as the primary Phase 5 correctness target. After the module
swap passes output/perplexity checks there, repeat the integration on
Qwen3.5-9B loaded through Transformers with an INT8 weight backend such as
`BitsAndBytesConfig(load_in_8bit=True)`.

Weight-only/dynamic INT8 linear modules do not change the GDN core contract:

```text
projected Q/K/V and core output: BF16
recurrent state:                 FP32
GDN target shape:                H=32, d_k=d_v=128
```

The additional risks belong to model loading and the quantized linear layers,
not to the Phase 4a recurrence:

- bitsandbytes ROCm support for consumer RDNA is currently a preview path, so
  first run a load-and-one-forward feasibility scout on native `gfx1101`/WSL2;
- INT8 weight storage has scale/outlier and workspace overhead, so do not assume
  exactly one byte of total VRAM per model parameter;
- compare the swapped model against the **same stock INT8 9B model**, not against
  BF16 4B;
- treat INT8 as a memory-enabling path until it is measured; do not assume its
  ROCm matmuls are faster than BF16;
- using bitsandbytes INT8 linears means the Phase 2 W4A16 kernel is not powering
  those model weights, so this is a separate deployment result.

A Q8 GGUF running through llama.cpp is not a Phase 5 integration vehicle because
the PyTorch/Triton module-swap boundary does not exist there. Supporting GGUF
would require a separate llama.cpp backend integration and remains out of scope.

The wrapper-level design is not a dead end.

Later kernels can retain the same state-transition structure:

### DeltaNet

\[
(Q_i,K_i,V_i,\beta_i,S_i)
\rightarrow
(O_i,S_{i+1})
\]

### Gated DeltaNet

\[
(Q_i,K_i,V_i,\beta_i,g_i,S_i)
\rightarrow
(O_i,S_{i+1})
\]

The chunk transition becomes mathematically more complex, but the wrapper can still pass the outgoing state from one chunk into the next.

For Qwen integration, expose a stable model-facing interface:

```text
forward(
    q,
    k,
    v,
    initial_state,
    chunk_size,
    implementation,
    inplace_state=False
) -> output, final_state
```

Possible internal implementations:

```text
reference
wrapper_loop
persistent_loop
```

The Qwen module should not need to change when switching between them.

The core API expects aligned heads. The Qwen module-swap adapter is responsible
for projection/conv outputs, the Q/K factor-2 expansion, and—once added in Phase
5—Q/K normalization, beta, g, and z handling. Keep those model-specific steps
out of the generic Phase 4a kernel.

The final performance-oriented integration will likely prefer the persistent implementation, while the wrapper version remains valuable for:

- debugging;
- correctness comparison;
- segmented or streaming execution;
- isolating regressions in later DeltaNet/Gated DeltaNet work.

---

## 22. Development Milestones

Use gated milestones rather than treating every robustness or profiling item as
a separate phase. Percentages are relative Phase 4a effort budgets, not calendar
deadlines.

### Gate 1: Contract and references — 10 to 15%

Implement and freeze:

- recurrent and chunkwise PyTorch references using the Section 15
  BF16-input/FP32-state numerical contract;
- the relative-Frobenius error helper, denominator floor, separate output/state
  reporting, and starting dtype tolerances from Section 18.3;
- functional state-buffer contract;
- canonical `[B,H,N,D]` kernel semantics plus stride support for the metadata-only
  view produced from Qwen's `[B,N,H,D]` tensors;
- Qwen target facts from Section 21.

Optionally run the small-shape FP64 algebra diagnostic if the equations have not
already been independently validated.

Exit criteria:

- recurrent and chunkwise dtype-matched references agree within the documented
  tolerance policy;
- all Section 18 invariants pass in PyTorch;
- the exact cast boundaries are encoded in tests rather than left implicit.

### Gate 2: Single-chunk Triton kernel — 30 to 35%

Implement:

- one chunk only;
- arbitrary nonzero FP32 incoming state;
- BF16 Q/K/V and BF16 output;
- distinct FP32 state input/output buffers;
- block pointers for Q/K/V/O/S;
- all causal, sequence, feature, and store masks.

Start with:

```text
d_k = d_v = 128
CHUNK_SIZE = 16
BLOCK_QO_ROW = 16
BLOCK_KV_ROW = 16
BLOCK_SV_COL = 16
num_warps = 4
```

Exit criteria:

- `N=1`, one full chunk, and nonzero-state tests pass;
- output and final state match the kernel-dtype reference;
- IR/assembly confirms the four intended low-precision dots lower through the
  gfx1101 WMMA path;
- no unintended FP32-operand dot is present.

Do the lowering check here, not after the entire wrapper and robustness matrix.
Dtype/lowering is part of the kernel design, not a late validation milestone.

### Gate 3: Wrapper sequence and robustness — 25 to 30%

Implement the Python chunk loop without CPU synchronization, then add:

- multiple chunks and partial final chunks;
- unequal `d_k` and `d_v` synthetic cases;
- Q/K/V/output block tails;
- multiple batches and aligned heads;
- Qwen-style `[B,N,H,D]` strides without a contiguous copy;
- chunk-partition, final-state, composition, and zero-input invariants;
- error-versus-sequence-length measurements.

Exit criteria:

- recurrent PyTorch, chunkwise PyTorch, and wrapper Triton agree on output and
  final state;
- the Qwen target-shape smoke matrix in Stage 13 passes;
- the functional state contract is stable enough for Phase 4b.

At this point, **core Phase 4a correctness is complete**. Phase 4b may begin if
the persistent work below encounters an extended compiler issue.

### Gate 4: Persistent or grouped multi-chunk kernel — 15 to 20%

First attempt the full persistent kernel by moving only the already-validated
chunk loop inside Triton. Test `CHUNK_SIZE` 16 and 32 before 64.

Stop forcing the all-chunks version and switch to grouped chunks if either of
the following remains unresolved after roughly two focused implementation/debug
sessions:

- native gfx1101 compilation or stack-frame failure;
- severe spilling/register pressure that makes it consistently slower than the
  wrapper beyond launch-noise-sized differences.

For the fallback, implement the smallest useful progression:

```text
G = 2, then G = 4, then G = 8 only if it continues to help
```

Exit criteria:

- either full persistent or at least one grouped configuration matches the
  wrapper implementation;
- nonzero initial state and partial final chunk both pass;
- the compiler outcome and resource-pressure limitation are documented.

The wrapper implementation remains the permanent debugging oracle regardless
of which multi-chunk design wins.

### Gate 5: Handoff characterization — 10 to 15%

Run only enough benchmarking to answer:

- where wrapper launch/state-I/O overhead becomes visible;
- whether persistent/grouped execution improves that regime;
- whether redundant `QK^T` recomputation dominates;
- which chunk/block configuration is safe to carry into DeltaNet.

Do not run a broad autotuning campaign here. Full occupancy analysis,
saturation-checked benchmarking, and final tuning belong to Phase 6.

### Phase 4a completion criteria

Phase 4a is complete when:

- recurrent and chunkwise dtype-matched references agree under the documented
  relative-Frobenius tolerance policy;
- the BF16-input/BF16-output/FP32-state Triton path matches the documented
  kernel-dtype reference;
- wrapper Triton is robust to all required tails, nonzero state, chunk
  partitioning, batches/heads, and Qwen-required strides;
- one persistent or grouped multi-chunk path has been attempted and its outcome
  characterized;
- generated code has been inspected on native `gfx1101`;
- Qwen3.5-4B target shapes and the 16-to-32 head expansion are recorded and
  tested at the adapter boundary;
- the state-transition interface is ready to extend into DeltaNet.

The all-chunks persistent kernel is a desired result, but it is not allowed to
block the entire project if the native gfx1101 compiler or register budget makes
the grouped design the more defensible outcome.
