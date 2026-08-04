# `tl.trans` vs. transposed-pointer load on gfx1101

Hardware: RX 7800 XT (gfx1101, wave32, WMMA). torch 2.9.1+rocm7.2.1,
triton 3.5.1+rocm7.2.1. fp16 inputs, fp32 accumulate.

Reproduce:

```
python scripts/bench_transpose.py           # timings, all three cases
python scripts/bench_transpose_analysis.py  # IR + AMDGCN instruction mix
python scripts/bench_transpose_spill.py     # flash attention spill vs. block size
python scripts/bench_transpose_computed.py  # WU shape, scale folded into an operand
python scripts/bench_transpose_hoist.py     # WU shape, scale hoisted to the accumulator
python scripts/bench_transpose_ordering.py  # statement-order probe; block ptr vs. raw
```

Strategies compared, all producing the `(d, BLOCK)` operand for `tl.dot`:

- `trans`: `tl.load` the tile row-major as `(BLOCK, d)`, then `tl.trans`.
- `ptr_T`: `tl.make_block_ptr` with shape/strides/order axes swapped, load
  `(d, BLOCK)` directly.
- `pre_T`: K physically stored `(d, N)` in HBM, so the `(d, BLOCK)` load is
  contiguous. Not drop-in; included to separate "the strided load is slow" from
  "`tl.trans` is slow".
- `raw_T`: transposed load via raw index arithmetic instead of `make_block_ptr`.

## 1. Headline

Neither transpose strategy is intrinsically faster. In the isolated `Q @ K^T`
loop they emit an **identical** instruction mix: same 24 `global_load_b128`,
same 24 `ds_store_b128`, same 96 `ds_load_b128`, same 64
`v_wmma_f32_16x16x16_f16`. The only thing that differs is register allocation,
and therefore spills.

Recommendations, in descending order of how much they actually matter:

1. **Use `make_block_ptr`, not raw index arithmetic.** This is the largest
   effect in the whole study, up to 1.56x, and it is orthogonal to the transpose
   question. See section 6.
2. **Check `n_spills` before attributing a difference to anything else.** Any
   config with nonzero spills on RDNA3 wave32 dominates every other effect here.
3. **Never pre-transpose K in HBM.** It is 26 to 35 percent slower. See 2.1.
4. Between `trans` and `ptr_T`, mildly prefer `ptr_T`. It is typically 0 to 9
   percent ahead and allocates fewer VGPRs, but the margin is small and
   config-dependent enough that it should not drive a design.

## 2. Case 1, `Q @ K^T` isolated (flash-attention inner loop)

`BH=32`, `BLOCK_r = BLOCK_c = BLOCK`. Speedup relative to `trans`.

| config | trans ms | ptr_T ms | pre_T ms | ptr_T | pre_T |
|---|---|---|---|---|---|
| N=1024 d=64 BLOCK=32 | 0.1004 | 0.0993 | 0.1512 | 1.01x | 0.66x |
| N=1024 d=128 BLOCK=32 | 0.1830 | 0.1675 | 0.2804 | 1.09x | 0.65x |
| N=2048 d=64 BLOCK=64 | 0.2995 | 0.2961 | 0.3189 | 1.01x | 0.94x |
| N=2048 d=128 BLOCK=64 | 0.6057 | 0.5410 | 0.7191 | 1.12x | 0.84x |
| N=4096 d=64 BLOCK=64 | 1.1828 | 1.0957 | 1.1108 | 1.08x | 1.06x |
| N=4096 d=128 BLOCK=64 | 2.4516 | 2.1670 | 2.4490 | 1.13x | 1.00x |

`ptr_T` is 1.01x to 1.14x across the sweep. The whole margin is three spill
slots:

```
N=2048 d=128 BLOCK=64      trans     ptr_T     pre_T
global_load_b128              24        24        24
ds_store_b128                 24        24        24
ds_load_b128                  96        96        32
ds_load_u16                    0         0       256
ds_load_u16_d16_hi             0         0       256
v_wmma_f32_16x16x16_f16       64        64        64
scratch_load_b32               2         0         0
scratch_store_b32              2         0         0
n_regs                       256       240       220
n_spills                       3         0         0
```

At `d=64` the kernel has register headroom (166 vs. 165 VGPR, zero spills both)
and the two are indistinguishable.

### 2.1 Why `pre_T` loses

Pre-transposing K in memory does not remove work, it moves it somewhere worse.
With K stored `(d, N)`, the tile staged into LDS has the reduction dimension
contiguous, and reading the WMMA operand back out degrades from 32 wide
`ds_load_b128` to 256 `ds_load_u16` plus 256 `ds_load_u16_d16_hi`, i.e. 16-bit
scattered LDS reads. The `global_load` count is unchanged; only the LDS read
width collapses. This is the RDNA3-specific trap: the layout that looks better
for global memory is the one that defeats the LDS to WMMA operand path.

## 3. Case 2, `A = K @ K^T` per chunk (DeltaNet WU, unscaled)

`BH=64`. This is the shape where `ptr_T` looks like it should lose, because the
same tile is both operands and the transposed pointer implies a second load.

| config | trans ms | ptr_T ms | raw_T ms | ptr_T | raw_T |
|---|---|---|---|---|---|
| N=2048 d_k=64 CHUNK=64 | 0.1230 | 0.1190 | 0.1229 | 1.03x | 1.00x |
| N=2048 d_k=128 CHUNK=32 | 0.1845 | 0.1763 | 0.1755 | 1.05x | 1.05x |
| N=2048 d_k=128 CHUNK=64 | 0.1948 | 0.1790 | 0.2131 | 1.09x | 0.91x |
| N=4096 d_k=128 CHUNK=64 | 0.3216 | 0.3004 | 0.3373 | 1.07x | 0.95x |
| N=4096 d_k=128 CHUNK=128 | 0.4244 | 0.4504 | 0.6853 | 0.94x | 0.62x |

The feared second load does not materialize. With both loads reading identical
bytes, the compiler CSEs them: `global_load_b128` is 8 for all three variants at
`CHUNK=64`, and the LDS staging traffic is identical too.

`CHUNK=128` is past the spill cliff for every variant (129 to 137 spill slots,
253 VGPR); the ordering there is allocator noise. The `raw_T` collapse at
`CHUNK=128` is not about transposes at all, it is the block-pointer effect in
section 6.

## 4. Case 2b, WU with a scaled operand, and a correction

**Correction to the first version of this document.** It reported that
`(beta * K) @ tl.trans(K)` costs 256 VGPR and 33 spills, and called that the
sharpest result in the study. That number is real but it is **not a property of
`tl.trans`**. It is a property of statement order in the test kernel.

`scripts/bench_transpose_ordering.py` probe A holds the expression fixed and
moves only the `beta` load:

| config | beta after k: regs / spills | beta before k: regs / spills | after ms | before ms |
|---|---|---|---|---|
| N=2048 d_k=128 C=64 | 256 / 34 | 175 / 0 | 0.1972 | 0.1949 |
| N=4096 d_k=128 C=64 | 256 / 34 | 175 / 0 | 0.3201 | 0.3109 |
| N=2048 d_k=128 C=32 | 147 / 0 | 94 / 0 | 0.1657 | 0.1732 |
| N=2048 d_k=64 C=64 | 162 / 0 | 110 / 0 | 0.1206 | 0.1257 |
| N=4096 d_k=64 C=128 | 256 / 120 | 256 / 25 | 0.3765 | 0.2984 |

Loading `beta` first drops 34 spills to 0 with no change to the math. Hoisting
an independent scalar load above the tile load shortens the live range of the
tile, and on a 256-VGPR wave32 budget that is the difference between spilling
and not. At `d_k=128, C=64` it barely shows in wall clock (0.1972 vs. 0.1949);
at `d_k=64, C=128` it is worth 26 percent.

The general lesson stands even though the specific attribution was wrong: on
RDNA3 the binding constraint is VGPR liveness, and it is sensitive to things
that look semantically irrelevant. Read `n_spills`, do not reason about it.

## 5. Q1: hoisting the scale out of the dot

Since `diag(beta) @ (K @ K^T) == (diag(beta) @ K) @ K^T`, the scale can be
applied to the fp32 accumulator instead of an fp16 operand:

```
pre_*   kb = (k * beta).to(k.dtype);  dot(kb, K^T)      scale an operand
post_*  dot(k, K^T) * beta                              scale the accumulator
```

This is the better formulation, for two independent reasons.

**It restores the CSE.** With the scale hoisted, both dot operands are the same
freshly-loaded tile again, so the duplicate load in the `ptr_T` form is
eliminated. Instruction mix at `BH=64 N=2048 d_k=128 CHUNK=64`:

```
                        pre_trans    pre_ptrT   post_trans   post_ptrT
global_load_b128                8          16            8           8
global_load_d16_hi_b16          4           4            0           0
global_load_u16                 4           4            2           2
ds_store_b128                  17          17           16          16
ds_load_b128                   64          64           64          64
v_wmma_f32_16x16x16_f16        32          32           32          32
s_barrier                       7           5            5           3
n_regs                        175         197          203         201
n_spills                        0           0            0           0
```

`pre_ptrT` issues 16 `global_load_b128`; `post_ptrT` issues 8. The `d16_hi_b16`
and extra `u16` loads for `beta` also disappear, and barrier count drops from 7
to 3.

**It is more accurate.** `pre_*` rounds `beta * K` to fp16 before the WMMA;
`post_*` scales the fp32 accumulator. Measured against an fp64 oracle, relative
error is consistently about 1.5x lower for the hoisted form (2.5e-4 to 3.3e-4
vs. 3.5e-4 to 5.1e-4 across the sweep).

Timings, `BH=64`, ms:

| config | pre_trans | pre_ptrT | post_trans | post_ptrT |
|---|---|---|---|---|
| N=2048 d_k=128 C=32 | 0.1780 | 0.1638 | 0.1821 | 0.1755 |
| N=2048 d_k=128 C=64 | 0.1948 | 0.1813 | 0.1894 | 0.1758 |
| N=4096 d_k=128 C=64 | 0.3132 | 0.2977 | 0.3331 | 0.2903 |
| N=4096 d_k=64 C=64 | 0.2446 | 0.2438 | 0.2475 | 0.2418 |
| N=4096 d_k=64 C=128 | 0.3059 | 0.3070 | 0.3115 | 0.2888 |

`post_ptrT` is the fastest or tied nearly everywhere. Note that `post_trans` and
`post_ptrT` are now within a few percent of each other, which is the same
near-parity as the unscaled case in section 3, exactly as the CSE story
predicts.

Validity note for the actual WU step: the UT transform needs
`tril(diag(beta) K K^T, -1)`. Row scaling and the `tril` mask are both
elementwise in the row index, so they commute and the hoist is exact, not an
approximation.

## 6. Q2: `make_block_ptr` vs. manual pointer arithmetic

This is the biggest effect measured anywhere in this study, and it is
independent of the transpose question. `A = K @ K^T`, `BH=64 N=2048`,
"addr-math" counts 64-bit address arithmetic (`v_add_co_u32`, `v_addc_co_u32`,
`v_lshlrev_b64`, `v_mad_u64_u32`, ...):

| config | variant | ms | regs | spill | addr-math | global_ld | ds_ld | wmma |
|---|---|---|---|---|---|---|---|---|
| d_k=128 C=32 | bp_trans | 0.1796 | 91 | 0 | 25 | 4 | 32 | 8 |
| | raw_trans | 0.1872 | 95 | 0 | 51 | 4 | 32 | 8 |
| | bp_ptrT | 0.1723 | 91 | 0 | 25 | 4 | 32 | 8 |
| | raw_ptrT | 0.1778 | 95 | 0 | 51 | 4 | 32 | 8 |
| d_k=128 C=64 | bp_trans | 0.1812 | 193 | 0 | 50 | 8 | 64 | 32 |
| | raw_trans | 0.1894 | 200 | 0 | 164 | 8 | 64 | 32 |
| | bp_ptrT | 0.1694 | 201 | 0 | 50 | 8 | 64 | 32 |
| | raw_ptrT | 0.1929 | 208 | 0 | 164 | 8 | 64 | 32 |
| d_k=128 C=128 | bp_trans | 0.2605 | 253 | 129 | 100 | 16 | 128 | 128 |
| | raw_trans | 0.4074 | 254 | 129 | 579 | 16 | 128 | 128 |
| | bp_ptrT | 0.2793 | 253 | 137 | 100 | 16 | 128 | 128 |
| | raw_ptrT | 0.3959 | 254 | 137 | 579 | 16 | 128 | 128 |
| d_k=64 C=64 | bp_trans | 0.1221 | 122 | 0 | 30 | 4 | 32 | 16 |
| | raw_trans | 0.1285 | 109 | 0 | 148 | 4 | 32 | 16 |
| | bp_ptrT | 0.1184 | 114 | 0 | 30 | 4 | 32 | 16 |
| | raw_ptrT | 0.1190 | 109 | 0 | 148 | 4 | 32 | 16 |

Memory traffic is **identical** in every row: same `global_load`, same `ds_load`,
same `wmma`. The block pointer is not moving fewer bytes. What differs is
address arithmetic, and it differs by 2x at `CHUNK=32`, 3.3x at `CHUNK=64`, and
5.8x at `CHUNK=128`.

The mechanism is what the two forms hand the compiler:

1. **Manual arithmetic materializes a tensor of addresses.**
   `k_ptr + rows[:, None] * sk1 + cols[None, :]` is a genuine `CHUNK x d_k`
   tensor of 64-bit pointers, computed with per-element vector ALU ops and held
   in VGPRs. Its cost scales with tile area. A block pointer is a small
   descriptor: base pointer, shape, strides, offsets, order. Its cost is
   constant in tile size. That is why the gap widens with `CHUNK`.
2. **`order` is compiler-visible metadata, not something to infer.** The
   `order=(1, 0)` or `(0, 1)` argument states directly which axis is
   fastest-varying in memory. With raw arithmetic Triton must re-derive
   contiguity and alignment from the arithmetic through its axis-info analysis.
   It usually succeeds on simple patterns, which is why the two forms produce
   the same load widths here, but it is inference rather than a declaration and
   it degrades on more complex index expressions.
3. **`tl.advance` updates an offset; raw arithmetic recomputes the tensor.** In
   a loop the block-pointer form bumps a scalar offset per iteration. The raw
   form recomputes the full address tensor, which is why this effect compounds
   in the flash-attention inner loop rather than staying a fixed prologue cost.
4. **`boundary_check` / `padding_option` lower to predicated loads.** The raw
   form needs an explicit mask tensor, which is another live `CHUNK x d_k`
   value.

The regs column shows this is not simply a register-pressure story: at
`d_k=64 C=64` the raw form actually uses *fewer* VGPRs (109 vs. 122) and is
still slower. The address ALU work is the cost, not just its register footprint.

Practical exception: for a genuinely irregular access pattern (gather, ragged
sequence offsets, indirect indexing) `make_block_ptr` cannot express it and raw
arithmetic is the only option. For a dense rectangular tile out of a strided
tensor, which is every load in `delta_net_WU.py` and `flash_attention.py`, the
block pointer is strictly better.

## 7. Case 1b, full `flash_attention_fwd`, and a measurement confound

End-to-end, `ptr_T` looked 1.11x to 1.68x faster. That number is not about
transposes. The packaged kernel spills heavily at `BLOCK_r = BLOCK_c = 64`, and
the transpose choice only perturbs how badly.

`B=4 H=8 N=2048`, non-causal:

| d | BLOCK_r | BLOCK_c | trans spill | ptrT spill | trans ms | ptrT ms | ptr_T |
|---|---|---|---|---|---|---|---|
| 64 | 16 | 32 | 0 | 0 | 2.7972 | 2.6347 | 1.06x |
| 64 | 32 | 32 | 0 | 0 | 1.9003 | 1.8282 | 1.04x |
| 64 | 64 | 32 | 0 | 0 | 0.9966 | 0.9875 | 1.01x |
| 64 | 64 | 64 | 159 | 138 | 2.2411 | 1.4262 | 1.57x |
| 64 | 128 | 64 | 352 | 297 | 2.8178 | 2.0009 | 1.41x |
| 128 | 16 | 32 | 24 | 64 | 5.5972 | 9.4810 | 0.59x |
| 128 | 32 | 32 | 46 | 80 | 4.1321 | 6.8603 | 0.60x |
| 128 | 64 | 32 | 206 | 194 | 4.4180 | 4.0670 | 1.09x |
| 128 | 64 | 64 | 654 | 629 | 8.1154 | 6.8651 | 1.18x |

Wherever both variants compile spill-free, the gap collapses to 0.96x to 1.06x
(re-measured with `warmup=200, rep=1000`: 0.99x, 1.04x, 0.96x). Wherever both
spill, the gap is large and the **sign flips**: at `d=128` with small
`BLOCK_r`, `trans` happens to allocate better and `ptr_T` is 1.7x slower.

### Side finding: flash attention block size

`BLOCK_c = 32` is markedly better than the current `BLOCK_c = 64` default,
because it is the difference between zero spills and 138.

- `d=64`, `N=2048`: 64x32 runs 0.9875 ms, 64x64 runs 1.4262 ms. 1.44x.
- `d=128`, `N=2048`: 64x32 runs 4.0670 ms, 64x64 runs 6.8651 ms. 1.69x.

Worth re-tuning `flash_attention_fwd`'s defaults in the Phase 6 tuning pass.

## 8. What to do in `delta_net_WU.py`

1. Write `A = tl.dot(k, k_T) * beta[:, None]`, hoisting the scale to the fp32
   accumulator. Cheaper (CSE restored, fewer barriers) and about 1.5x more
   accurate than scaling the operand.
2. Use `tl.make_block_ptr` for every tile load, including the transposed one.
   The kernel currently uses raw index arithmetic; converting it is worth up to
   1.56x at `CHUNK=128` and 5 percent at `CHUNK=64`, independent of everything
   else here.
3. Get the transposed operand from a transposed block pointer rather than
   `tl.trans`. Small, config-dependent margin; do it because it also allocates
   fewer VGPRs, not because it is a speedup.
4. Keep `CHUNK` at 64 or below. `CHUNK=128` spills 129+ slots at `d_k=128` in
   every variant tested and is never the fastest.
5. Load scalars such as `beta` before the large tile loads, **but only in the
   `prescale` + `tl.trans` form**. See section 10: with the hoisted scale of
   recommendation 1, or with a transposed block pointer, ordering does nothing.

## 9. Correction: `boundary_check` defeats the CSE claimed in sections 3 and 5

Sections 3 and 5 report that the duplicate load implied by `ptr_T` "does not
materialize" because the compiler CSEs the two loads of identical bytes. That
result is real but it is **conditional on the loads being unpredicated**. Every
benchmark kernel in `scripts/bench_transpose*.py` uses a bare `tl.load(k_bp)`
with no `boundary_check`, because those benchmarks only use `N` that is an exact
multiple of `CHUNK`. A production kernel handling ragged `N` needs
`boundary_check` with `padding_option="zero"`, and that turns the CSE off.

Measured on the real `compute_WU_kernel` shape, `BH=64`, `global_load_b128`:

| config | ptrT + bcheck | ptrT no bcheck | trans + bcheck | trans no bcheck |
|---|---|---|---|---|
| N=2048 d_k=128 C=64 | 16 | 8 | 8 | 8 |
| N=2048 d_k=64 C=64 | 8 | 4 | 4 | 4 |
| N=4096 d_k=128 C=64 | 16 | 8 | 8 | 8 |
| N=2048 d_k=128 C=32 | 8 | 4 | 4 | 4 |

Trimming the check to only the axes that need it (dim 0 on the row-major tile,
dim 1 on the transposed tile; the `d_k` axes are exactly the block extent) does
**not** restore it. It is the presence of predication, not the number of checked
axes. All four variants are bit-identical, including on ragged `N`.

The practical consequence is small. Wall clock at `BH=64 N=2048 d_k=128 C=64`,
reproduced across runs:

| variant | ms | n_regs |
|---|---|---|
| ptrT + bcheck | 0.309 | 254 |
| ptrT no bcheck | 0.275 | 254 |
| trans + bcheck | 0.308 | 251 |
| trans no bcheck | 0.286 | 250 |

The doubled `global_load_b128` costs nothing measurable: `ptr_T` and `trans`
land within 0.5 percent of each other once both are boundary-checked, because
the second load hits L1/L2 rather than DRAM. Recommendation 3 in section 8 is
unchanged, `ptr_T` is still fine and still allocates no worse.

What the table does show is that **predication itself** costs about 11 percent
at `d_k=128`, independent of the transpose strategy. If that matters later, the
standard fix is a `constexpr` flag for the `N % CHUNK == 0` case selecting an
unpredicated path, with the boundary-checked path kept for the tail. That is a
tuning-pass item, not a correctness one.

### 9.1 Effect decomposition, confounds controlled

Section 3 and section 9's first table both measure with a single store mode, so
a store-dominated kernel could be hiding load differences. Re-measured with the
store varied (`masked` raw-pointer store as in the kernel, `dense` block-pointer
store, `reduce` sum-to-scalar so the kernel is load and dot bound), 5 interleaved
rounds at `warmup=100, rep=500`, median of medians. All variants bit-identical.

| shape / store | extra load (bc: ptrT/trans) | predication (trans: bc/nobc) | ptrT vs trans (nobc) |
|---|---|---|---|
| N=2048 d_k=128 C=64 masked | 0.995 | 1.070 | 0.951 |
| N=2048 d_k=64 C=64 masked | 0.980 | 1.070 | 0.980 |
| N=4096 d_k=128 C=64 masked | 0.999 | 1.061 | 0.949 |
| N=2048 d_k=128 C=64 dense | 0.991 | 1.161 | 0.940 |
| N=2048 d_k=64 C=64 dense | 1.005 | 1.050 | 0.974 |
| N=4096 d_k=128 C=64 dense | 0.998 | 1.122 | 0.957 |
| N=2048 d_k=128 C=64 reduce | 0.977 | 1.068 | 0.944 |
| N=2048 d_k=64 C=64 reduce | 0.983 | 1.029 | 0.979 |
| N=4096 d_k=128 C=64 reduce | 0.978 | 1.054 | 0.951 |

1. **The duplicated load is free**, ratio 0.977 to 1.005, and the conclusion
   holds in `reduce` mode where the store cannot mask it. `ptr_T` with 16
   `global_load_b128` is if anything marginally *faster* than `trans` with 8,
   because `tl.trans` costs two extra `s_barrier` and more LDS shuffling. The
   second load reads addresses already resident in L0/L1, so DRAM traffic is
   unchanged; only issue slots and L0 bandwidth double.
2. **Predication costs 3 to 16 percent**, load count held constant.
3. **`ptr_T` beats `trans` by 2 to 6 percent** when neither is predicated,
   matching section 3.

Mechanism, verified independently of the AMDGCN mnemonic regex: `tt.load` count
in both TTIR and TTGIR is 3 for `ptr_T` and 2 for `trans` regardless of
predication. Triton never CSEs the two loads. The elimination happens in the
LLVM backend, and predication is what blocks it there.

Incidental: with the strictly-lower-triangular masked store, the compiler drops
`v_wmma_f32_16x16x16_f16` from 32 to 24 per wave. The `tril` mask is not only
correctness, it removes about 25 percent of the WMMA work.

## 10. Correction: recommendation 5 is conditional on operand liveness

Section 4's probe A is correct and still reproduces exactly (`beta` after `k`:
256 regs / 34 spills; `beta` before `k`: 175 regs / 0 spills at
`N=2048 d_k=128 C=64`). But it was measured on one specific formulation, and the
recommendation does not generalize. Full 2x2x2 matrix over scale form, transpose
source, and `beta` position, everything else fixed:

| scale | transpose | beta | n_regs | n_spills | ms | ratio last/first |
|---|---|---|---|---|---|---|
| prescale | trans | last | 256 | 42 | 0.1926 | |
| | | first | 238 | 0 | 0.1746 | 1.104 |
| prescale | ptrT | last | 211 | 0 | 0.1749 | |
| | | first | 197 | 0 | 0.1796 | 0.974 |
| postscale | trans | last | 202 | 0 | 0.1880 | |
| | | first | 203 | 0 | 0.1885 | 0.997 |
| postscale | ptrT | last | 201 | 0 | 0.1729 | |
| | | first | 201 | 0 | 0.1732 | 0.998 |

Ordering matters in exactly one of the four cells.

### 10.1 Mechanism: layout conversions, not live-range length

It is tempting to explain this by how long `k` stays live, but that is wrong:
`k` is live right up to the `tl.dot` in every cell, including the cheapest one.
The distinguishing quantity is how many *register layouts* `k` must exist in at
the same time.

Triton gives every tensor value a layout, meaning the mapping from tensor
elements to lanes. A `tl.dot` operand must be in the dot-operand layout the WMMA
instruction expects; an elementwise op such as `k * beta` works in the blocked
layout the load produced. When one value is needed in two layouts, Triton
inserts a `convert_layout`, which redistributes the tile across lanes through
LDS and materializes a second copy. Counting `convert_layout` in the TTGIR:

| cell | convert_layout | n_regs beta first | n_regs beta last | n_spills beta last |
|---|---|---|---|---|
| postscale + ptrT | 0 | 201 | 201 | 0 |
| postscale + trans | 1 | 203 | 202 | 0 |
| prescale + ptrT | 1 | 197 | 211 | 0 |
| prescale + trans | 2 | 238 | 256 | 42 |

The count is exactly additive, and each design choice contributes one:

- `trans` makes `k` serve as dot operand A *and*, transposed, as operand B.
- `prescale` makes `k` feed an elementwise multiply *and* the product feed a dot
  operand.
- `ptrT` avoids the first because operand B arrives from its own load.
- `postscale` avoids the second because the scale lands on the fp32 accumulator
  after the dot, so `k` only ever feeds a dot operand.

Neither factor is expensive alone: one conversion costs 197 to 203 registers,
which is no worse than the zero-conversion baseline of 201. Only the conjunction
reaches 238, and only there is the headroom thin enough for `beta`'s position to
push it over into 42 spills. So these are not two independent safeguards; you
would need **both** `prescale` and `trans` to get into trouble.

`postscale` + `ptrT` is the fastest cell, the only one needing no layout
conversion at all, and the one where ordering is irrelevant. That is what
`delta_net_WU.py` already does, so recommendation 5 is not actionable for it.
Keep it as a debugging move for when `n_spills` is nonzero.
