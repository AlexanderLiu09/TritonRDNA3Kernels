# Phase 0: FLA's Gated DeltaNet on gfx1101

What FLA's Gated DeltaNet kernels actually do on this card, what was built to
find that out, and what it means for the decode kernel in Phase 1 of
`deltanet_plan.md`.

Hardware: RX 7800 XT (gfx1101, wave32, WMMA, 30 WGPs, 624 GB/s anchor), WSL2,
ROCm 7.2.4. torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1,
flash-linear-attention 0.5.2. Shapes are Qwen3.5's: `d_k = d_v = 128`, 16 key and
query heads against 32 value heads, 24 Gated DeltaNet layers of 32. Activations
bf16, recurrent state fp32.

Reproduce (needs the `trkernels` venv, which has FLA):

```
~/venvs/trkernels/bin/python -m pytest tests/test_fla_parity.py   # semantics, 61 tests
~/venvs/trkernels/bin/python scripts/bench_gdn_baseline.py        # baseline + dispatch floor
~/venvs/trkernels/bin/python scripts/bench_fla_gdn_sweep.py       # launch-constant sweep
```

---

## 1. Headline

1. **Kernel dispatch, not the kernel, dominates batch-1 decode.** An empty
   Triton launch costs 13.9 us on this WSL2 stack. A batch-1 Gated DeltaNet
   decode step measures 26.5 us, so 56% of it is dispatch. No kernel body can
   remove that, which bounds any batch-1 rewrite near 1.9x before it is written.
2. **FLA's `num_warps = 1` is a real leak, worth up to 1.27x.** It is hardcoded,
   never autotuned, and setting it to 4 lifts achieved bandwidth from 49.6% to
   62.9% of peak at batch 32. This is the upstream contribution.
3. **`num_stages` is not the leak.** `deltanet_plan.md` section 4c predicted
   NVIDIA-tuned pipelining depths would misfire on RDNA3. Measured at 1.000x
   across every value and batch size tested.
4. **`BV = 8` is already optimal.** Every larger value is slower; 64 and 128
   spill 428 and 555 slots.
5. **There is no `fla/configs/` directory in 0.5.2**, and `gfx11`, `RDNA`, and
   `wave32` appear nowhere in the FLA source tree. The Phase 4 plan of "add
   tuned configs for gfx11" has no such system to plug into. The real PR is
   narrower and better: make one hardcoded launch constant device-aware.
6. **FLA is numerically correct on gfx1101.** 61 parity tests pass; an
   independently written fp32 oracle agrees to fp32 roundoff.

---

## 2. Environment

FLA was already on the machine, editable from a source checkout at
`~/projects/flash-linear-attention`, but in a venv (`~/venvs/fla-test`) that
could not import `trkernels`. No environment could import both, so none could
run a comparison. A new `~/venvs/trkernels` was built for this study.

It was built **clean from `~/wheels/`, not cloned from `sam-poc`'s `pip freeze`**,
for a specific reason. `sam-poc` has both `triton 3.5.1+rocm7.2.1` and
`triton-rocm 3.7.1` registered, and the two distributions claim the same
`site-packages/triton/` directory:

| | `libtriton.so` | `libproton.so` |
|---|---|---|
| `triton 3.5.1` RECORD | 403,104,320 | 17,836,280 |
| `triton-rocm 3.7.1` RECORD | 460,782,192 | 22,237,088 |
| actually on disk | 403,155,161 | 17,923,497 |

The 3.5.1 binary is what is installed and `import triton` reports it correctly,
so `sam-poc` works. But 44 files from the 3.7.1 install are orphaned in the tree
(`triton/experimental/gluon/amd/gfx1250.py`,
`triton/backends/nvidia/bin/ptxas-blackwell`, and others). Reproducing that
freeze would reproduce the collision. `~/wheels/` contains no `triton-rocm`
wheel, so building from it excludes the problem by construction.

Recipe, as run:

1. `python3.12 -m venv ~/venvs/trkernels` (system Python is 3.12.3; the wheels
   are `cp312`).
2. The three ROCm wheels from `~/wheels/` **by explicit file path**, so pip never
   consults an index for torch, torchvision, or triton.
3. `pytest`, `matplotlib`, `numpy` from `requirements.txt`, plus `einops` (FLA
   needs it and `sam-poc` lacks it), `transformers`, and `ipython` (because
   `trkernels/utils/utils.py` imports `IPython.core.debugger` at module top).
4. `pip install -e <repo>`.
5. `pip install -e ~/projects/flash-linear-attention --no-deps`. The `--no-deps`
   is load-bearing: FLA's base dependencies are only `transformers` and `einops`,
   but its `[cuda]`, `[rocm]`, and `[cpu]` extras all declare torch, and `[cuda]`
   and `[cpu]` declare triton. `--no-deps` removes any path by which a resolver
   could reach PyPI for either.

Verified after building: `triton 3.5.1+rocm7.2.1.gita272dfa8`,
`torch 2.9.1+rocm7.2.1`, `torch.cuda.is_available()` true, device reports
`gfx1101` with 30 WGPs, exactly one `triton*.dist-info`, and both
`import trkernels` and `import fla` succeed. The freeze is pinned in
`requirements-trkernels.txt`.

`sam-poc` was not modified. It was re-checked afterward and still imports
`triton 3.5.1+rocm7.2.1` and `trkernels` normally.

---

## 3. What was built

| File | Lines | Purpose |
|---|---|---|
| `src/trkernels/utils/qwen35.py` | 252 | Target-model shape constants |
| `tests/gdn_oracles.py` | 303 | fp32 (gated) DeltaNet reference |
| `tests/test_fla_parity.py` | 482 | Pins FLA's semantics; the Phase 0 gate |
| `scripts/bench_gdn_baseline.py` | 490 | Decode/prefill baseline, dispatch floor |
| `scripts/bench_fla_gdn_sweep.py` | 252 | Launch-constant sweep |
| `tests/test_delta_net_decode.py` | 62 | Rewritten from a 12-line stub |
| `requirements-trkernels.txt` | 67 | Pinned venv freeze |

Nothing under `src/trkernels/kernels/` was written. `delta_net_decode.py` remains
a 0-byte file; kernel bodies and their launch wrappers are hand-written by the
repo owner, and no stub or signature was added.

### 3.1 `src/trkernels/utils/qwen35.py`

One source of truth for the target dimensions, so no benchmark or test ever
retypes a shape. Retyping is how the model's two different head dimensions get
confused, which is the easiest mistake available here: the Gated DeltaNet layers
use `d_k = d_v = 128`, but the softmax attention layers use `head_dim = 256`.

Constants were read from `~/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf`, whose
`general.architecture` is `qwen35`. GGUF maps the Gated DeltaNet parameters into
its generic `ssm.*` namespace, so the key names do not read like DeltaNet names:

| GGUF key | value | constant |
|---|---|---|
| `qwen35.block_count` | 32 | `N_LAYERS` |
| `qwen35.full_attention_interval` | 4 | `FULL_ATTN_INTERVAL`, giving 24 GDN / 8 attention |
| `qwen35.ssm.state_size` | 128 | `D_K`, `D_V` |
| `qwen35.ssm.group_count` | 16 | `N_K_HEADS` |
| `qwen35.ssm.time_step_rank` | 32 | `N_V_HEADS` |
| `qwen35.ssm.inner_size` | 4096 | cross-check, `N_V_HEADS * D_V` |
| `qwen35.ssm.conv_kernel` | 4 | `CONV_KERNEL` |
| `qwen35.attention.head_count` | 16 | `ATTN_N_Q_HEADS` |
| `qwen35.attention.head_count_kv` | 4 | `ATTN_N_KV_HEADS` |
| `qwen35.attention.key_length` / `value_length` | 256 | `ATTN_HEAD_DIM` |

These independently corroborate the `config.json` numbers already recorded in
`plan.md` section 3 Phase 5, and confirm every guess in `deltanet_plan.md`
section 2.

Functions: `gdn_prefill_shapes(batch, seq_len)` and `gdn_decode_shapes(batch)`
return the exact `(B, T, H, d)` shapes ready to unpack into a bench;
`gdn_state_elements(batch)` and `gdn_state_bytes(batch, dtype)` give the state
footprint used for the decode bandwidth figure (2.10 MB per layer per sequence
in fp32, about 50 MB across all 24 GDN layers); `assert_matches_gguf(path)`
re-reads a GGUF and asserts every constant still holds, so these numbers cannot
silently rot against a re-quantization or model revision. It locates llama.cpp's
`gguf-py` on demand rather than adding a dependency.

### 3.2 `tests/gdn_oracles.py`

The fp32 ground truth. Written from the math in `deltanet_plan.md` section 3
rather than transcribed from FLA, so that agreement between the two is evidence
rather than a tautology. Not named `test_*`, matching the existing
`legacy_bhtd_delta_net_oracles.py` convention, so pytest does not collect it.

Implements, per token and per value head:

```
S_t = alpha_t (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t
o_t = q_t S_t
```

with `alpha_t = exp(g_t)`. The erase matrix is formed explicitly, which is
wasteful but makes the correspondence to the written recurrence exact.

- `repeat_kv_heads(x, n_rep)`: grouped-query expansion, `(B,T,H,d)` to
  `(B,T,H*n_rep,d)` by contiguous repetition.
- `_prepare_qk(q, k, hv, scale, use_qk_l2norm)`: fixes the order as L2
  normalization, then scale, then head expansion. Section 8.3 pins that order
  against FLA.
- `gated_delta_net_recurrent_oracle(...)`: the main reference. Passing `g=None`
  degrades it to ungated DeltaNet, so one oracle covers Phase 1's "DeltaNet
  first, add the gate last" progression.
- `delta_net_decode_oracle(...)`: the `T = 1` specialization, which is what the
  Phase 1 kernel is graded against.
- `gdn_recurrent_prefill_oracle(...)`: loops the decode step over a prompt. This
  exists to make `deltanet_plan.md` Phase 2a's claim that the naive and chunkwise
  prefills are "numerically identical" checkable rather than asserted.

### 3.3 `scripts/bench_gdn_baseline.py`

Times FLA's decode and prefill through the existing
`trkernels.bench.harness.benchmark`, and measures the dispatch floor that makes
the decode numbers interpretable.

- `_noop_kernel` and `measure_launch_overhead(grid)`: a kernel that stores one
  integer, the cheapest thing that cannot be optimized away. This turned out to
  be the most important measurement in the study.
- `make_gdn_inputs(batch, seq_len, dtype, ...)`: `k` is L2-normalized and `beta`
  passes through a sigmoid, because that is what the trained model produces and
  because an unnormalized `k` with `beta > 1` makes the erase matrix expansive,
  which diverges over a long prefill and would hide real errors behind noise.
- `fla_launch_config()`: recomputes FLA's `BK`, `BV`, `NV`, `num_warps`,
  `num_stages` the same way FLA does, so the tuning gap is printed next to the
  timing instead of staying buried in someone else's source.
- `launch_fused_recurrent(...)`: launches FLA's `@triton.jit` kernel directly,
  replicating its wrapper exactly but exposing the launch constants and returning
  the compiled kernel. Needed for two reasons: FLA's public API returns
  `(o, final_state)`, so the harness cannot read `n_regs` / `n_spills` /
  `lds_bytes` off it, and the sweep needs to vary constants **without modifying
  FLA's source**.
- `decode_bytes`, `decode_flops`, `prefill_bytes`, `prefill_matmul_flops`: the
  metric denominators, each documented with the terms it counts and omits.
- `gdn_decode_ceiling_tok_s(ms_per_layer)`: converts one layer's latency into a
  whole-model upper bound, explicitly labelled a ceiling because it assumes the
  8 attention layers, every weight matmul, the causal convolution, normalization,
  and sampling are all free.

### 3.4 `scripts/bench_fla_gdn_sweep.py`

Sweeps `num_stages` over `{1,2,3,4}`, `num_warps` over `{1,2,4}`, and `BV` over
`{8,16,32,64,128}`, with an optional `--grid` for the full cross product. FLA's
source is never touched; every configuration is a direct relaunch of its kernel.

`reference_outputs(x)` runs FLA's own default once, and `measure(...)` checks
every configuration's output and final state against it before timing. A
mismatch prints as `WRONG` with both errors instead of as a speedup. Launch
failures (compilation, LDS capacity) are caught and reported as data rather than
crashing the sweep.

---

## 4. What was modified

All documentation, citation, and import hygiene. No logic changed, and nothing
under `src/trkernels/kernels/`.

| File | Change |
|---|---|
| `plan.md` (+53) | Section 0a was five phases stale, claiming "Phase 3 in progress" while HEAD was deep into 4b. Rewritten with the true per-phase state, a pointer that `deltanet_plan.md` supersedes it for Phases 4b and 5, and the completed FLA scout's findings. |
| `ARCHITECTURE.md` (+70) | The repository tree omitted `kernels/deltanet/`, both linear-attention kernels, all of `scripts/`, and `results/transpose_study.md`. The status line repeated the stale phase claim. The dependency table listed FLA as "not yet integrated". The build section documented no environments. All four fixed. |
| `CLAUDE.md`, `AGENTS.md` (+21 each) | Added an Environments section covering both venvs and the `--no-deps` rule for FLA. Marked `env_check.py` and `scripts/bench_all.py` as not yet written; both are presented as runnable and neither has ever existed in git history. `AGENTS.md` is kept byte-identical. |
| `tests/test_delta_net_WU.py` (+21/-21) | Four citations pointed at a `phase4b_plan.md` that exists nowhere in the tree or in git history; repointed at `deltanet_plan.md` section 3, which actually carries the math and sign convention. Fixed the `legacy_bhtc_` typo (the real file is `legacy_bhtd_`). Docstrings only. |
| `tests/legacy_bhtd_delta_net_WU.py` (+6) | Same dangling citation, repointed. |
| `GDN_KE~1.MD` | Deleted, resolved by git as a rename to `deltanet_plan.md`. The two share a title and "last updated" date; the latter is the 211-line successor to the 168-line original. This deletion was already pending in the working tree. |
| `tests/test_delta_net_decode.py` | Was 12 lines: six unused imports and an oracle raising `NotImplementedError`. It also imported a sibling module without the `sys.path.insert` its neighbours use, so it raised `ImportError` when run as a script. Rewritten to re-export the real oracle, document what the future kernel must match, and record the two benchmark facts that should shape it. No tests were written against a kernel that does not exist. |

---

## 5. How the measurements were taken

1. All timings go through `trkernels.bench.harness.benchmark`, which wraps
   `triton.testing.do_bench`. That enforces the repo's conventions: `do_bench`
   returns milliseconds, throughput is derived from the same single `ms` so it
   cannot drift, decimal units throughout, and the L2 flush stays at do_bench's
   default (on) so memory-bound figures measure cold DRAM.
2. Decode used `warmup=50, rep=200`; prefill used `warmup=25, rep=100`.
3. Occupancy (`n_regs`, `n_spills`, `lds_bytes`) is read off the compiled kernel
   via the harness's `kernel="auto"` path, which requires the timed callable to
   return the compiled kernel. That is why the direct-launch helper exists.
4. The `num_warps` result in section 8.1 was confirmed separately with **three
   interleaved rounds per cell, median reported**, across seven batch sizes,
   because a 1.27x claim on a shared consumer GPU under WSL2 deserves more than
   one sample.
5. Every swept configuration is correctness-guarded against FLA's own default
   before its timing is recorded, so a fast wrong answer cannot be reported as a
   win. Section 9 describes a bug in that guard, found and fixed during the study.
6. FLA's source was never modified. Everything is either its public API or a
   direct relaunch of its `@triton.jit` kernel with different constants.

---

## 6. The dispatch floor

Measured with a kernel that stores a single integer.

| grid | ms | us |
|---|---|---|
| 1 | 0.0139 | 13.85 |
| 512 | 0.0149 | 14.87 |
| 4096 | 0.0168 | 16.75 |

The floor is dispatch, not work: a 4096-fold increase in workgroups costs 2.9 us.
On native Linux ROCm this is typically single-digit microseconds; the WSL2 driver
shim is what makes it this large. `plan.md` section 6a already flagged WSL2 as a
measurement hazard. This quantifies it.

Consequences, all of which change how a decode number should be read:

1. A batch-1 decode step is 26.5 us wall clock, of which about 14.9 us is
   dispatch. Reporting 25.5% of peak bandwidth describes the measurement
   apparatus more than the kernel.
2. 24 Gated DeltaNet layers times 14.9 us is **357 us per token of pure
   dispatch**, which alone caps decode near 2800 tok/s before a single
   floating-point operation. The 8 softmax layers and every weight matmul add
   more launches on top.
3. Therefore the lever for end-to-end decode tok/s is **launch count**: fusing
   the width-4 causal convolution into the recurrence, and capturing the decode
   step as a HIP graph. Micro-optimizing one kernel body cannot reach it.

---

## 7. Decode and prefill baseline

`fused_recurrent_gated_delta_rule` at `T = 1`, one GDN layer, bf16 activations.
"work" subtracts the dispatch floor from the wall time.

| batch | wall us | GB/s | % peak | dispatch share | work us | work GB/s | work % peak |
|---|---|---|---|---|---|---|---|
| 1 | 26.5 | 159.2 | 25.5% | 56.2% | 11.6 | 363.1 | 58.2% |
| 2 | 39.9 | 211.7 | 33.9% | 37.4% | 25.0 | 338.0 | 54.2% |
| 4 | 69.9 | 241.3 | 38.7% | 21.3% | 55.1 | 306.5 | 49.1% |
| 8 | 141.7 | 238.2 | 38.2% | 10.5% | 126.8 | 266.2 | 42.7% |
| 32 | 435.4 | 310.1 | 49.7% | 3.4% | 420.5 | 321.1 | 51.5% |

The kernel occupies 86 registers with 0 spills and 256 B of LDS at every batch
size. FLA's Python wrapper costs nothing measurable over a direct kernel launch:
the two agree to within 0.2 us, because the host-side work overlaps with GPU
execution.

The state term dominates the byte count by three orders of magnitude. At batch 1
the incoming and outgoing state are 2 x 2.10 MB while all activations together
are about 20 KB, which is why this is reported as bandwidth rather than FLOP/s.
The kernel does roughly 0.14 TFLOP/s, well under one FLOP per byte moved.

Prefill, `chunk_gated_delta_rule`, bf16:

| batch | T | ms | TFLOP/s | Mtok/s/layer |
|---|---|---|---|---|
| 1 | 512 | 0.774 | 3.12 | 0.66 |
| 1 | 2048 | 3.691 | 2.62 | 0.55 |
| 1 | 8192 | 27.515 | 1.40 | 0.30 |
| 2 | 512 | 1.393 | 3.47 | 0.74 |
| 2 | 2048 | 7.007 | 2.76 | 0.58 |
| 2 | 8192 | 49.238 | 1.57 | 0.33 |

Per-token throughput **degrades 2.2x** from a 512-token prompt to an 8192-token
one. The chunkwise algorithm parallelizes the expensive per-chunk work but its
inter-chunk state scan is sequential, so an 8192-token prompt at chunk 64 has 128
dependent steps per head. Longer prompts are less efficient per token, not more.

For scale, this repo's Flash Attention forward reaches about 24 TFLOP/s. The
prefill path running at 1.4 to 3.5 TFLOP/s is not close to compute bound. The
FLOP counts cover the six dominant matmuls only and exclude the triangular solve,
so they slightly under-report; tokens per second is the unambiguous column.

---

## 8. Launch-constant sweep

FLA computes its decode launch configuration with three fixed values and no
device check:

```python
BK = triton.next_power_of_2(K)                    # 128
BV = min(8, triton.next_power_of_2(V))            # 8
grid = (NV, N * HV)                               # (16, B * 32)
num_warps = 1, num_stages = 3
```

`fused_recurrent.py` is the one Gated DeltaNet module that never calls
`triton.autotune`, so these are not tuned defaults that happened to land badly.
FLA's only AMD signal is `IS_AMD = (device_platform == 'hip')`, which does not
separate CDNA (matrix cores, wave64) from RDNA3 (WMMA, wave32), and nothing in
this path branches on it.

### 8.1 `num_warps`: the finding

Three interleaved rounds per cell, median reported, every configuration checked
against FLA's default output and final state before timing.

| batch | grid | w=1 GB/s (% peak) | w=2 GB/s | w=4 GB/s | best vs default |
|---|---|---|---|---|---|
| 1 | 512 | 159.5 (25.6%) | 161.6 | 161.3 | 1.013x |
| 2 | 1024 | 205.7 (33.0%) | 228.3 | 214.7 | 1.110x |
| 4 | 2048 | 241.9 (38.8%) | 247.3 | 262.9 | 1.087x |
| 8 | 4096 | 236.5 (37.9%) | 258.5 | 285.7 | 1.208x |
| 16 | 8192 | 244.0 (39.1%) | 265.0 | 303.0 | 1.242x |
| 32 | 16384 | 309.7 (49.6%) | 352.4 | 392.3 (62.9%) | 1.267x |
| 64 | 32768 | 365.5 (58.6%) | 421.2 | 456.8 (73.2%) | 1.250x |

Registers fall from 86 at `num_warps=1` to 56 at 2 and 42 at 4, with no spills at
any setting, so the mechanism is occupancy: the same work spread over more waves,
each needing fewer registers, lets more wavefronts stay resident to hide DRAM
latency. At batch 64 the tuned configuration reaches 73.2% of peak, which is the
band this repo's simple memory-bound kernels already occupy (RMSNorm 445 GB/s,
softmax 442 GB/s, SwiGLU 486 GB/s). FLA's default leaves it at 58.6%.

The win is invisible at batch 1 (1.013x) because dispatch dominates there. Any
sweep run only at batch 1 will conclude, wrongly, that the defaults are fine.

### 8.2 `num_stages`: no effect

| value | batch 1 | batch 32 |
|---|---|---|
| 1 | 0.992x | 0.999x |
| 2 | 0.994x | 1.000x |
| 3 (FLA) | 1.000x | 1.000x |
| 4 | 0.999x | 1.000x |

Flat to within noise. The prediction in `deltanet_plan.md` section 4c that
NVIDIA-tuned `num_stages` values are "a prime silent perf leak" on RDNA3 is not
supported for this kernel. That is worth knowing before spending time on it
elsewhere.

### 8.3 `BV`: FLA's choice is right

Batch 32, `num_warps=1`, `num_stages=3`.

| BV | NV | GB/s | % peak | regs | spills | vs default |
|---|---|---|---|---|---|---|
| 8 (FLA) | 16 | 307.1 | 49.2% | 86 | 0 | 1.000x |
| 16 | 8 | 245.9 | 39.4% | 148 | 0 | 0.801x |
| 32 | 4 | 246.0 | 39.4% | 256 | 20 | 0.801x |
| 64 | 2 | 181.4 | 29.1% | 256 | 428 | 0.591x |
| 128 | 1 | 128.1 | 20.5% | 256 | 555 | 0.417x |

Widening the value tile makes each program hold a larger fp32 accumulator, and
past `BV = 32` it runs out of registers and spills catastrophically. This is the
same register-pressure story `transpose_study.md` found for `CHUNK = 128`, and
the same practical rule: check `n_spills` before attributing a difference to
anything else.

---

## 9. What was tested

### 9.1 The parity suite

`tests/test_fla_parity.py`, 61 tests, all passing. Each resolves a convention by
comparison against a running kernel rather than by reading FLA's source.

| Test | Params | What it establishes |
|---|---|---|
| `test_read_convention_is_post_write` | 1 | The read is `o_t = q_t S_t`, not `q_t S_{t-1}` |
| `test_zero_gate_equals_ungated` | 1 | `g` is a log decay; `g = 0` is the ungated case |
| `test_default_scale_is_inverse_sqrt_dk` | 1 | `scale=None` means `d_k ** -0.5` |
| `test_l2norm_in_kernel_matches_oracle` | 2 | What `use_qk_l2norm_in_kernel` normalizes, and that `scale` lands after it |
| `test_state_v_first_transposes_the_state` | 1 | `state_v_first` is a plain transpose of `(d_k, d_v)` |
| `test_gqa_head_sharing_matches_oracle` | 2 | 16 key heads feed 32 value heads by contiguous repetition |
| `test_fused_recurrent_gated_matches_oracle` | 32 | The decode kernel matches the oracle across dtype, `d_k`, `T`, `(B,H)` |
| `test_fused_recurrent_ungated_matches_oracle` | 8 | The ungated DeltaNet kernel matches the `g=None` oracle |
| `test_chunk_matches_fused_recurrent` | 6 | Prefill and decode paths agree with each other and the oracle |
| `test_qwen35_decode_step_matches_oracle` | 4 | One decode step at the exact target dimensions |
| `test_oracle_prefill_loop_matches_batched` | 3 | Oracle self-consistency, no FLA dependency |

The read-convention test is built so the two conventions give provably different
answers. With `beta = 1`, no decay, `k = e_0` and `q = e_0`, the erase term zeroes
row 0 of the incoming state and the write term puts `v` there, so a post-write
read returns `v` while a pre-write read returns the initial state's row 0. The
test asserts those differ before asserting which one FLA gives.

Assertion order throughout follows `test_delta_net_WU.py`, the best template in
the repo: shape, then finiteness, then magnitude, because a shape or NaN failure
names a different bug than a tolerance failure. Tolerances come from
`_frobenius_tol` in `trkernels.utils.utils` rather than being re-pasted, which
three older test files do.

### 9.2 Full suite

In the `trkernels` venv: **6685 passed, 120 failed** in 348 s. All 120 failures
are `test_delta_net_WU.py::test_compute_WU_A_matrix`, every parametrization,
raising the pre-existing `NotImplementedError` at `delta_net_WU.py:74` because
that kernel's body is commented out. That is unchanged from before this work and
was verified to be the cause rather than assumed. No other test file has a
failure.

In `sam-poc`, which has no FLA: 3 passed, 58 skipped. The parity file degrades
cleanly via a `pytest.skip` with an explanatory message, and the three passing
tests are the oracle self-consistency cases that need no FLA.

### 9.3 Numerical findings from the parity work

Relative Frobenius error against the fp32 oracle, batch 2, 2 heads, `d_k = 64`:

| input dtype | recurrent o | recurrent S | chunk o | chunk S |
|---|---|---|---|---|
| fp32 | 2.4e-7 | 1.4e-7 | 4.8e-7 | 7.0e-7 |
| fp16 | 2.5e-6 | 1.4e-7 | 3.7e-4 | 3.2e-4 |
| bf16 | 3.0e-5 | 1.4e-7 | 3.0e-3 | 2.7e-3 |

Two things worth carrying forward:

1. The fp32 row is what proves the two paths compute the **same function**. The
   16-bit rows are precision, not disagreement. This distinction is why the
   chunkwise test carries a looser, dtype-scaled state tolerance with the
   measurements written into the source next to it.
2. The recurrent state error is **1.4e-7 regardless of input dtype**, because
   both sides accumulate in fp32 from identically rounded inputs. The chunkwise
   state error tracks the input dtype instead, because that path downcasts its WY
   factors for the matmuls. `deltanet_plan.md`'s warning about error compounding
   across 24 GDN layers therefore applies to prefill, not decode.

---

## 10. A bug in this study's own tooling

Worth recording, because it briefly produced the opposite conclusion.

The sweep's correctness guard originally compared both the output and the final
state with `torch.allclose(..., atol=1e-5, rtol=1e-4)`. That is right for the
fp32 state but wrong for a bf16 output: one bf16 ULP near 1.0 is about 7.8e-3, so
two configurations computing bit-identical values can still store them a ULP
apart. At batch 32 the guard rejected `num_warps=2`, `num_warps=4`, and every
`BV` variant as `WRONG`, and their timings were discarded. The first reading of
the sweep therefore concluded FLA's defaults were near-optimal with at most 1.6%
available, which is the reverse of section 8.1.

The tell was that the rejected rows reported `o` errors of 2e-3 to 8e-3 while
their fp32 states agreed to 2.4e-7. A genuinely wrong tiling cannot be selective
like that: it would corrupt the state too. The guard now uses relative Frobenius
error for both, with the dtype-scaled bound for the 16-bit output and a tight
1e-5 for the fp32 state. A wrong tiling zeroes whole value columns, a relative
error of order 1, so the looser output bound still separates the cases
decisively.

Two general lessons, both already implicit in `transpose_study.md`'s own two
self-corrections: an absolute tolerance calibrated on one tensor's dtype will
silently mis-fire on another's, and a guard that rejects should print enough to
tell a real failure from a tolerance failure.

---

## 11. What this changes for Phase 1

1. **Beating FLA's decode kernel at batch 1 is not where the tokens are.** More
   than half that measurement is dispatch. Write the kernel for the depth and for
   the Phase 3 integration, but do not expect it to move the headline number.
2. **Compare against the tuned FLA configuration, not the shipped default.**
   Beating `num_warps=1` by 27% is beating a bug, not a kernel. The honest bar is
   `num_warps=4`, which reaches 73.2% of peak at batch 64.
3. **The end-to-end decode lever is launch count.** HIP graph capture of the
   decode step, and fusing the width-4 causal convolution into the recurrence,
   are worth more than any per-kernel tuning available here.
4. **The upstream PR is well-defined and small**: make `num_warps` device-aware
   in `fused_recurrent_gated_delta_rule_fwd`, backed by the batch sweep in
   section 8.1. Note that a broader "use `make_block_ptr`" contribution is closed
   off, because FLA's CI forbids it (commit `0a9b9f22`) even though
   `transpose_study.md` measured it as worth up to 1.56x on this architecture.
   That tension is itself worth writing up.

---

## 12. Loose ends

1. The Qwen3.5 softmax layers use `head_dim = 256`, not 128. The Flash Attention
   kernel takes it as a `constexpr`, so this is a configuration question, but it
   needs a spill check at 256 before Phase 3. `bench_transpose_spill.py` already
   showed `BLOCK_c = 32` beats 64 at `d = 128`.
2. The width-4 depthwise causal convolution is not implemented anywhere in the
   repo and is required for correctness.
3. No HF safetensors checkpoint is cached locally, only GGUF quantizations. The
   bf16 4B needed for the end-to-end baseline is still an 8 GB download.
4. `delta_net_WU.py`'s kernel body is still commented out, so 120 tests fail by
   construction. Parked deliberately: `deltanet_plan.md` moves the chunkwise path
   off the critical path for the decode number.
5. `env_check.py` and `scripts/bench_all.py` are referenced by `CLAUDE.md` and
   have never existed. Now documented as absent rather than silently dangling.
