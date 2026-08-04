# Phase 0: FLA's Gated DeltaNet on gfx1101

What FLA's Gated DeltaNet kernels actually do on this card, and what that means
for the decode kernel in Phase 1 of `deltanet_plan.md`.

Hardware: RX 7800 XT (gfx1101, wave32, WMMA, 30 WGPs, 624 GB/s anchor), WSL2,
ROCm 7.2.4. torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1,
flash-linear-attention 0.5.2. Shapes are Qwen3.5's: `d_k = d_v = 128`, 16 key and
query heads against 32 value heads, 24 Gated DeltaNet layers of 32. Activations
bf16, recurrent state fp32.

Reproduce (needs the `trkernels` venv, which has FLA):

```
~/venvs/trkernels/bin/python -m pytest tests/test_fla_parity.py   # semantics
~/venvs/trkernels/bin/python scripts/bench_gdn_baseline.py        # baseline + dispatch floor
~/venvs/trkernels/bin/python scripts/bench_fla_gdn_sweep.py       # launch-constant sweep
```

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
6. **FLA is numerically correct on gfx1101.** 61 parity tests pass; our
   independent fp32 oracle agrees to fp32 roundoff.

## 2. The dispatch floor

Measured with a kernel that stores a single integer, the cheapest thing that
cannot be optimized away.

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

## 3. Decode baseline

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

## 4. Launch-constant sweep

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

### 4.1 `num_warps`: the finding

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

Registers fall from 86 at `num_warps=1` to 56 at 2 and 42 at 4, with no spills
at any setting, so the mechanism is occupancy: the same work spread over more
waves, each needing fewer registers, lets more wavefronts stay resident to hide
DRAM latency. At batch 64 the tuned configuration reaches 73.2% of peak, which is
the band this repo's simple memory-bound kernels already occupy (RMSNorm 445
GB/s, softmax 442 GB/s, SwiGLU 486 GB/s). FLA's default leaves it at 58.6%.

The win is invisible at batch 1 (1.013x) because dispatch dominates there. Any
sweep run only at batch 1 will conclude, wrongly, that the defaults are fine.

### 4.2 `num_stages`: no effect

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

### 4.3 `BV`: FLA's choice is right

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

## 5. Prefill baseline

`chunk_gated_delta_rule`, bf16.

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
prefill path running at 1.4 to 3.5 TFLOP/s is not close to compute bound.

The FLOP counts here cover the six dominant matmuls only and exclude the
triangular solve, so they slightly under-report. Tokens per second is the
unambiguous column.

## 6. Numerical findings

`tests/test_fla_parity.py` establishes FLA's semantics by comparison against an
independently written fp32 oracle rather than by reading FLA's source. 61 tests
pass. What it pins down:

1. The read is **post-write**, `o_t = q_t S_t`. Decided by a constructed case
   whose answer differs between the conventions. This is also why the chunkwise
   output uses `tril` including the diagonal.
2. `g` is a **log** decay: the factor is `exp(g)`, and `g = 0` reproduces ungated
   DeltaNet exactly.
3. `scale` defaults to `d_k ** -0.5` and is applied to the query **after**
   L2 normalization.
4. `state_v_first` is a plain transpose of the `(d_k, d_v)` state.
5. Grouped-query sharing repeats each key head to contiguous value heads:
   `i_h = i_hv // (HV // H)`.

### 6.1 The chunkwise path is 100x less accurate than the recurrent path

Relative Frobenius error against the fp32 oracle, batch 2, 2 heads, `d_k = 64`.

| input dtype | recurrent o | recurrent S | chunk o | chunk S |
|---|---|---|---|---|
| fp32 | 2.4e-7 | 1.4e-7 | 4.8e-7 | 7.0e-7 |
| fp16 | 2.5e-6 | 1.4e-7 | 3.7e-4 | 3.2e-4 |
| bf16 | 3.0e-5 | 1.4e-7 | 3.0e-3 | 2.7e-3 |

Two things worth carrying forward:

1. The fp32 row is what proves the two paths compute the **same function**. The
   16-bit rows are precision, not disagreement.
2. The recurrent state error is **1.4e-7 regardless of input dtype**, because
   both sides accumulate in fp32 from identically rounded inputs. The chunkwise
   state error tracks the input dtype instead, because that path downcasts its
   WY factors for the matmuls. `deltanet_plan.md`'s warning about error
   compounding across 24 GDN layers therefore applies to prefill, not decode.

## 7. What this changes for Phase 1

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
   section 4.1. Note that a broader "use `make_block_ptr`" contribution is closed
   off, because FLA's CI forbids it (commit `0a9b9f22`) even though
   `transpose_study.md` measured it as worth up to 1.56x on this architecture.
   That tension is itself worth writing up.

## 8. Loose ends

1. The Qwen3.5 softmax layers use `head_dim = 256`, not 128. The Flash Attention
   kernel takes it as a `constexpr`, so this is a configuration question, but it
   needs a spill check at 256 before Phase 3. `bench_transpose_spill.py` already
   showed `BLOCK_c = 32` beats 64 at `d = 128`.
2. The width-4 depthwise causal convolution is not implemented anywhere in the
   repo and is required for correctness.
3. No HF safetensors checkpoint is cached locally, only GGUF quantizations. The
   bf16 4B needed for the end-to-end baseline is still an 8 GB download.
