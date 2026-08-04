# ARCHITECTURE.md

This document is a durable, from-scratch orientation to the
`triton-rdna3-kernels` repository, written for both human developers and AI
coding assistants that will work on it later. It explains not just *what* is
here but *why* it is shaped this way. Where a statement is an inference rather
than something the code or docs state directly, it is marked **(inference)**.

For the authoritative rules and scope boundaries, `CLAUDE.md` and `plan.md`
remain the source of truth; this file summarizes and cross-references them.

---

# Project Overview

## Purpose

Hand-written [Triton](https://triton-lang.org) GPU kernels developed, tested,
and benchmarked on **AMD RDNA3** consumer hardware (a Radeon RX 7800 XT, native
`gfx1101`, Navi 32), under ROCm on WSL2. The repository is a staged learning and
research pipeline that builds, one new idea at a time, toward a **forward-pass
Gated DeltaNet** linear-attention kernel, which is then validated *in situ*
inside the real open model that uses it (the Qwen3.5 hybrid family).

## Primary goals

The project's own thesis (`plan.md` section 0) orders the goals deliberately:

1. **Correctness first.** Every kernel matches a trusted reference oracle to a
   disclosed tolerance.
2. **Characterization second.** Honestly document how RDNA3 differs from the
   CUDA/CDNA assumptions baked into public Triton kernels: WMMA instead of MFMA,
   wave32 instead of wave64, a tighter LDS budget, and the re-tuned tile/chunk
   sizes that follow. The re-tuning itself is treated as a finding, not a chore.
3. **Throughput third, but honestly.** Speed is a real target only against a
   *fair* baseline in the *right* regime. The stated headline opportunities are
   (a) beating a CUDA-tuned kernel (e.g. `flash-linear-attention`) *running on
   RDNA3*, where the config-space gap is the whole point, and (b) a batch-1
   decode tokens/sec win driven by the w4a16 weight-traffic reduction. Beating a
   vendor library on hardware it is tuned for (hipBLASLt, a well-covered AOTriton
   FlashAttention config) is explicitly *not* claimed.

The honest absolute metric throughout is **fraction of the roofline**: fraction
of the ~624 GB/s HBM peak for memory-bound kernels, fraction of WMMA peak for
compute-bound ones.

## Scope

- **In scope:** forward-pass kernels only (across Phases 3-5), single-card RDNA3,
  correctness + characterization + fair-baseline decode speed.
- **Out of scope (drift guards, `plan.md` section 9):** backward kernels; prefill
  speedup claims (compute-bound, not winnable); any win asserted against a
  strawman baseline like bf16 eager; writing NVIDIA-specific kernels on the
  rented comparison box; the parked ARMOR block-diagonal / 2:4 extensions.

## Key technologies and frameworks

| Technology | Role |
|---|---|
| **Triton** (`3.5.1+rocm7.2.1`) | The kernel DSL. `@triton.jit` bodies lower to GPU code; `tl.dot` lowers to **WMMA** on RDNA3. |
| **PyTorch** (`2.9.1+rocm7.2.1`) | Tensor allocation, reference oracles, and the SDPA / `torch.matmul` baselines. From AMD ROCm wheels, **not** PyPI. |
| **ROCm 7.2.4** | The AMD compute stack. WSL2 GPU visibility via `HSA_ENABLE_DXG_DETECTION=1`. |
| **pytest** | Correctness test runner. |
| **matplotlib** | Benchmark plotting (headless `Agg` backend). |
| **setuptools** | Editable `src/`-layout install of the `trkernels` package. |

> **Environment guardrail (critical).** `torch` and `triton` come from *validated
> AMD ROCm wheels* saved in `~/wheels/`, not from any public index. Never run
> `pip install torch/triton/pytorch-triton` or a blanket `pip install -r
> requirements.txt`; doing so destroys the validated environment. If a dependency
> seems missing, stop and ask the maintainer. See `CLAUDE.md`.

---

# Repository Structure

```
TritonRDNA3Kernels/
├── src/trkernels/            installable package (editable, src-layout)
│   ├── kernels/              hand-written @triton.jit kernels + launch wrappers
│   │   ├── vector_add.py         Phase 0: launch/grid validation
│   │   ├── RMSNorm.py            Phase 1: per-row reduction + normalize
│   │   ├── softmax.py           Phase 1: numerically stable row softmax
│   │   ├── SwiGLU.py            Phase 1: elementwise gated activation
│   │   ├── matmul.py            Phase 2: tiled 16-bit GEMM -> WMMA
│   │   ├── matmul_w4a16.py      Phase 2: int4-weight GEMM, in-kernel dequant
│   │   ├── flash_attention.py   Phase 3: online-softmax attention forward
│   │   ├── naive_linear_attention.py  Phase 4a: one chunk per launch, host loop
│   │   ├── linear_attention.py  Phase 4a: fused in-kernel chunk loop (STUB)
│   │   └── deltanet/
│   │       ├── delta_net_WU.py      Phase 4b: WY / UT transform (STUBS)
│   │       └── delta_net_decode.py  Phase 1 of deltanet_plan.md (EMPTY)
│   ├── bench/
│   │   ├── harness.py           do_bench wrapper, GB/s + TFLOP/s, spills, plotting
│   │   └── __init__.py          re-exports the harness public API
│   └── utils/
│       ├── utils.py             offset/mask helpers + interpreter debug aids
│       └── qwen35.py            target-model shape constants, checkable vs GGUF
├── tests/                    pytest correctness tests + bench CLIs (one per kernel)
│   ├── gdn_oracles.py           fp32 (gated) DeltaNet reference, (B,T,H,d)
│   ├── test_fla_parity.py       pins FLA's exact semantics; the Phase 0 gate
│   └── legacy_bhtd_*.py         pre-migration (B,H,T,d) oracles, kept for cross-check
├── scripts/                  standalone investigations, not part of the test suite
│   ├── bench_transpose*.py      tl.trans vs transposed block pointer study (6 files)
│   ├── bench_gdn_baseline.py    FLA GDN decode/prefill baseline + dispatch floor
│   └── bench_fla_gdn_sweep.py   sweeps FLA's hardcoded BV/num_warps/num_stages
├── results/                  benchmark plots (.png), notes.txt, and study writeups
│   ├── transpose_study.md       tl.trans vs transposed block pointer on gfx1101
│   └── phase0_gdn_baseline.md   FLA GDN baseline, dispatch floor, num_warps finding
├── notebooks/                exploratory/puzzle notebooks (not part of the pipeline)
├── plan.md                   the phase pipeline and thesis (Phases 0-4a, 6)
├── deltanet_plan.md          SUPERSEDES plan.md for Phases 4b and 5 (decode-first)
├── phase3_flashattention_plan.md   detailed concept+milestone plan for Phase 3
├── phase_4a_chunkwise_linear_attention_plan.md  detailed Phase 4a plan
├── w4a16_characterization.md       Phase 2 benchmark writeup (gitignored)
├── CLAUDE.md / AGENTS.md     agent instructions (AGENTS.md is a copy of CLAUDE.md)
├── RESOURCES.md              ordered reading list (gitignored)
├── pyproject.toml            package + pytest config
├── requirements.txt          NON-GPU deps only (pytest/matplotlib/numpy)
├── requirements-trkernels.txt  pinned freeze of the `trkernels` venv
└── README.md                 one-line WIP notice
```

Two files referenced elsewhere in this document and in `CLAUDE.md` do **not**
exist and never have: `env_check.py` and `scripts/bench_all.py`. Treat every
mention of them as a wish, not a description.

## Directory responsibilities

- **`src/trkernels/kernels/`** — The point of the project. Every file pairs a
  `@triton.jit` kernel body with a thin Python launch wrapper. These are
  hand-written by the maintainer and are off-limits to agents unless explicitly
  asked (see *Design Principles*).
- **`src/trkernels/bench/`** — Scaffolded, reviewable benchmark infrastructure.
  Exists specifically to get the unit conversions right (ms→s, decimal GB/TFLOP).
- **`src/trkernels/utils/`** — Small shared, kernel-side (`@triton.jit`) helpers
  for computing offsets and masks, plus host-side interpreter debug aids.
- **`tests/`** — Correctness oracles and parametrized tests, one file per kernel.
  Each test file *also* contains a `__main__` benchmark CLI. Scaffolded infra.
- **`results/`** — Committed plots and a plain-text `notes.txt` of quick
  sanity-benchmark numbers (the "fresh qualitative notes" of the workflow loop).
- **`notebooks/`** — Separate exploratory space (Triton-Puzzles, scratch). The
  puzzle work lives in a *different venv* and must not be mixed with this one.

---

# System Architecture

The system is a **thin three-layer stack** with almost no runtime coupling
between kernels. Each kernel is an independent unit; the "architecture" is mostly
a shared set of conventions plus one shared benchmark harness.

```
        ┌──────────────────────────────────────────────────────────┐
        │  tests/   (pytest correctness  +  __main__ bench CLIs)     │
        │  - fp32 reference oracles (the "truth")                    │
        │  - parametrized shape/dtype sweeps                         │
        └───────────────┬──────────────────────────┬───────────────┘
                        │ calls                     │ times via
                        ▼                           ▼
        ┌───────────────────────────┐   ┌───────────────────────────┐
        │ trkernels.kernels.*       │   │ trkernels.bench.harness    │
        │  Python launch wrapper    │   │  benchmark(fn, bytes|flops)│
        │   - shape/contig checks   │   │   -> BenchResult           │
        │   - grid lambda           │   │  (wraps triton do_bench)   │
        │   - kernel[grid](...)     │   │  + plot_lines()            │
        │  @triton.jit kernel body  │   └───────────────────────────┘
        │   - block ptrs / offsets  │
        │   - tl.load / tl.dot / ...│   uses
        │   - tl.store              │◄───────── trkernels.utils.utils
        └───────────┬───────────────┘   (get_1d_offset, get_2d_mask, ...)
                    │ lowers via Triton
                    ▼
        ┌───────────────────────────┐
        │  ROCm / RDNA3 gfx1101      │  WMMA matrix units, wave32, LDS
        └───────────────────────────┘
```

## Components and responsibilities

1. **Kernel wrapper (host side).** Each public function (e.g. `flash_attention_fwd`,
   `matmul_w4a16`) validates and normalizes inputs (contiguity, shape, dtype),
   allocates the output, flattens batch dims into program-grid axes, computes the
   launch `grid`, and invokes `kernel[grid](...)`. This boundary *is the kernel
   contract*; the maintainer writes it by hand because getting it right is part of
   understanding the kernel.

2. **Kernel body (`@triton.jit`).** The device-side computation. Uses block
   pointers (`tl.make_block_ptr`) or the offset/mask helpers to load tiles,
   computes in fp32 accumulators, narrows to 16-bit only at `tl.dot` boundaries
   and the final store.

3. **Utils.** Reusable `@triton.jit` helpers for 1D/2D offsets and masks
   (`get_1d_offset`, `get_2d_offset`, `get_1d_mask`, `get_2d_mask_from_prev`) and
   host-side interpreter debugging helpers (`breakpoint_if`, `print_if`,
   `check_tensors_gpu_ready`).

4. **Benchmark harness.** A deliberately thin, testable wrapper around
   `triton.testing.do_bench`. Converts one measured `ms` into GB/s (with % of the
   derived 624 GB/s peak) and/or TFLOP/s, and can write line plots to `results/`.

5. **Tests / oracles.** Reference implementations (usually computed in **fp32**)
   plus parametrized correctness sweeps, and a `__main__` block that races the
   kernel against a PyTorch baseline (SDPA, `torch.matmul`, eager).

## How they interact

There is no long-lived object graph or service. The interaction is per-call:
`test → wrapper → JIT kernel → device`, with the harness invoked separately to
*time* the same wrapper. Kernels do not call each other. `utils` and `harness`
are the only shared modules, and both are leaf dependencies.

---

# Data Flow

Using `matmul_w4a16` (the most involved kernel) as the worked example, and
attention/norm kernels as simpler variants.

## Quantized GEMM (`matmul_w4a16`) — offline + online

```
OFFLINE (host, PyTorch, done once per weight):
  fp16/bf16 weight W (K,N)
    │ quantize_int4_weights(W, group_size)
    ▼
  codes q (K,N) uint8 0..15  +  scales (K/G,N)  +  zeros (K/G,N) uint8
    │ pack_int4_into_int32(q)          (8 K-consecutive nibbles -> 1 int32)
    ▼
  packed b (K/8, N) int32   ← ~8x less weight bytes than 16-bit W

ONLINE (device, per matmul):
  activation a (M,K) 16-bit ─┐
  packed b, scales, zeros  ──┤ matmul_w4a16_packed_kernel[grid]
                             ▼
  for each K-block (= one quant group G):
     load a tile, load packed b tile
     unpack nibbles: (b >> [0,4,..,28]) & 0xF  ->  (G, BLOCK_N) codes
     dequant in fp32:  (code - zero) * scale   ->  cast to a.dtype
     acc = tl.dot(a, b_dq, acc)                 (WMMA, fp32 accumulator)
     ▼
  store acc.to(out.dtype)  ->  out (M,N)
```

The key data-flow insight the code encodes: `BLOCK_K` is **pinned to the
quantization group size `G`**, so each K-loop iteration is exactly one group and
the per-group `(scale, zero)` is a single row load. Dequant math is always fp32
(a signed subtract of the uint8 zero cannot underflow), then narrowed to the
activation dtype so both `tl.dot` operands match.

## Attention (`flash_attention_fwd`) — streaming state carry

```
Q,K,V (B,H,N,d) ──contiguous──> (B*H, N, d)   [flatten batch-head into grid axis 0's partner]
   grid = (ceil(N/BLOCK_r), B*H)
   per program = one (BLOCK_r, d_v) output tile:
     init running (m=-inf, l=0, o_acc=0)   [all fp32]
     for each KV block (capped at the diagonal when causal):
        S = (Q @ K^T) * scale ; mask
        m_new = max(m, rowmax(S))
        P = exp(S - m_new)
        alpha = exp(m - m_new)              [rebase old state onto new max]
        l = alpha*l + rowsum(P)
        o_acc = alpha*o_acc + P @ V
     O = o_acc / l  ->  store, then view back to (B,H,N,d_v)
```

## Memory-bound row ops (`RMSNorm`, `softmax`)

Input of arbitrary shape → `view(-1, N)` to 2D `(M, N)` → one program per row
(`BLOCK_SIZE=1`, empirically optimal on RDNA3) → load a `(1, BLOCK_N)` tile with
`BLOCK_N = next_power_of_2(N)` and masked out-of-range lanes → fp32 reduction →
normalized store → `view` back to the original shape.

The recurring theme: **compute in fp32, narrow only at store / `tl.dot`
boundaries, mask the ragged tail, and reduce per row.**

---

# Control Flow

The two workflows that matter are (1) developing/validating a kernel and (2)
timing it. Both are per-kernel and independent.

## Correctness workflow (the per-kernel loop, `plan.md` section 5)

```
1. read spec (plan.md phase)  +  reading (RESOURCES.md)
2. hand-write @triton.jit body + wrapper           [maintainer only]
3. pytest tests/test_<kernel>.py  until it matches the fp32 oracle
4. (if it has a model host) in-situ perplexity check   [Phase 5]
5. quick sanity benchmark (right ballpark?)  -> results/notes.txt
6. log the RDNA3 gotcha immediately (commit msg / dev log)
```

Rigorous, cross-comparable benchmarking is **deliberately deferred to Phase 6**
so every headline number shares one matured harness and one methodology. Per-kernel
benching against an evolving harness produces non-comparable numbers.

## Typical test execution path

```
pytest tests/test_flash_attention.py
  → parametrize over dtype × B × H × N × d_k × d_v
  → skipif no cuda/ROCm device
  → build random Q,K,V on "cuda"
  → ref = attention_oracle(...)        # fp32 truth, narrowed to input dtype
  → out = flash_attention_fwd(...)     # the kernel under test
  → assert relative Frobenius error < tol   (fp16: 1e-3, bf16: 1e-2)
```

## Typical benchmark execution path

```
python tests/test_flash_attention.py --B 8 --H 16 --N 2048 --d 64 [--causal]
  → benchmark(lambda: kernel(...), flops=...)   → BenchResult
  → benchmark(lambda: SDPA(...),   flops=...)   → BenchResult
  → print both; optionally plot_lines(...) into results/
```

`harness.benchmark` internally: lazily imports `triton` → `do_bench(fn)` returns
median **ms** → if `bytes_moved` given, derive GB/s + % peak; if `flops` given,
derive TFLOP/s → return a `BenchResult`. Throughput is *derived from the same
single `ms`*, so latency and throughput can never drift apart.

---

# Core Abstractions

| Abstraction | Where | Why it exists |
|---|---|---|
| **Wrapper / kernel pair** | every `kernels/*.py` | Separates the host launch contract (shape/dtype/grid) from the device computation. The wrapper is the "kernel contract." |
| **`BenchResult`** (dataclass) | `bench/harness.py` | One immutable measurement carrying `ms` always, and `gb_s`/`pct_peak`/`tflop_s` only for the metric that applies. Its `__str__` gives a readable one-line report. |
| **`benchmark(fn, *, bytes_moved, flops)`** | `bench/harness.py` | The single timing entry point. Enforces "one `ms`, many derived metrics." |
| **Derived peak-bandwidth anchor** | `bench/harness.py` | `PEAK_BANDWIDTH_GB_S ≈ 624` is *computed* from the GDDR6 spec (`19.5 Gbps × 256-bit / 8`), not hardcoded, so the roofline denominator is auditable. |
| **fp32 reference oracle** | each `tests/test_*.py` | The "truth." Computed in fp32 and narrowed, so the kernel's own accumulation order is *not* baked into the target (see w4a16 lesson). Deliberately not the speed baseline. |
| **Offset/mask helpers** | `utils/utils.py` | Reusable `@triton.jit` primitives (`get_1d_offset`, `get_2d_offset`, `get_1d_mask`, `get_2d_mask_from_prev`) so every kernel indexes and masks tiles the same way. |
| **Online-softmax running state `(m, l, acc)`** | `flash_attention.py` | The Phase 3 "one new concept": carry a running max, normalizer, and output accumulator across KV blocks so the `N×N` score matrix is never materialized. This state-carry skeleton is what Phases 4a-5 specialize. |
| **int4 quant/pack helpers** | `matmul_w4a16.py` | `quantize/dequantize_int4_weights` and `pack/unpack_int4_into_int32` define the weight format the kernel consumes; the dequant path is the correctness oracle. |

## How they relate

The wrapper/kernel pair is the atom. `utils` supplies its indexing primitives.
`harness` times it. `tests` proves it against an oracle. The abstractions are
intentionally shallow and shared — the depth is *inside* each kernel body, and
the sophistication accretes across phases (norm → GEMM → quantized GEMM →
attention state-carry → linear-attention chunk state → delta rule → gating).

---

# Important Files

| File | What it does |
|---|---|
| `plan.md` | **The canonical document.** The full phased pipeline (Phase 0→6), the correctness-then-characterization thesis, the honest-baseline guardrails, the RDNA3 risk register, and the hand-written-vs-scaffolded division of labor. Read this first. |
| `CLAUDE.md` | Operating rules for agents: the do-not-touch-the-GPU-stack guardrail, the kernel scope boundary, environment facts, benchmark conventions, and style. Overrides default behavior. `AGENTS.md` is a byte-identical copy for tools that read that filename. |
| `src/trkernels/bench/harness.py` | The benchmark harness: derived 624 GB/s anchor, `benchmark()`, unit-conversion helpers, `BenchResult`, and `plot_lines()`. The most infrastructure-critical scaffolded file. |
| `src/trkernels/utils/utils.py` | Kernel-side offset/mask helpers + host-side interpreter debug aids (`breakpoint_if`, `print_if`, `check_tensors_gpu_ready`, `cdiv`). |
| `src/trkernels/kernels/flash_attention.py` | Phase 3 forward attention with online softmax; the load-bearing skeleton for Phases 4-5. Supports causal/non-causal and `d_k != d_v`. |
| `src/trkernels/kernels/matmul_w4a16.py` | Phase 2 centerpiece: int4-weight GEMM with two kernels (unpacked and packed), full quant/dequant/pack/unpack host helpers, and the memory-traffic win that drives the decode story. |
| `src/trkernels/kernels/matmul.py` | Phase 2 dense 16-bit tiled GEMM; the `tl.dot`→WMMA substrate reused by the quantized and attention kernels. |
| `tests/test_harness.py` | CPU-only unit tests for the harness math (no GPU needed). Guards the ms→s conversion, decimal units, and the peak anchor. |
| `tests/test_flash_attention.py`, `tests/test_matmul_w4a16.py` | Representative test+bench files: fp32 oracle, parametrized sweeps, and a `__main__` benchmark CLI. |
| `phase3_flashattention_plan.md` | The concept-first + milestone plan for the attention kernel; the clearest single explanation of online softmax in the repo. |
| `w4a16_characterization.md` | The Phase 2 results writeup (gitignored): weight-traffic ratio, the compute-vs-memory crossover at ~M=64-128, and the honest "latency/occupancy-bound at M=1" caveat. |
| `results/notes.txt` | Running plain-text sanity numbers (RMSNorm ~445 GB/s, SwiGLU ~486 GB/s, attention ~24 vs ~15 TFLOP/s vs SDPA). |
| `pyproject.toml` | src-layout package config; `dependencies = []` on purpose (ROCm torch/triton come from AMD's index, not PyPI). Pytest `testpaths = ["tests"]`. |

> **Referenced-but-absent (inference).** `CLAUDE.md`/`AGENTS.md` mention
> `env_check.py` (a stack validator that must print `PASS`) and
> `scripts/bench_all.py`. Neither exists in the tree yet. These are scaffolding
> the docs anticipate but that has not been written; an early, safe contribution
> would be to create them.

---

# Dependency Graph

The layering is strict and shallow. Arrows mean "imports / depends on."

```
                       tests/test_*.py
                      /       |        \
                     /        |         \
        kernels/<kernel>   bench.harness   torch (oracle/baseline)
              |                 |
        utils.utils          triton (lazy import) + matplotlib (lazy)
              |
          triton, torch
```

- **Layer 0 (leaves):** `utils/utils.py` (imports only `triton`, `os`, IPython
  debugger) and `bench/harness.py` (imports `triton`/`matplotlib` *lazily* so the
  module imports without a GPU).
- **Layer 1:** `kernels/*.py` each import `triton`, `torch`, and the `utils`
  helpers. **Kernels do not import each other or the harness.**
- **Layer 2:** `tests/*.py` import the kernel under test, the harness, and
  `torch` for oracles/baselines.

Architectural consequences:

1. **No inter-kernel coupling.** Every kernel is independently replaceable; the
   only shared code is leaf-level (`utils`, `harness`).
2. **Harness imports cleanly on CPU.** Because `triton`/`matplotlib` are imported
   lazily, `tests/test_harness.py` runs the conversion math with no GPU.
3. **The package has zero declared runtime dependencies** (`pyproject.toml`),
   by design — the GPU stack is provided out-of-band by the ROCm wheels.

---

# Design Principles

Inferred from consistent patterns across the code and docs:

1. **Correctness before speed, characterization before optimization.** Kernels
   ship correct against an oracle first; heavy tuning is batched into Phase 6 so
   all numbers share one methodology.
2. **fp32 is the truth; 16-bit only at the matrix boundary.** Every kernel
   accumulates in fp32 and narrows to fp16/bf16 only at `tl.dot` operands and the
   final store. Oracles are computed in fp32 too, so the kernel's own rounding
   isn't baked into the target.
3. **Auditable, not magic, numbers.** The 624 GB/s peak is *derived* from the
   GDDR6 spec in code and unit-tested; benchmark conversions are isolated in
   testable pure functions precisely so the ms→s / decimal-unit mistakes cannot
   sneak in. (`plan.md` section 4.3: "reviewed, not trusted.")
4. **The wrapper is the contract.** Wrappers do the shape/contiguity/dtype
   enforcement and batch-flattening; kernels assume clean, contiguous, correctly
   strided inputs. `assert`-based preconditions are stated at the wrapper.
5. **Every kernel carries its own oracle and its own bench CLI.** Test files are
   dual-purpose (`pytest` + `__main__`), keeping validation and sanity-timing
   next to the kernel.
6. **RDNA3 realities are first-class, not afterthoughts.** Comments and defaults
   name WMMA, wave32, and the LDS budget explicitly (e.g. "multiples of 16 keep
   `tl.dot` on the 16×16×16 WMMA path"; "defaults are conservative for the RDNA3
   LDS budget; re-tune in Phase 6").
7. **Documentation-heavy kernels.** Kernels are documented with rich
   *docstrings* (matmul-style), not inline comments — a stated house style.
8. **Prose style.** No em-dashes; structured, enumerated prose; match
   reference-paper notation. (`CLAUDE.md` "Style".)

## The scope boundary (binding on AI assistants)

**The maintainer writes all kernel bodies.** Everything in
`src/trkernels/kernels/` — every `@triton.jit` function *and* its launch wrapper,
plus (later) the in-situ module-swap wiring — is hand-written by the maintainer,
because those are the point of the project. **Agents must not implement or fill
in kernel bodies, even when asked indirectly.** If a kernel is empty, leave it
empty. Agents may be asked to *talk through* an implementation. Agents *do*
scaffold everything else: `bench/`, `tests/` (scaffolding + oracles),
`env_check.py`, `scripts/`, plotting, repo plumbing, CI.

---

# Extension Points

Where new work is intended to go:

1. **New kernels → `src/trkernels/kernels/<name>.py`** (maintainer-written),
   following the wrapper+`@triton.jit`+docstring pattern and reusing `utils`
   helpers. The next kernels on the roadmap are the Phase 4-5 linear-attention
   family: `linear_attention_chunk`, `deltanet_chunk`, `gated_deltanet_chunk`.
2. **New tests/oracles → `tests/test_<name>.py`** (scaffoldable): an fp32 (or
   FLA-recurrent, for Phases 4b-5) oracle, a parametrized sweep, and a `__main__`
   bench CLI. Mirror `test_flash_attention.py` / `test_matmul_w4a16.py`.
3. **Harness features → `bench/harness.py`**, re-exported via `bench/__init__.py`.
   Keep new conversions as pure, CPU-testable functions covered by
   `test_harness.py`.
4. **The anticipated scaffolding gap:** create `env_check.py` (must print `PASS`
   before kernel work) and `scripts/bench_all.py` (the frozen-methodology sweep
   for Phase 6). Both are referenced by the docs but not yet present.
5. **In-situ integration (Phase 5):** a harness *around* the model (load,
   perplexity eval, per-layer shape extraction) is scaffoldable; the actual
   `nn.Module` swap wiring is maintainer-written.
6. **Parked extensions (do not start without an explicit go):** ARMOR
   block-diagonal kernel and the ARMOR 2:4 cross-platform contrast
   (`plan.md` section 8) — both gated on checkpoint access and scope.

## Evolution model

The repo grows by **accretion along `plan.md`'s phase chain**, each phase adding
exactly one new concept on top of the previous kernel's substrate:

```
P0 vector_add ─▶ P1 rmsnorm/softmax/swiglu ─▶ P2 matmul ─▶ w4a16
   ─▶ P3 flash_attention ─▶ P4a linear_attention_chunk
   ─▶ P4b deltanet_chunk ─▶ P5 gated_deltanet_chunk (+ in-situ Qwen3.5)
   ─▶ P6 freeze harness, characterize, optimize, FLA comparison, writeup
```

Status (per `plan.md` section 0a): **Phases 0-3 complete; Phase 4a partial
(naive done, fused kernel stubbed); Phase 4b in progress with kernels stubbed.**
For Phases 4b and 5, `deltanet_plan.md` supersedes `plan.md` and reorders the
work decode-first.

---

# Performance Considerations

## Roofline framing

- **Memory-bound kernels** (vector_add, RMSNorm, softmax, SwiGLU, and w4a16 in
  the decode regime): judged as a fraction of the **~624 GB/s** HBM peak, derived
  in `harness.py` from GDDR6 (19.5 Gbps/pin × 256-bit / 8). Reported Phase 1
  numbers land at ~445-486 GB/s (~70-78% of peak) — `notes.txt`.
- **Compute-bound kernels** (dense matmul, attention): judged in **TFLOP/s**
  against WMMA peak. Attention reports ~24 TFLOP/s vs ~15 for SDPA at
  `(B,H,N,d)=(8,16,2048,64)` (`notes.txt`).

## RDNA3-specific facts that shape every kernel (`plan.md` section 1)

1. **`tl.dot` → WMMA, not MFMA.** Lower matmul peak and different optimal tiling
   than CDNA/MI300. Tile dims are kept as **multiples of 16** to stay on the
   16×16×16 WMMA path.
2. **wave32.** A Triton "warp" is 32 lanes here; `num_warps` tuning differs from
   CUDA/wave64.
3. **Tighter LDS budget** than the A100/MI300 budgets public autotune configs
   assume. Block/chunk sizes must be re-tuned *downward*; the defaults
   (`BLOCK_r=BLOCK_c=64` for attention, 32×32 for w4a16, 64×64×32 for dense) are
   intentionally conservative and marked "re-tune in Phase 6."
4. **Compiler rough edges on gfx11** (register pressure, stack-frame limits in FA)
   → forward-only scope, cap block sizes, simplify before optimizing.
5. **16 GB VRAM** gates in-situ work: the Phase 5 target is the 4B Qwen3.5 member
   in BF16, not the 9B.

## Numerical / layout techniques used

- **Online (streaming) softmax** in attention: `O(N)` memory, never materializes
  the `N×N` scores; running-max rebasing (`alpha = exp(m_old - m_new)`) keeps it
  stable.
- **Causal short-circuiting:** a causal query block caps its KV loop at its own
  diagonal (skips fully-future blocks) and only masks the diagonal block; the
  `causal` flag is `constexpr` so the non-causal path specializes to a mask-free
  kernel.
- **In-kernel dequant with `BLOCK_K = group_size`:** one quant group per K-step,
  so `(scale, zero)` is a single row load; dequant in fp32 to avoid uint8
  underflow, then narrow.
- **Weight packing (w4a16):** 8 int4 codes per int32 → ~8× less *weight traffic*.
  This is the real win and is memory-, not FLOP-, motivated.
- **fp32 accumulators everywhere**, narrow only at `tl.dot` inputs and stores.
- **Batch flattening:** attention folds `(B, H)` into one grid axis; norm/softmax
  `view(-1, N)` so batch dims become rows. Inputs forced contiguous so the view
  is zero-copy with canonical strides.

## Documented bottleneck (w4a16, `w4a16_characterization.md`)

At M=1 the packed kernel realizes only ~1.6× of its 3.82× data advantage
(~93 GB/s, ~15% of peak): it is **latency/occupancy-bound, not
bandwidth-saturated**, because a fixed `BLOCK_M=32` wastes 31 of 32 rows. There
is a documented ~4× of bandwidth headroom for a decode-tuned small-M kernel
(Phase 6). The compute-vs-memory **crossover is ~M=64-128**: below it w4a16 wins
(memory-bound decode), above it dense wins (dequant ALU tax dominates).

## Concurrency model

GPU parallelism is expressed purely through the Triton launch **grid** (one
program per output tile / row-block / batch-head). There is no host-side
threading or async; each wrapper is a single synchronous launch. Benchmarks use
`triton.testing.do_bench` with its **L2 flush left on** for memory-bound GB/s, so
GB/s reflects cold DRAM, not a warm L2.

---

# External Dependencies

| Dependency | Why | Sourcing |
|---|---|---|
| **PyTorch** | Tensor allocation on device; fp32 reference oracles; the SDPA / `torch.matmul` / eager baselines. | AMD ROCm wheel (`2.9.1+rocm7.2.1`), from `repo.radeon.com`, **not PyPI**. |
| **Triton** | The kernel language and JIT; `tl.dot`→WMMA; `triton.testing.do_bench`. | AMD ROCm wheel (`3.5.1+rocm7.2.1`), **not PyPI**. |
| **pytest** | Correctness test runner. | Normal PyPI (`requirements.txt`). |
| **matplotlib** | Benchmark line plots (`Agg`, headless-safe). | Normal PyPI. |
| **numpy** | Numeric support. | Normal PyPI. |
| **einops** | Required by FLA. Pure Python, no compiled extensions, cannot shadow the GPU stack. | Normal PyPI. |
| **flash-linear-attention (FLA)** | Phase 4b-5 recurrent and chunkwise oracle, and the decode kernel to beat. Version 0.5.2, editable from the source checkout at `~/projects/flash-linear-attention`. **Integrated**: the compile scout is done and its ops run correctly on native gfx1101 (`tests/test_fla_parity.py`). | `pip install -e <checkout> --no-deps`, in the `trkernels` venv only. The `--no-deps` matters: FLA's `[cuda]`/`[rocm]`/`[cpu]` extras declare torch and triton, and must never be allowed to resolve. |
| **Qwen3.5 (4B) model** *(future)* | Phase 5 in-situ host: perplexity-unchanged validation + batch-1 decode. | Not yet integrated. Only GGUF quantizations are cached locally; the bf16 4B safetensors checkpoint is still an ~8 GB download. |

The split is deliberate and load-bearing: **the two GPU-stack packages must
never be reinstalled from PyPI**; the CPU-side tooling (`requirements.txt`) is
freely `pip`-installable.

---

# Build, Testing, and Execution

## Build / install

```bash
pip install -e .          # editable src-layout install -> `import trkernels`
pip install pytest matplotlib numpy   # CPU-side tooling only (requirements.txt)
# DO NOT pip install torch / triton  — they come from the ROCm wheels in ~/wheels/
```

`pyproject.toml` uses `setuptools` with `packages.find` over `src/`, and declares
**no runtime dependencies** on purpose.

### Environments

There are two working venvs, and they are not interchangeable:

| Venv | Contents | Use it for |
|---|---|---|
| `~/sam-poc` | ROCm torch/triton + `trkernels`. No FLA. | The original environment. Left untouched. |
| `~/venvs/trkernels` | Same ROCm wheels, built clean from `~/wheels/`, plus `einops` and editable FLA. | Everything DeltaNet: `tests/test_fla_parity.py` and both `scripts/bench_*gdn*` scripts need FLA. |

`~/venvs/trkernels` was built from `~/wheels/` by explicit file path so pip never
consults an index for torch, torchvision, or triton. `requirements-trkernels.txt`
is its pinned freeze.

One reason it was built fresh rather than cloned from `sam-poc`: `sam-poc` has
both `triton 3.5.1+rocm7.2.1` and `triton-rocm 3.7.1` registered, and the two
distributions claim the same `site-packages/triton/` directory. The 3.5.1 binary
is the one on disk and `import triton` reports it correctly, so the environment
works, but 44 files from the 3.7.1 install are orphaned in the tree. Reproducing
that `pip freeze` would reproduce the collision.

## Validate the stack

```bash
python env_check.py       # docs say this must print PASS before kernel work
```

> `env_check.py` is referenced by `CLAUDE.md` but has **never existed** in the
> tree or in git history. Treat "run env_check" as the intended gate and writing
> it as an open scaffolding task. In the meantime, `scripts/bench_gdn_baseline.py`
> prints the device name, architecture string, WGP count, and peak bandwidth
> anchor on startup, which covers most of what the gate was meant to confirm.

## Test

```bash
pytest                              # all tests (pyproject testpaths=["tests"])
pytest tests/test_<kernel>.py       # one kernel
pytest tests/test_harness.py        # CPU-only harness math, no GPU needed
```

- Correctness tests are parametrized over dtype × shape sweeps (incl. primes,
  non-powers-of-two, and `N` not divisible by the block) and **skip when no
  ROCm/cuda device is visible** (`torch.cuda.is_available()`).
- Tolerances are relative Frobenius error: fp16 `1e-3`, bf16 `1e-2` (bf16's
  7-bit mantissa is ~10× coarser).

## Run / benchmark

```bash
python tests/test_flash_attention.py --B 8 --H 16 --N 2048 --d 64 --causal
python tests/test_matmul_w4a16.py --plot --dtype bf16
python scripts/bench_all.py          # (docs-referenced; not yet present — inference)
```

Each test file's `__main__` block is a small benchmark CLI that races the kernel
against its PyTorch baseline and prints `BenchResult`s; some can emit plots into
`results/`.

## CI

`CLAUDE.md` lists CI as scaffoldable, but **no CI workflow is present**
(inference). It is an open infrastructure item.

---

# Architectural Decisions

Decisions that appear intentional, with the likely reasoning:

1. **src-layout editable package, tests import the installed package.** Forces the
   package to be importable exactly as consumers see it (`import trkernels`) and
   keeps the puzzle/interpreter venv cleanly separate. Reason: catch packaging
   mistakes early; isolate the validated ROCm env.
2. **No declared runtime deps in `pyproject.toml`.** Prevents any resolver from
   ever pulling `torch`/`triton` from PyPI and clobbering the ROCm wheels. This is
   the single highest-stakes environment invariant in the repo.
3. **Harness is a thin, unit-tested wrapper, not a framework.** The two mistakes
   it exists to prevent — ms-vs-seconds and binary-vs-decimal units — are exactly
   the ones that silently corrupt a roofline story. Lazy `triton`/`matplotlib`
   imports let the math be tested on CPU.
4. **Peak bandwidth is computed, not hardcoded.** Makes the roofline denominator
   auditable and tied to the actual card's spec.
5. **fp32 oracles instead of fp16 SDPA/library outputs as "truth."** Avoids baking
   a library's accumulation order into the correctness target; an order-independent
   fp32 reference is a cleaner oracle. SDPA/`matmul`/eager are used only as *speed*
   baselines.
6. **Benchmarking deferred to Phase 6.** Numbers must be batched under one frozen
   methodology to be cross-comparable; fresh *qualitative* notes are logged
   immediately (the split is explicit in `plan.md` section 5).
7. **Forward-only scope across Phases 3-5.** gfx11 lacks reliable backward paths
   for these attention stacks; forward is where the correct, useful, and
   defensible work is.
8. **Hand-written kernels, scaffolded everything else.** The kernels are the
   intellectual product and the learning goal; delegating them would defeat the
   purpose, while delegating infra protects the timeline.
9. **`constexpr` flags (`causal`, block/group sizes) for specialization.** Lets
   Triton compile a mask-free non-causal kernel and pin `BLOCK_K = group_size`,
   trading JIT variants for cleaner, faster device code.
10. **Batch dims flattened into the grid, inputs forced contiguous.** Keeps the
    kernel index math simple and the `view` zero-copy, at the cost of an occasional
    `contiguous()` copy on the host.

---

# Glossary

- **RDNA3 / gfx1101 / Navi 32** — AMD's consumer GPU architecture / the specific
  ISA target / the chip in the RX 7800 XT. "Native gfx1101" means no GFX override
  is used (a stronger, more honest claim than the historical gfx1100 override).
- **WMMA (Wave Matrix Multiply-Accumulate)** — RDNA3's matrix instruction that
  `tl.dot` lowers to. The consumer-GPU analogue of CDNA's **MFMA**; lower peak,
  different optimal tiling. 16×16×16 is the natural tile.
- **MFMA** — Matrix Fused Multiply-Add, the matrix core on CDNA (MI300). *Not*
  present on RDNA3; a key CUDA/CDNA-vs-RDNA3 difference.
- **wave32 / wavefront** — RDNA3 executes 32 lanes per wavefront; a Triton "warp"
  is 32 lanes here (vs wave64 on CDNA).
- **LDS (Local Data Share)** — RDNA3's on-chip scratchpad (the "shared memory"
  analogue). Tighter budget than A100/MI300, which forces smaller chunk/tile sizes.
- **HBM / GB/s peak (~624)** — off-chip memory bandwidth ceiling; here GDDR6 at
  19.5 Gbps/pin over a 256-bit bus. Memory-bound kernels are scored against it.
- **Roofline** — the honest absolute metric: a kernel's throughput as a fraction
  of the relevant peak (624 GB/s for memory-bound, WMMA peak for compute-bound).
- **Online / streaming softmax** — computing softmax incrementally over KV tiles
  while carrying `(m, l, acc)`, avoiding the `N×N` score matrix. The heart of
  FlashAttention.
- **`(m, l, acc)`** — the attention running state: row max, normalizer (sum of
  exps), and unnormalized output accumulator.
- **w4a16** — 4-bit **w**eights, 16-bit **a**ctivations. Weights are quantized +
  packed offline; dequant is fused into the GEMM. The win is *weight traffic*.
- **group_size (G) / scales / zeros** — affine int4 quantization is per-group along
  K: each contiguous group of `G` rows shares a `scale` and integer `zero`;
  `w ≈ (code − zero) × scale`. The kernel pins `BLOCK_K = G`.
- **SDPA** — `torch.nn.functional.scaled_dot_product_attention`; on ROCm it
  dispatches to the AOTriton FlashAttention path. The attention *speed* baseline.
- **AOTriton** — AMD's ahead-of-time-compiled Triton attention library; the
  "match-at-best" target on gfx1101 and what SDPA uses under the hood.
- **FLA (flash-linear-attention)** — the reference library for chunkwise linear
  attention / DeltaNet / Gated DeltaNet. Its **recurrent** form is the Phase 4b-5
  oracle; its chunk kernel is the Phase 6 comparison target. CUDA/CDNA-tuned, so
  beating it *on RDNA3* is a legitimate headline.
- **DeltaNet / delta rule** — linear-attention variant whose new primitive is the
  **WY representation / UT transform**: a per-chunk inverse of a lower-triangular
  matrix (a triangular solve). Phase 4b.
- **Gated DeltaNet (GDN)** — DeltaNet plus data-dependent decay/gating
  (`α_t` decay, `β_t` update). The Phase 5 capstone; ~3/4 of the token-mixing
  layers in the Qwen3.5 hybrid family.
- **Chunkwise linear attention** — computing linear attention in fixed-size chunks
  by carrying a **matrix** state `S` across chunks and splitting output into an
  intra-chunk (causal) part plus an inter-chunk (state-read) part. Phase 4a.
- **In-situ validation** — the strongest correctness claim: drop the kernel into
  the real model and show output quality (perplexity) is unchanged, rather than
  relying only on a synthetic unit oracle.
- **do_bench** — `triton.testing.do_bench`; returns **median milliseconds**, with
  an L2-flush option (kept **on** for cold-DRAM GB/s).
- **Qwen3.5 hybrid family** — the SOTA open model that interleaves GDN
  linear-attention layers with full-attention layers; the Phase 5 in-situ host
  (4B member in BF16 to fit the 16 GB budget).
```
