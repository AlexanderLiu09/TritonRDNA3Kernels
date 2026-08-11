# CLAUDE.md

## What this is
Triton GPU kernels for AMD RDNA3 (RX 7800 XT, native gfx1101),
building toward a forward-pass Gated DeltaNet kernel. See plan.md for the full
phase pipeline. 

## CRITICAL: do not touch the GPU stack
- PyTorch and Triton are installed from validated AMD ROCm wheels. They are NOT
  on PyPI. NEVER run `pip install torch`, `pip install triton`,
  `pip install pytorch-triton`, or `pip install -r requirements.txt` if it could
  pull any of those. Doing so destroys the validated ROCm environment.
- If you believe a dependency is missing, STOP and ask me. Do not install it.
- Never run pip/uv/conda install commands that affect torch or triton without
  my explicit say-so in that message.
-ROCm wheels (validated, source = AMD repo.radeon.com rocm-rel-7.2.1):
  saved in ~/wheels/
  torch       2.9.1+rocm7.2.1.lw.gitff65f5bc
  torchvision 0.24.0+rocm7.2.1.gitb919bd0c
  triton      3.5.1+rocm7.2.1.gita272dfa8
  source: https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/
  DO NOT rm these; they are not on any public PyPI index.
## Scope boundary: what you write vs what I write
- I will attempt to write all kernel bodies myself: everything in `src/trkernels/kernels/`,
  i.e. every `@triton.jit` function and its launch wrapper. Do NOT implement or
  fill in kernel bodies, unless asked directly, even if asked indirectly. If a kernel is empty, leave
  it empty unless I explicitly request a signature stub. I may ask you to talk/guide me through the implementation of a kernel.
- You scaffold infrastructure: `src/trkernels/bench/`, `tests/` (scaffolding and
  the torch/FLA reference oracles), `env_check.py`, `scripts/`, plotting, repo
  plumbing, CI.

## Environment facts
- Dual boot, currently native Ubuntu 24.04 (kernel 6.8), system ROCm 7.2.4
  (upgraded 2026-08-06 to match the WSL boot; benchmarks confirmed identical
  to the interim 7.2.1 numbers). The RX 7800 XT is device 0 via
  HIP_VISIBLE_DEVICES=0 in ~/.bashrc, which masks the Raphael iGPU (gfx1036).
  Kernel dispatch floor is ~7 us per launch.
- The other boot is WSL2 (also ROCm 7.2.4 userspace); GPU visibility there needs
  HSA_ENABLE_DXG_DETECTION=1 and dispatch costs ~14 us. Phase 0 was first
  measured there (results/phase0_gdn_baseline.md); the native re-run and
  comparison is results/phase0_native_rerun.md.
- Native gfx1101, no GFX override. RDNA3 means WMMA (not MFMA) and wave32.
- Interpreter/puzzle work lives in a SEPARATE venv. Do not mix it with this one.

## Repo layout
- `src/trkernels/{kernels,bench,utils}/`  (editable install, `import trkernels`)
- `tests/` at repo root (imports the installed package)
- `results/` for benchmark plots

## Environments
- `~/sam-poc` — the original venv (WSL boot only; it does not exist on the
  native Ubuntu boot). ROCm torch/triton + `trkernels`. No FLA.
- `~/venvs/trkernels` — same ROCm wheels, built clean from `~/wheels/`, plus
  `einops` and editable FLA 0.5.2. **Use this one for all DeltaNet work**: the
  parity tests and the GDN benchmarks import `fla`. Pinned in
  `requirements-trkernels.txt`.
- Never `pip install` anything into either venv that could pull torch or triton.
  FLA in particular must be installed with `--no-deps`, because its
  `[cuda]`/`[rocm]`/`[cpu]` extras declare both.

## How to run things
- Tests: `~/venvs/trkernels/bin/python -m pytest tests/test_<kernel>.py`
- FLA parity gate: `pytest tests/test_fla_parity.py`
- GDN baseline: `python scripts/bench_gdn_baseline.py`
- GDN tuning sweep: `python scripts/bench_fla_gdn_sweep.py`
- NOT WRITTEN YET, despite older references: `env_check.py` and
  `scripts/bench_all.py`. Neither has ever existed in git history. Until they
  do, `scripts/bench_gdn_baseline.py` prints the device, architecture string,
  WGP count, and bandwidth anchor on startup, which covers the stack check.
- On any stack change, clear ~/.triton/cache/**/*.autotune.json and re-elect with TRITON_PRINT_AUTOTUNING=1, recording the winners.

## Benchmark conventions (review these carefully when you write the harness)
- `triton.testing.do_bench` returns MILLISECONDS, not seconds.
- Memory-bound: GB/s, reported as a fraction of ~624 GB/s peak.
- Compute-bound: TFLOP/s.
- Use decimal units (1e9 for GB, 1e12 for TFLOP), not powers of two.
- do_bench's L2 flush should stay on for memory-bound GB/s to measure cold DRAM.

## Style
- No em-dashes. Structured, enumerated prose. Match reference-paper notation.