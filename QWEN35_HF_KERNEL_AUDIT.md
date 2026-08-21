# Part 1: Kernel Resolution Audit and Launch Census, Stock HF Qwen3.5-4B on gfx1101

Task brief for Claude Code. Execute as written. Where this document and repo-level
`CLAUDE.md` / `AGENTS.md` conflict, the repo files win.

This is Part 1 of the Day 0 baseline work (see `DAY0_BASELINE_TRACE.md` for the
full design). Part 1 answers "what does stock HF actually execute on this card"
using measurements that are robust to a non-idle desktop. Part 2 (throughput
benchmarks E4/E5 and the FLA-forced Arm B) runs later under a quiet-system
protocol and is OUT OF SCOPE here.

## 1. Context

1. This repo replaces the GDN (gated DeltaNet) kernels inside Qwen3.5-4B with
   hand-written Triton kernels and benchmarks batch-1 decode on an AMD RX 7800 XT
   (RDNA3, gfx1101). Before any comparative benchmark, we must pin what the
   *stock* HuggingFace model actually executes on this machine.
2. In `transformers` `modeling_qwen3_5.py`, the causal conv
   (`causal_conv1d_update`, `causal_conv1d_fn`) and the delta rule
   (`torch_recurrent_gated_delta_rule`, `torch_chunk_gated_delta_rule`) are
   wrapped in `@use_kernel_func_from_hub_with_fallback(...)`. On CUDA datacenter
   GPUs these resolve to prebuilt fused kernels from the HF kernels hub. On
   consumer gfx1101 we expect resolution to fail silently, in which case stock
   runs pure-torch fallbacks: the decode conv becomes roughly cat + in-place copy
   + `F.conv1d` + SiLU + dtype casts (about 4 to 6 launches per GDN layer per
   step), and the delta rule may run as a pure PyTorch recurrence.
3. Part 1 produces the evidence: which implementations execute, verbatim kernel
   names, and the per-step launch census. It produces NO performance numbers.

## 2. Objectives

Answer with evidence (kernel names from traces, installed-file paths and line
numbers):

1. Which conv implementation executes at decode: a fused hub kernel or the torch
   fallback? How many launches per GDN layer does the conv region take?
2. Which delta-rule implementation executes at decode: a hub/FLA Triton kernel or
   the pure-torch fallback? How many launches per GDN layer?
3. How many total kernel launches per single-token decode step, end to end, and
   what do the 8 full-attention layers dispatch to under SDPA?
4. Best effort (E3): a provisional per-step time-composition table, clearly
   labeled as measured on a non-idle system.

## 3. Boundaries and standing rules

1. Do NOT write or modify any Triton kernel code. Do not touch `kernels/`,
   `gdn_decode.py`, `gdn_oracles.py`, or any kernel body. Standing repo rule:
   never write the DeltaNet triangular substitution solve kernel in any form.
2. Do NOT benchmark or reference Alexander's kernels. Baseline-only, no
   comparative claims.
3. Produce NO tok/s or throughput numbers of any kind in this task. Traced runs
   are for names, counts, and (provisionally) composition. Do not write
   `time_decode.py` or `arm_b_patch.py`; those belong to Part 2.
4. Do NOT let pip resolve `torch`, `triton`, or `torchvision` from PyPI under any
   circumstances. The validated stack is file-pinned wheels in `~/wheels/`
   (torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1, torchvision 0.24.0+rocm7.2.1,
   cp312). If any install step would touch these three packages, abort that step
   and record it.
5. No autotuning, no config sweeps, no optimization work.
6. Soft timebox: half a day. If any single blocker exceeds ~45 minutes, stop and
   write up the blocker instead of working around it silently.

## 4. Environment capture

1. Native Ubuntu boot, ROCm 7.2.4, `HIP_VISIBLE_DEVICES=0`. No
   `HSA_OVERRIDE_GFX_VERSION` is set and none may be added.
2. Write `bench/Qwen35_HF_test/capture_env.py` producing
   `results/Qwen35_HF_test/env.json` with: `torch.__version__`,
   `torch.version.hip`, `torch.cuda.get_device_name(0)`, `triton.__version__`,
   `transformers.__version__`, installed FLA version and git commit (expected:
   local editable clone, v0.5.2 at 9c8e42e), whether the `kernels` package is
   importable, `rocminfo` gfx target, `rocm-smi` clock/temp/utilization snapshot,
   and the HF snapshot revision hash of the downloaded model.
3. Record desktop state honestly, since this run is not under the quiet
   protocol: output of `glxinfo -B | grep -i renderer` (which GPU renders the
   desktop) and a note that a graphical session was active. This context rides
   along with the provisional E3 numbers.
4. Pin the installed modeling file. Import
   `transformers.models.qwen3_5.modeling_qwen3_5`, record `__file__`, and grep
   that file (not any GitHub copy) for the four
   `use_kernel_func_from_hub_with_fallback` decorators; record their line
   numbers. All conclusions reference the installed file. If the model type
   `qwen3_5` is absent from the installed transformers, STOP and report the
   installed version. Do not upgrade transformers.
5. Model: `Qwen/Qwen3.5-4B`, bf16, single GPU. Pre-download with
   `huggingface_hub.snapshot_download` and record the revision hash. Roughly
   8 GB; confirm free disk and free VRAM (via `rocm-smi`) before loading. Load
   with `dtype=torch.bfloat16`, `attn_implementation="sdpa"` (record
   `model.config._attn_implementation`), on `cuda:0`.
6. Derive layer structure from config, never hardcode: read
   `config.layer_types`, print the set of distinct values, count GDN vs
   full-attention layers. Expected 32 layers in a 3:1 pattern (24 GDN, 8
   attention); the config is the source of truth. Confirm no MTP/draft head
   participates in the standard `forward`; record the relevant config fields.

## 5. Experiments

### E1: Implementation resolution audit (static + runtime)

1. Before any forward pass, print each of the four wrapped functions
   (`causal_conv1d_update`, `causal_conv1d_fn`,
   `torch_recurrent_gated_delta_rule`, `torch_chunk_gated_delta_rule`): repr and
   `__module__`.
2. Run one prefill and one decode step, then print them again (hub resolution
   may be lazy; the first snapshot can lie). Record both snapshots.
3. Record whether the `kernels` package is installed. If not, note that hub
   resolution is impossible by construction and the fallbacks are guaranteed.
   Optionally, only if trivial: `pip install kernels --no-deps` and repeat steps
   1 and 2 to test whether any gfx1101 build resolves. If this install attempts
   to pull torch/triton/torchvision, abort it per Section 3.4. Expected result
   either way: fallback.
4. E2's trace is ground truth over this introspection if they disagree.

### E2: Kernel-launch census (traced decode)

1. Write `bench/Qwen35_HF_test/trace_decode.py`: manual decode loop, not
   `generate()`. Contract: fixed hardcoded prompt of about 64 tokens, tokenize,
   single prefill forward with `use_cache=True`, then exactly `--decode-steps N`
   single-token cached forwards, greedy argmax, batch size 1, fixed
   `torch.manual_seed`. Pass `past_key_values` through; the first forward
   constructs the hybrid cache.
2. Per-step launch count by two-run differencing, which is robust to prefill,
   Triton JIT compilation, and desktop load because it uses no timestamps: trace
   one run with `--decode-steps 8` and one with `--decode-steps 24` under
   `rocprofv3 --kernel-trace --stats --output-format csv -d results/Qwen35_HF_test/raw/run8 -- python bench/Qwen35_HF_test/trace_decode.py --decode-steps 8`
   (likewise `run24`). Then
   `kernels_per_step = (total_kernels_24 - total_kernels_8) / 16`. This should
   be near-integer; if not, investigate and explain before proceeding.
3. Write `bench/Qwen35_HF_test/parse_trace.py` to segment the 24-step trace into
   per-step periods: detect the repeating step boundary via the periodic
   recurrence of a distinctive once-per-step kernel (lm_head GEMM or the
   embedding gather; pick whichever is unambiguous in this trace), then
   aggregate over the last 16 periods. Cross-check the per-period kernel count
   against the differencing result; both numbers go in the report.
4. Within one steady-state step, record verbatim kernel-name evidence for:
   (a) the conv region of one GDN layer: either a single fused
   causal-conv-update-style kernel, or the fallback signature, a cat/copy/conv/
   SiLU cluster of aten and MIOpen names; (b) the delta-rule region: either one
   Triton kernel with a fused_recurrent/gated_delta-style name, or a spray of
   small aten elementwise and matmul kernels; (c) the attention layers' SDPA
   dispatch target (AOTriton FlashAttention kernel name, or fallback math path).
   Note: rocprofv3 traces only the profiled process, so desktop GPU work cannot
   appear as rows; names and counts here are clean regardless of system load.

### E3 (best effort, provisional): time composition

1. From the last-16-step window of the 24-step trace, classify kernels by regex
   on name into buckets: GEMM/hipBLASLt (projections, MLP, lm_head), attention,
   conv region, delta-rule region, norms/elementwise/casts, unclassified. Keep
   the regex table in `parse_trace.py`; report the unclassified share and refine
   the table if it exceeds 10% of step time.
2. Output per bucket: microseconds per step, percent of step, launch count, into
   `results/Qwen35_HF_test/summary.json` and the report.
3. Label every duration-derived figure in the report with: "Provisional:
   measured on a non-idle desktop; durations and percentages are subject to
   bandwidth and CPU contention and will be re-measured under the quiet protocol
   in Part 2. Kernel names and launch counts are load-robust and final." The
   regex bucket table itself is a durable artifact that Part 2 reuses.

## 6. Methodology rules

1. Fixed seed, fixed prompt, greedy only, batch size 1 everywhere.
2. No throughput numbers. If a stakeholder-facing sentence needs a speed figure,
   it does not come from this task.
3. Every claim cites evidence: a trace CSV path plus kernel names, or the
   installed file path plus line numbers.
4. Environment disclosure line for the report: "Audited on a single AMD Radeon
   RX 7800 XT (RDNA3, gfx1101, 16 GB GDDR6), native Ubuntu, ROCm 7.2.4, torch
   2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1, native gfx1101 target, no
   HSA_OVERRIDE_GFX_VERSION. Non-idle desktop; see env.json for session state."

## 7. Deliverables

```
bench/Qwen35_HF_test/
  capture_env.py
  trace_decode.py
  parse_trace.py
results/Qwen35_HF_test/
  env.json
  raw/                  # rocprofv3 CSVs, both runs
  summary.json          # counts, buckets, evidence pointers
  KERNEL_AUDIT.md       # Part 1 findings report
```

`KERNEL_AUDIT.md` must contain, in order:

1. Environment table (from env.json) and the disclosure line, including desktop
   renderer state.
2. Resolution findings: what conv and delta rule actually execute, with
   evidence (installed-file lines, E1 reprs before/after first forward, E2
   kernel names).
3. The launch census: kernels per step total (differencing result and
   per-period cross-check); per GDN layer, conv-region count and delta-region
   count; attention dispatch target.
4. Provisional composition table from E3, carrying the provisional label.
5. Implications paragraph, strictly factual: which implementation Alexander's
   conv kernel will be compared against, and whether Part 2's Arm B (FLA-forced
   delta rule) is needed because the stock delta rule fell back.
6. Open anomalies, if any, each with evidence.
7. A "Deferred to Part 2" list: E4 Arm A tok/s, E5 Arm B patch + parity gate +
   tok/s, quiet-system protocol, re-measurement of E3 durations.

## 8. Acceptance checklist

1. Objectives 1 to 3 answered with attached evidence; objective 4 delivered or
   explicitly recorded as skipped with reason.
2. `kernels_per_step` from differencing is near-integer and consistent with the
   per-period segmentation.
3. Verbatim kernel names recorded for conv region, delta-rule region, and
   attention dispatch.
4. No throughput numbers anywhere in the deliverables.
5. No modifications outside `bench/Qwen35_HF_test/` and
   `results/Qwen35_HF_test/`. Pinned torch/triton/torchvision untouched.
6. `KERNEL_AUDIT.md` complete per Section 7 and readable standalone.

## 9. Stop conditions

Stop, write up state and blocker in `results/Qwen35_HF_test/KERNEL_AUDIT.md`
(partial), and do not improvise past any of these:

1. `qwen3_5` model type absent from installed transformers.
2. Any pip step that would resolve torch, triton, or torchvision.
3. rocprofv3 crash or hang. Fallback allowed: `torch.profiler` kernel events for
   the launch census, clearly recorded as the substitute tool. If both fail,
   stop.
4. OOM or driver instability while loading or decoding (check free VRAM first;
   a non-idle desktop may hold VRAM).
