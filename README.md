# Triton kernels for AMD RDNA3

Work-in-progress Triton kernels for gfx1101 GPUs, with Qwen3.5 model integration.

## Model integration

- `src/trkernels/models/qwen35/`: vendored HF model and backend adapters.
- `src/trkernels/models/model_path.py`: local checkpoint path validation.
- `scripts/verify_qwen35.py`: capture stock HF outputs and compare the vendored model.
- `scripts/audit_qwen35_stock_backends.py`: observe installed stock HF dispatch.
- `src/trkernels/bench/harness.py`: shared individual-kernel timing utilities.

Full-model benchmarking supports stock and vendored models with warmup and repeated
trials across multiple prompt lengths, with a separate sequential comparison driver. Verification
records KL divergence and cache differences; successful completion is not a
numerical acceptance threshold. The stock audit records dispatch, not performance.

## Local model setup

Use the existing `~/venvs/trkernels` environment. Point to a downloaded model
snapshot directory containing `config.json`, tokenizer files, and weights:

```bash
export TRKERNELS_QWEN35_MODEL_PATH="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
```

For capture and the stock audit, `--model-path /path/to/checkpoint` overrides this
environment variable. Neither command downloads a model. Comparison defaults to
the model path saved in its reference manifest, with the same CLI override;
existing reference-environment compatibility checks still apply.

## Verification and dispatch audit

Capture requires a new reference directory. Existing captures can be reused for
comparison when their environment checks pass.

```bash
~/venvs/trkernels/bin/python scripts/verify_qwen35.py --self-test
~/venvs/trkernels/bin/python scripts/verify_qwen35.py capture --reference-dir results/qwen35_reference_new
~/venvs/trkernels/bin/python scripts/verify_qwen35.py compare --reference-dir results/qwen35_reference_new
~/venvs/trkernels/bin/python scripts/verify_qwen35.py compare --reference-dir results/qwen35_reference_new --decode-conv trkernels --decode-delta trkernels --output results/qwen35_trkernels_kl.json
~/venvs/trkernels/bin/python scripts/audit_qwen35_stock_backends.py
```

The audit loads installed HF without forcing its backends and writes
`results/qwen35_stock_backend_audit.json`. Existing reports are never overwritten;
use `--output` to select a new path. `--prompt-length` selects an exact token count,
followed by two fixed-token decode steps. Run it when checking stock dispatch,
especially after an environment change. For example:

```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/audit_qwen35_stock_backends.py --prompt-length 128 --output results/qwen35_stock_experimental_new.json
```

The September 16 experiment is documented in
[the AOTriton dispatch report](results/qwen35_aotriton_audit/report.md).

For a stock-only attention comparison against saved reference logits and caches:

```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/compare_qwen35_stock_attention.py --reference-dir results/qwen35_reference --output results/qwen35_stock_attention_new.json
```

This preserves automatic SDPA selection, records dispatch per forward, and permits
only the experimental-flag opt-in to differ from the reference environment.
It reports diagnostics without numerical acceptance thresholds. See the
[FlashAttention versus math comparison](results/qwen35_aotriton_audit/parity.md).

## Benchmark Increment 3A: stock and vendored trials

The shared loaders in `src/trkernels/models/qwen35/loading.py` retain the
verifier's checkpoint checks. Stock imports the installed HF class. No model
or kernel implementation is changed by the benchmark.

`src/trkernels/utils/bench_utils.py` holds the shared token workloads, JSON
writing, source hashing, environment metadata, and stock-backend checks used
by the benchmark and verification scripts.

Before timing, check the unpadded calling convention separately. Run each
command in a fresh process and use new output filenames for reruns:

```bash
env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/check_qwen35_padding_mask.py --output results/qwen35_benchmark/mask_equivalence_flash.json
env -u TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL ~/venvs/trkernels/bin/python scripts/check_qwen35_padding_mask.py --output results/qwen35_benchmark/mask_equivalence_math.json
```

This diagnostic compares all-ones versus omitted masks at 128 and 2,048 prompt
tokens plus two decode steps. It records logits/cache comparisons and attention
dispatch. Exit zero requires exact agreement and matching dispatch for this
narrow equivalence test; no timing claim is made.

Run unprofiled trials at both prompt lengths:

```bash
env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/bench_qwen35.py --model stock --prompt-lengths 128 2048 --decode-steps 128 --warmup-trials 2 --trials 5 --output results/qwen35_benchmark/stock_flash_128_2048.json
```

Set the model-path environment variable above or pass `--model-path`. The CLI
accepts multiple prompt lengths; its default is 128. Each workload runs two
warmups followed by five measured trials by default. Warmups are saved separately
and excluded from summaries. For a single smoke trial, use `--warmup-trials 0
--trials 1`; first-use compilation/initialization can affect that timing.
Use `env -u TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` instead of the opt-in above
for the baseline without experimental attention. Reports refuse overwrites and
identify incomplete/error runs. Local benchmark outputs are ignored by Git.

Select the vendored model and its decode backends with:

```bash
env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/bench_qwen35.py --model vendored --decode-conv trkernels --decode-delta trkernels --prompt-lengths 128 2048 --decode-steps 128 --warmup-trials 0 --trials 1 --output results/qwen35_benchmark/vendored_both_smoke.json
```

Vendored `--decode-conv` accepts `causal_conv1d` (default), `fla`, or `trkernels`;
`--decode-delta` accepts `fla` (default) or `trkernels`. Prefill is fixed to
causal-conv1d and FLA. Stock rejects either explicit override, including one
matching its current defaults, because these options configure only the vendored model.

The benchmark checks all four backend attributes on every vendored
linear-attention layer before timing. Reports record those settings, the model
class, and source hashes for the vendored model, adapters, and selected custom
kernels. These are configuration checks, not profiling evidence. Timing runs
remain unprofiled with automatic SDPA selection; dispatch audits and numerical
comparisons run separately. Smoke-test success establishes execution and cache
length checks, not numerical parity or a comparative speedup.

1. `prepare_inputs` repeats and slices the verifier's passage, with tensors and
   absolute positions allocated before timing. There is no chat template or padding.
2. Every `run_trial` starts with a fresh cache, times prefill, then carries the cache
   through single-token replay. Synchronization brackets each complete phase.
3. Final logit shape/finiteness and cache length are checked outside timing.
   A 128-token prompt plus 128 decode calls must leave 256 consumed tokens.
4. The report JSON saves each completed trial, raw durations, environment/source
   identifiers, and per-workload median/min/max summaries. Exact IDs live in an
   adjacent `.inputs.json` file referenced by filename and SHA-256. Decode tokens/s is
   derived from the median decode duration. Per-trial tokens/s means calls divided by elapsed seconds;
   it excludes sampling, tokenization, input preparation, and server overhead.

CPU checks:

```bash
~/venvs/trkernels/bin/python -m pytest -q tests/test_qwen35_benchmark.py
~/venvs/trkernels/bin/python scripts/verify_qwen35.py --self-test
```

## Benchmark Increment 3B: sequential comparison driver

Manual configuration remains available through `scripts/bench_qwen35.py`.
The separate driver launches fresh benchmark processes sequentially, using the
same Python interpreter. Inspect the full schedule without running a model or
creating output files:

```bash
~/venvs/trkernels/bin/python scripts/bench_qwen35_matrix.py --seed 0 --dry-run
```

Set `TRKERNELS_QWEN35_MODEL_PATH` as above or supply `--model-path`. The driver
automatically names a new experiment directory under `--output-root`, which
defaults to the repository's `results/qwen35_benchmark/`. The old `--output-dir`
option is removed. At a dedicated benchmark time, remove `--dry-run` to execute
the schedule. The driver does not schedule future runs or start background work.

Defaults are `--rounds 5 --prompt-lengths 128 2048 --decode-steps 128
--warmup-trials 2 --seed 0`. Each child receives `--trials 1`. Every round shuffles
a fresh copy of these seven configurations using one local seeded random-number
generator. The same seed reproduces configuration order; timestamped directory
names still change between invocations. Chance repeats across round boundaries
are allowed. The seed and exact execution order are saved in the manifest.

| Configuration | Model | Decode convolution | Decode recurrence | Experimental AOTriton |
|---|---|---|---|---|
| stock_default | stock | stock | stock | unset |
| stock_experimental | stock | stock | stock | enabled |
| vendored_baseline | vendored | causal_conv1d | fla | enabled |
| both_fla | vendored | fla | fla | enabled |
| custom_convolution | vendored | trkernels | fla | enabled |
| custom_recurrence | vendored | causal_conv1d | trkernels | enabled |
| both_custom | vendored | trkernels | trkernels | enabled |

The driver explicitly removes or enables the experimental environment flag for
each child before startup. It does not import PyTorch or initialize the GPU.
The default schedule has 35 processes and 70 measured workload records, giving
five measured trials per configuration per prompt length. Prefill stays fixed
to causal-conv1d and FLA for vendored runs; no profiling is enabled.

Each command and log path is printed before execution. Child stdout/stderr go to
a combined `.log`, alongside its `.json` report and `.inputs.json` companion.
An atomically updated version-2 `manifest.json` records settings, seed, scheduling
policy, driver source hash, execution order, commands, paths, return codes, and
completion status. The driver checks report completion, configuration, workload
and trial counts, and companion input hashes before continuing. All children
must have the same input hash for the shared workload. Failures or interrupts
stop the sequence and preserve earlier results; no automatic retry, resume, or
overwrite is performed. A return code of `null` means no child exit code was
obtained, for example on interruption or launch failure.

Keep output directories under `results/qwen35_benchmark/` so reports, manifests,
summaries, and logs are covered by the existing Git ignore rule.

At completion, the driver also saves `summary.json` in the experiment directory.
`build_summary` reads the completed child reports and aggregates their raw
measured trials by configuration and prompt length. It excludes warmups and
retains every completed measured trial, including slow ones. `summarize_trials`
calculates the median and min/max phase durations; decode ms/token and tokens/s
are derived from the median decode duration. Per-child summaries are not averaged.

The version-1 summary contains experiment settings, completion counts, relative
source-report paths with round numbers, and a `configurations` list. Each
configuration contains its backend settings and `cases`, with:

- `measured_trials`: number of measurements included.
- `prefill` and `decode`: median seconds, median milliseconds, and min/max milliseconds.
- Additional `decode` metrics: median ms/token, tokens/s, and min/max ms/token.
- `speedup_vs`: prefill and decode ratios against `stock_default`,
  `stock_experimental`, and `vendored_baseline`, computed as baseline median
  duration divided by candidate median duration. Values above 1 mean faster.

The summary is written using temporary-file replacement. Handled failures and
interruptions also produce a summary of validated completed children, marked
`complete: false`; speedups are `null` until the entire experiment completes.
An abrupt kill or power loss can prevent this final write; existing child reports
and manifest records remain the source data. Dry runs create no summary.
Observed min/max ranges are not confidence intervals, and numeric speedup ratios
alone do not establish a resolved performance improvement.

`build_summary(manifest, output_dir)` and `save_summary(manifest, output_dir)` can
also summarize existing version-2 manifests and version-3 child reports without
launching models. The summary records the aggregation script hash separately
from the original driver hash in the manifest. Raw reports are never rewritten.

### Output layout and input companions

One experiment timestamp is captured in local Pacific time
(`America/Los_Angeles`, observing PDT/PST). New reports and manifests use
`created_at` with a numeric offset, `timezone`, and `timezone_abbreviation`;
they no longer write `created_utc`. Directory names include microseconds and the
abbreviation. Existing directories/files are never overwritten, including a
timestamp collision. Dry runs print proposed paths but create nothing.

```text
results/qwen35_benchmark/
  test_2026-09-21_14-30-05.123456_PDT/
    manifest.json
    summary.json
    stock_math/
      round_01.json
      round_01.inputs.json
      round_01.log
      ...
    stock_AO/
    vendored_causal_conv1d_fla_AO/
    vendored_fla_fla_AO/
    vendored_trkernels_fla_AO/
    vendored_causal_conv1d_trkernels_AO/
    vendored_trkernels_trkernels_AO/
```

Vendored folder names give decode convolution followed by decode recurrence.
`_AO` means experimental AOTriton enabled; `_math` names the flag-unset baseline
based on the existing audit. These names do not force or independently verify
attention dispatch. Automatic SDPA selection is unchanged.

Version-3 result JSONs keep case names, `prompt_tokens`, `decode_calls`, raw
warmup/measured records, summaries, and provenance. Token arrays are stored once
before model loading in a version-1 companion payload containing only
`format_version` and `cases` with `name`, `prompt_ids`, and `continuation_ids`.
The main report's `inputs` object records the relative companion filename in
`path` and the file hash in `sha256`. Keep the report and companion together
when moving them. Both files are protected against overwrites.

Manual runs keep `--output`: for `--output example.json`, the benchmark also
creates `example.inputs.json`. Old result files are not migrated. Timing uses
the same elapsed-time clock and unchanged trial function.

The added both-FLA execution smoke test can be run independently:

```bash
env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 ~/venvs/trkernels/bin/python scripts/bench_qwen35.py --model vendored --decode-conv fla --decode-delta fla --prompt-lengths 128 2048 --decode-steps 128 --warmup-trials 0 --trials 1 --output results/qwen35_benchmark/both_fla_smoke.json
```

Driver tests use simulated matrix children and harmless CPU-only subprocesses
to check import isolation and interruption cleanup. They never launch model
benchmarks:

```bash
~/venvs/trkernels/bin/python -m pytest -q tests/test_qwen35_matrix.py tests/test_qwen35_benchmark.py tests/test_benchmark_reports.py
```
