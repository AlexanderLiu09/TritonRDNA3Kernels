# Triton kernels for AMD RDNA3

Work-in-progress Triton kernels for gfx1101 GPUs, with Qwen3.5 model integration.

## Model integration

- `src/trkernels/models/qwen35/`: vendored HF model and backend adapters.
- `src/trkernels/models/model_path.py`: local checkpoint path validation.
- `scripts/verify_qwen35.py`: capture stock HF outputs and compare the vendored model.
- `scripts/audit_qwen35_stock_backends.py`: observe installed stock HF dispatch.
- `src/trkernels/bench/harness.py`: shared individual-kernel timing utilities.

Full-model benchmarking supports stock-model warmup and repeated trials across
multiple prompt lengths. Vendored comparisons are the next increment. Verification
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

## Benchmark Increment 2: repeated stock trials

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

1. `prepare_inputs` repeats and slices the verifier's passage, with tensors and
   absolute positions allocated before timing. There is no chat template or padding.
2. Every `run_trial` starts with a fresh cache, times prefill, then carries the cache
   through single-token replay. Synchronization brackets each complete phase.
3. Final logit shape/finiteness and cache length are checked outside timing.
   A 128-token prompt plus 128 decode calls must leave 256 consumed tokens.
4. JSON saves each completed trial, exact IDs, raw durations, environment/source
   identifiers, and per-workload median/min/max summaries. Decode tokens/s is
   derived from the median decode duration. Per-trial tokens/s means calls divided by elapsed seconds;
   it excludes sampling, tokenization, input preparation, and server overhead.

CPU checks:

```bash
~/venvs/trkernels/bin/python -m pytest -q tests/test_qwen35_benchmark.py
~/venvs/trkernels/bin/python scripts/verify_qwen35.py --self-test
```
