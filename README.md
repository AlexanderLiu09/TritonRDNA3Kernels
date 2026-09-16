# Triton kernels for AMD RDNA3

Work-in-progress Triton kernels for gfx1101 GPUs, with Qwen3.5 model integration.

## Model integration

- `src/trkernels/models/qwen35/`: vendored HF model and backend adapters.
- `src/trkernels/models/model_path.py`: local checkpoint path validation.
- `scripts/verify_qwen35.py`: capture stock HF outputs and compare the vendored model.
- `scripts/audit_qwen35_stock_backends.py`: observe installed stock HF dispatch.
- `src/trkernels/bench/harness.py`: shared individual-kernel timing utilities.

The new full-model benchmarking suite remains future work. Verification records
KL divergence and cache differences; successful completion is not a numerical
acceptance threshold. The stock audit records dispatch, not performance.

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
