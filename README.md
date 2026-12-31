# Triton kernels for AMD RDNA3

Triton implementations of the recurrent Gated DeltaNet update and causal
convolution used in Qwen3.5-4B's 24 linear attention layers. The benchmarks
measure both kernel bandwidth and full-model decode latency on an
**AMD Radeon RX 7800 XT** (`gfx1101`).

## Implementation

- [Gated DeltaNet](src/trkernels/kernels/deltanet/delta_net_recurrent.py) updates
  a tile of the FP32 state across tokens. At Qwen3.5 dimensions, each pair of
  value heads shares one query head and one key head. The kernel supports
  optional Q/K normalization.
- [Causal convolution](src/trkernels/kernels/deltanet/delta_net_fused_conv.py)
  applies a width-four depthwise filter and optional SiLU to the combined QKV
  projection. Prefill seeds a rolling cache that decode updates one token at a time.
- [Qwen3.5 integration](src/trkernels/models/qwen35/) adapts the text model from
  Hugging Face Transformers 5.14.1 so the convolution and recurrence can be
  switched independently. The [tests](tests/) compare outputs and state against
  PyTorch references and Flash Linear Attention (FLA).

The [kernel directory](src/trkernels/kernels/) also includes standalone work on
matrix multiplication with dense and packed 4-bit weights, softmax, RMSNorm,
SwiGLU, attention, and vector addition.

## Measurements

**Single-token recurrence.** At batch 64, the custom kernel reached **465.4 GB/s**
of effective bandwidth versus **460.6 GB/s** for tuned FLA. At batch 32,
the custom kernel reached 396.2 GB/s versus 402.5 GB/s for FLA.
These are medians of three rounds at Qwen3.5 dimensions with eight warps,
eight value columns per tile, and in-kernel Q/K normalization disabled for both.

**Full-model decode.** With the same model code and attention settings, switching
both decode operations to the custom kernels reduced median time per token by
**0.52%** at 128 prompt tokens and **0.46%** at 2,048 in this run.

| Decode convolution | Decode recurrence | 128-token prompt | 2,048-token prompt |
|---|---|---:|---:|
| causal-conv1d | FLA | 34.521 ms | 37.149 ms |
| Triton (custom) | FLA | 34.467 ms | 37.118 ms |
| causal-conv1d | Triton (custom) | 34.364 ms | 37.027 ms |
| Triton (custom) | Triton (custom) | 34.343 ms | 36.978 ms |

All four rows use the adapted BF16 model at batch size 1, with experimental AOTriton
enabled. Prefill uses causal-conv1d and FLA throughout. Each trial replays 128
fixed tokens after prefill, excluding sampling and tokenization. The table shows
medians over five shuffled rounds with two warmups per workload.
[Per-trial timings](results/qwen35_decode.csv) cover all seven configurations,
including stock Transformers with the experimental flag off and on.

## Running the checks

Use a working ROCm environment with matching AMD PyTorch and Triton wheels.
The benchmark used Python 3.12, ROCm 7.2.4, PyTorch 2.9.1, Triton 3.5.1,
FLA 0.5.2, causal-conv1d 1.7.0, and Transformers 5.14.1.
The [environment snapshot](requirements-trkernels.txt) records the builds.

Run the kernel checks and bandwidth benchmark from the repository root.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_fla_parity.py \
  tests/test_delta_net_recurrent.py tests/test_delta_net_fused_conv.py
python scripts/bench_delta_net_recurrent.py --batch 8 32 64
```

For the model comparison, point to a local Qwen3.5-4B checkpoint containing
the configuration, tokenizer, and weights. The driver saves the individual
reports and summary under `results/qwen35_benchmark/`.

```bash
export TRKERNELS_QWEN35_MODEL_PATH=/path/to/Qwen3.5-4B
python scripts/bench_qwen35_matrix.py --seed 0
```

[Model verification](scripts/verify_qwen35.py) separately compares logits
and cache tensors against saved Transformers outputs. It reports KL divergence
and cache errors without imposing a numerical acceptance threshold.

The adapted [Qwen3.5 source](src/trkernels/models/qwen35/modeling_qwen3_5.py)
retains its upstream [Apache 2.0 license](src/trkernels/models/qwen35/LICENSE.transformers).
