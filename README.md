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

### Single-token recurrence

The custom kernel's median effective bandwidth was **within 2% of FLA** at
every power-of-two batch size from 1 to 64. At batch 64 it reached
**439.4 GB/s**, or 70.4% of the RX 7800 XT's 624 GB/s theoretical peak.

| Batch size | Custom (GB/s) | FLA (GB/s) | Difference vs. FLA |
|---:|---:|---:|---:|
| 1 | 198.8 | 200.2 | −0.70% |
| 2 | 247.2 | 242.6 | +1.88% |
| 4 | 275.1 | 278.6 | −1.23% |
| 8 | 283.5 | 286.7 | −1.10% |
| 16 | 299.4 | 297.2 | +0.75% |
| 32 | 375.8 | 377.6 | −0.46% |
| 64 | 439.4 | 433.7 | +1.31% |

FLA 0.5.2 fixes `num_warps=1` for its recurrent Gated DeltaNet kernel.
After a [manual warp sweep](scripts/bench_delta_net_recurrent.py), we launched
both kernels directly with eight warps and eight value columns per tile.
Both used the same synthetic BF16 inputs and FP32 state at Qwen3.5 dimensions,
with in-kernel Q/K normalization disabled.

The table reports medians over [30 paired rounds](results/gdn_recurrent_pairs.csv)
per batch size. Each round shuffled the batch sizes and alternated which kernel
ran first at each size. Percentages use the unrounded bandwidth medians.

### Full-model decode

With the same model code and attention settings, switching
both decode operations to the custom kernels reduced median time per token by
**0.52%** at 128 prompt tokens and **0.46%** at 2,048 in this run.

| Decode convolution | Decode recurrence | 128-token prompt | 2,048-token prompt |
|---|---|---:|---:|
| causal-conv1d | FLA | 34.521 ms | 37.149 ms |
| Triton (custom) | FLA | 34.467 ms | 37.118 ms |
| causal-conv1d | Triton (custom) | 34.364 ms | 37.027 ms |
| Triton (custom) | Triton (custom) | 34.343 ms | 36.978 ms |

All four rows use the adapted (`vendored`) BF16 model at batch size 1 with
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. Prefill uses causal-conv1d and
FLA throughout. The model calls FLA through its standard API with default
launch settings. Each trial replays 128 fixed tokens after prefill, excluding
sampling and tokenization. The table shows medians over five shuffled rounds
with two warmups per workload.

The [benchmark driver](scripts/bench_qwen35_matrix.py) controls two settings independently.

- `--model` selects the installed Transformers implementation (`stock`) or
  the adapted copy in this repository (`vendored`).
- `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` affects PyTorch's choice of
  scaled dot product attention backend in the full attention layers.
  In a [separate stock-model audit](scripts/audit_qwen35_stock_backends.py),
  PyTorch selected the math backend with the flag unset and FlashAttention
  with it set to `1`.

The [per-trial timings](results/qwen35_decode.csv) include both stock settings
and five vendored configurations with the flag set to `1`.

## Running the checks

Use a working ROCm environment with matching AMD PyTorch and Triton wheels.
The benchmark used Python 3.12, ROCm 7.2.4, PyTorch 2.9.1, Triton 3.5.1,
FLA 0.5.2, causal-conv1d 1.7.0, and Transformers 5.14.1.
The [environment snapshot](requirements-trkernels.txt) records the builds.

Run the kernel checks and a single warp sweep from the repository root.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_fla_parity.py \
  tests/test_delta_net_recurrent.py tests/test_delta_net_fused_conv.py
python scripts/bench_delta_net_recurrent.py --batch 1 2 4 8 16 32 64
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
