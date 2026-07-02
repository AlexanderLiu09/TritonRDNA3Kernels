import torch
from trkernels.kernels.matmul_w4a16 import (quantize_int4_weights, 
                                            dequantize_int4_weights,
                                            matmul_w4a16,
                                            pack_int4_into_int32,
                                            unpack_int32_into_int4,
                                            matmul_w4a16_packed)
from trkernels.kernels.matmul import matmul
from trkernels.bench.harness import benchmark, plot_lines
import pytest
import argparse

_DTYPE_BYTES = 2  # fp16 and bf16 are both 2 bytes

DTYPES = [torch.float16, torch.bfloat16]

def dequant_matmul_oracle(a: torch.Tensor, b_q: torch.Tensor,
                          scales: torch.Tensor, zeros: torch.Tensor,
                          group_size: int):
    b_dq = dequantize_int4_weights(b_q, scales, zeros, group_size)
    # fp32-accumulate, then narrow to a's dtype to mirror the kernel (fp16 or bf16).
    return (a.float() @ b_dq.float()).to(a.dtype)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [(256, 256), (512, 1024), (2048, 1024), (4096, 4096)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_quant_dequant_helpers(size, dtype):
    w = torch.randn(size, dtype=dtype, device="cuda")
    q, scales, zeros = quantize_int4_weights(w, 128)
    w_dq = dequantize_int4_weights(q, scales, zeros, 128)

    # Per-element error is bounded by ~scale/2; the slack absorbs the 16-bit rounding
    # of the stored scale and the dequant product (bf16's 7-bit mantissa is coarser).
    slack = 5e-3 if dtype == torch.float16 else 5e-2
    err = (w.float() - w_dq.float()).abs().max()
    assert err <= 0.5 * scales.max() + slack
    assert err > 0.01 * scales.max()

@pytest.mark.parametrize("size", [(256, 256), (512, 1024), (2048, 1024), (4096, 4096)]) 
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_pack_unpack_helpers(size):
    q = torch.randint(low=0, high=16, size=size, device="cuda", dtype=torch.uint8)
    q_unpacked = unpack_int32_into_int4(*pack_int4_into_int32(q))
    torch.testing.assert_close(q_unpacked, q)

    
# bf16's 7-bit mantissa (vs fp16's 10) makes the Frobenius error ~8x coarser.
def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M, N, K, G", [(64, 64, 64, 64), (128, 256, 512, 128), (255, 257, 128, 64),
                                        (384, 384, 384, 64), (4096, 4096, 4096, 128)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_w4a16(M, N, K, G, dtype):
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)

    b_q, scales, zeros = quantize_int4_weights(b, G)
    torch_spec_out = dequant_matmul_oracle(a, b_q, scales, zeros, G)
    triton_kernel_out = matmul_w4a16(a, b_q, scales, zeros, G)

    err = torch.norm((triton_kernel_out - torch_spec_out).float()) / torch.norm(torch_spec_out.float())
    assert err < _frobenius_tol(dtype)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M, N, K, G", [(64, 64, 64, 64), (128, 256, 512, 128), (255, 257, 128, 64),
                                        (384, 384, 384, 64), (4096, 4096, 4096, 128)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_matmul_w4a16_packed(M, N, K, G, dtype):
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    b = torch.randn((K, N), device="cuda", dtype=dtype)

    b_q, scales, zeros = quantize_int4_weights(b, G)
    b_q_packed, _, _ = pack_int4_into_int32(b_q)

    torch_spec_out = dequant_matmul_oracle(a, b_q, scales, zeros, G)
    triton_kernel_out = matmul_w4a16_packed(a, b_q_packed, scales, zeros, G)

    err = torch.norm((triton_kernel_out - torch_spec_out).float()) / torch.norm(torch_spec_out.float())
    assert err < _frobenius_tol(dtype)


# --------------------------------------------------------------------------- #
# Milestone 4: benchmark + weight-traffic characterization.
#
# Two things get reported:
#   1. Weight traffic (static): int4-packed weight + metadata vs a dense 16-bit
#      weight. This is the resource w4a16 exists to shrink.
#   2. Throughput (timed): w4a16 vs the plain 16-bit GEMM (trkernels matmul) in two
#      regimes. Square is compute-bound (w4a16 pays a dequant tax on TFLOP/s); the
#      skinny-M decode regime is memory-bound (reading 4-bit weights is the win,
#      seen in ms, not TFLOP/s).
# --------------------------------------------------------------------------- #
def weight_traffic_report(K: int, N: int, group_size: int, tag: str):
    """Print the int4-packed weight footprint vs a dense 16-bit weight (untimed)."""
    n_groups = K // group_size
    dense_bytes = K * N * _DTYPE_BYTES               # fp16/bf16 weight
    packed_bytes = (K // 8) * N * 4                  # 8 int4 codes per int32
    scales_bytes = n_groups * N * _DTYPE_BYTES       # one 16-bit scale per group/col
    zeros_bytes = n_groups * N * 1                   # one uint8 zero per group/col
    total = packed_bytes + scales_bytes + zeros_bytes
    ratio = dense_bytes / total
    overhead = (scales_bytes + zeros_bytes) / total

    print(f"[weight traffic] K={K} N={N} G={group_size} dtype={tag}")
    print(f"  dense 16-bit weight : {dense_bytes / 1e6:8.2f} MB")
    print(f"  int4 packed + meta  : {total / 1e6:8.2f} MB "
          f"(codes {packed_bytes / 1e6:.2f} + scales {scales_bytes / 1e6:.2f} "
          f"+ zeros {zeros_bytes / 1e6:.2f})")
    print(f"  traffic ratio       : {ratio:.2f}x  (metadata overhead {overhead * 100:.1f}%)")


def _prepare_weight(K: int, N: int, group_size: int, dtype):
    """Quantize + pack a random (K, N) weight once for reuse across M sweeps."""
    w = torch.randn((K, N), device="cuda", dtype=dtype)
    q, scales, zeros = quantize_int4_weights(w, group_size)
    packed, _, _ = pack_int4_into_int32(q)
    return w, packed, scales, zeros


def bench_w4a16(M, w, packed, scales, zeros, group_size, dtype):
    """Time w4a16 (packed) vs the dense 16-bit GEMM at (M, N, K), same flops."""
    K, N = w.shape
    a = torch.randn((M, K), device="cuda", dtype=dtype)
    flops = 2 * M * N * K
    r_w4a16 = benchmark(lambda: matmul_w4a16_packed(a, packed, scales, zeros, group_size), flops=flops)
    r_dense = benchmark(lambda: matmul(a, w), flops=flops)
    print(f"  M={M:<5} N={N} K={K}  w4a16: {r_w4a16}  |  16-bit: {r_dense}")
    return r_w4a16, r_dense


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "both"], default="both")
    parser.add_argument("--plot", action="store_true",
                        help="write the M-sweep latency crossover plot to results/")
    args = parser.parse_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    dtypes = list(dtype_map.values()) if args.dtype == "both" else [dtype_map[args.dtype]]

    for dtype in dtypes:
        tag = "fp16" if dtype == torch.float16 else "bf16"
        print(f"\n================ w4a16 benchmark [{tag}] ================")
        weight_traffic_report(args.K, args.N, args.group_size, tag)

        # Regime 1: square -> compute-bound. Expect w4a16 TFLOP/s <= dense (the
        # dequant tax); w4a16 is not a FLOP win.
        print("\n[square / compute-bound]  (compare TFLOP/s)")
        w_sq = _prepare_weight(args.K, args.N, args.group_size, dtype)
        bench_w4a16(args.M, *w_sq, args.group_size, dtype)

        # Regime 2: skinny-M -> decode / memory-bound (N=K), where reading 4-bit
        # weights instead of 16-bit is the win. Compare ms, not TFLOP/s.
        print(f"\n[skinny-M / memory-bound, N=K={args.N}]  (compare ms)")
        w_sk = _prepare_weight(args.N, args.N, args.group_size, dtype)
        # With --plot the sweep below already covers these M's, so don't double-run.
        if not args.plot:
            for M in (1, 16, 64, 256):
                bench_w4a16(M, *w_sk, args.group_size, dtype)

        if args.plot:
            Ms = [1, 4, 16, 64, 256, 1024, 4096]
            w4a16_ms, dense_ms = [], []
            for M in Ms:
                r_w, r_d = bench_w4a16(M, *w_sk, args.group_size, dtype)
                w4a16_ms.append(r_w.ms)
                dense_ms.append(r_d.ms)
            path = plot_lines(
                Ms,
                {"w4a16 (int4 packed)": w4a16_ms, "dense 16-bit": dense_ms},
                filename=f"w4a16_vs_16bit_Msweep_{tag}",
                xlabel="M (activation rows)",
                ylabel="latency (ms)",
                title=f"w4a16 vs dense 16-bit GEMM, N=K={args.N} ({tag})",
                xlog2=True,
            )
            print(f"  wrote {path}")