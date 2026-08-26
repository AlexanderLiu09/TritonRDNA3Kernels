import math
import torch
from trkernels.kernels.flash_attention import flash_attention_fwd
from trkernels.bench.harness import benchmark
import pytest
import argparse

# fp16 has a 10-bit mantissa, bf16 only 7; the coarser bf16 rounding shows up as a
# ~10x looser Frobenius error, same split used in test_matmul_w4a16.py.
DTYPES = [torch.float16, torch.bfloat16]

#1, prime, non power of 2, power of 2
Bs = [1, 3, 12, 64]
Hs = [1, 3, 12, 64]

Ns = [64, 128, 200, 257]
d_ks = [32, 64]
d_vs = [32, 64]

def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2


def attention_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     causal: bool = False, sm_scale: float | None = None) -> torch.Tensor:
    """Reference forward attention, computed entirely in fp32 then narrowed to q's dtype.

    Mirrors the w4a16 lesson: an fp32, order-independent reference is a cleaner
    correctness oracle than fp16 SDPA (whose own accumulation order and internal
    kernel would otherwise be baked into the "truth"). This is NOT the speed
    baseline; the M4 benchmark races the kernel against SDPA instead.

    Args:
        q: (B, H, N_q, d_k) tensor (fp16 or bf16). 
        k: (B, H, N_kv, d_k) 
        v: (B, H, N_kv, d_v)
        causal: if True, mask key positions j > query position i (added at M2).
        sm_scale: softmax scale; defaults to 1/sqrt(d).

    Returns:
        out: (B, H, N_q, d_v), same dtype as q.
    """
    d = q.shape[-1]
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d)

    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # (B, H, N, N)

    if causal:
        N = q.shape[-2]
        # mask[i, j] = True where j > i (a key strictly after the query token).
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

    p = torch.softmax(scores, dim=-1)                        # (B, H, N, N)
    out = torch.matmul(p, vf)                                # (B, H, N, d)
    return out.to(q.dtype)


def _frobenius_err(kernel_out: torch.Tensor, ref_out: torch.Tensor) -> torch.Tensor:
    """Relative Frobenius error ||kernel - ref|| / ||ref||, computed in fp32."""
    return torch.norm((kernel_out - ref_out).float()) / torch.norm(ref_out.float())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_flash_attention_noncausal_prefill(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)

    ref_out = attention_oracle(q, k, v, causal=False)
    kernel_out = flash_attention_fwd(q, k, v, causal=False)

    err = _frobenius_err(kernel_out, ref_out)
    assert err < _frobenius_tol(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_flash_attention_causal_prefill(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)

    ref_out = attention_oracle(q, k, v, causal=True)
    kernel_out = flash_attention_fwd(q, k, v, causal=True)

    err = _frobenius_err(kernel_out, ref_out)
    assert err < _frobenius_tol(dtype)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_flash_attention_decode(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, 1, d_k), device="cuda", dtype=dtype) #1 query for decode
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype) #N is KV cache length
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)

    ref_out = attention_oracle(q, k, v, causal=False)
    kernel_out = flash_attention_fwd(q, k, v, causal=False)

    err = _frobenius_err(kernel_out, ref_out)
    assert err < _frobenius_tol(dtype)

# --------------------------------------------------------------------------- #
# Milestone 4: benchmark + characterization.
#
# Latency and TFLOP/s of the kernel vs torch SDPA (the ROCm AOTriton FA path).
# Attention does two matmuls of ~2*N^2*d each, so total flops ~ 4*B*H*N^2*d
# (masking/softmax ALU is not counted, matching the convention in the writeup).
# --------------------------------------------------------------------------- #
def attention_flops(B: int, H: int, N: int, d: int, causal: bool) -> float:
    """Forward-attention flop count for the throughput metric.

    ~4*B*H*N^2*d for the two matmuls (Q@K^T and P@V). Causal roughly halves the
    useful work (upper triangle skipped); we scale by 0.5 when causal so TFLOP/s
    reflects work actually done, not work a dense kernel would waste.
    """
    dense = 4.0 * B * H * N * N * d
    return 0.5 * dense if causal else dense


def bench_flash_attention(B, H, N, d, dtype, causal):
    """Time the kernel vs torch SDPA at (B, H, N, d), same flop count."""
    q = torch.randn((B, H, N, d), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d), device="cuda", dtype=dtype)
    flops = attention_flops(B, H, N, d, causal)

    r_kernel = benchmark(lambda: flash_attention_fwd(q, k, v, causal=causal), flops=flops, warmup=100, rep=1000)
    r_sdpa = benchmark(
        lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal),
        flops=flops,
        warmup=100, rep=1000
    )
    print(f"  B={B} H={H} N={N} d={d} causal={causal}  "
          f"kernel: {r_kernel}  |  SDPA: {r_sdpa}")
    return r_kernel, r_sdpa


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--H", type=int, default=1)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--causal", action="store_true")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    tag = args.dtype
    print(f"\n================ flash-attention benchmark [{tag}] ================")
    bench_flash_attention(args.B, args.H, args.N, args.d, dtype, args.causal)
