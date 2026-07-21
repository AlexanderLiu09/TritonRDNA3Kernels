import math
import torch
from trkernels.kernels.naive_linear_attention import (naive_chunk_linear_attention_fwd,
                                                      one_chunk_linear_attention_fwd)
from trkernels.kernels.linear_attention import chunk_linear_attention_fwd
from trkernels.bench.harness import benchmark
import pytest
import argparse
import itertools

DTYPES = [torch.float16, torch.bfloat16]
INITAL_STATE_EXISTS = [True, False]
CHUNK_SIZES = [1, 16, 32, 64]
CHUNK_COMBINATIONS = list(itertools.combinations(CHUNK_SIZES, 2))
Bs = [1, 3, 4]
Hs = [1, 3, 16]

Ns = [513, 1022, 2048]
d_ks = [64, 128]
d_vs = [64, 128]

# Phase 4a design-selection sweep. The primary cases use the aligned
# Qwen3.5-4B core shape H=32, d_k=d_v=128. The first three cases isolate chunk
# size, while the final three cover sequence-length and batch-size scaling.
LINEAR_ATTENTION_BENCHMARK_CASES = [
    (1, 32, 2048, 128, 16),
    (1, 32, 2048, 128, 32),
    (1, 32, 2048, 128, 64),
    (1, 32, 512, 128, 64),
    (1, 32, 8192, 128, 64),
    (4, 32, 2048, 128, 64),
]

def linear_attention_recurrent_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                            S: torch.Tensor = None):
    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    o = torch.empty(v.shape, device=v.device, dtype=torch.float32)
    #print(o.shape)
    if S is None:
        S_final = torch.zeros((B, H, d_k, d_v), device=v.device, dtype=torch.float32)
    else:
        S_final = S.float().clone()
    for t in range(N):
        q_t = q[:, :, t, None].float() #(B, H, 1, d_k)
        k_t = k[:, :, t, None].float() #(B, H, 1, d_k)
        v_t = v[:, :, t, None].float() #(B, H, 1, d_v)

        S_final += k_t.transpose(-1, -2) @ v_t #(B, H, d_k, d_v)
        o[:, :, t, None] = q_t @ S_final
    return o.to(v.dtype), S_final


def linear_attention_chunkwise_oracle(q: torch.Tensor, k: torch.Tensor,
                                      v: torch.Tensor, CHUNK_SIZE: int,
                                      S: torch.Tensor = None):
    """FP32 PyTorch reference for causal chunkwise linear attention.

    For each chunk i, this computes

        O_i = Q_i S_i + tril(Q_i K_i^T) V_i
        S_{i+1} = S_i + K_i^T V_i

    and narrows only the returned output to V's dtype. The FP32 computation is
    intentionally a correctness oracle, not an optimized performance baseline.
    """
    assert CHUNK_SIZE > 0, "CHUNK_SIZE must be positive"
    assert q.shape == k.shape, "Q and K must have the same shape"
    assert q.shape[:-1] == v.shape[:-1], "Q, K, V must share B, H, N"

    B, H, N, d_k = q.shape
    d_v = v.shape[-1]
    qf, kf, vf = [x.float() for x in (q, k, v)]

    if S is None:
        S_final = torch.zeros((B, H, d_k, d_v), device=q.device,
                              dtype=torch.float32)
    else:
        assert S.shape == (B, H, d_k, d_v)
        S_final = S.float().clone()

    o = torch.empty((B, H, N, d_v), device=q.device, dtype=torch.float32)
    causal_mask = torch.ones((CHUNK_SIZE, CHUNK_SIZE), device=q.device,
                             dtype=torch.bool).tril_()

    for chunk_start in range(0, N, CHUNK_SIZE):
        chunk_stop = min(chunk_start + CHUNK_SIZE, N)
        chunk_len = chunk_stop - chunk_start
        q_i = qf[:, :, chunk_start:chunk_stop, :]
        k_i = kf[:, :, chunk_start:chunk_stop, :]
        v_i = vf[:, :, chunk_start:chunk_stop, :]

        p_i = q_i @ k_i.transpose(-1, -2)
        p_i = p_i.masked_fill(~causal_mask[:chunk_len, :chunk_len], 0.0)
        o[:, :, chunk_start:chunk_stop, :] = q_i @ S_final + p_i @ v_i
        S_final = S_final + k_i.transpose(-1, -2) @ v_i

    return o.to(v.dtype), S_final

def linear_attention_parrallel_checker(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                       S: torch.Tensor):
    N = q.shape[-2]
    qf, kf, vf = [x.float() for x in [q, k, v]]
    P = qf @ kf.transpose(-1, -2)

    mask = torch.triu(torch.ones((N, N), device=qf.device, dtype=torch.bool), diagonal=1)
    P = torch.masked_fill(P, mask, 0.0)
    return (qf @ S.float() + P @ vf).to(v.dtype)

def _frobenius_tol(dtype):
    return 1e-3 if dtype == torch.float16 else 1e-2   

def _frobenius_err(kernel_out: torch.Tensor, ref_out: torch.Tensor) -> torch.Tensor:
    """Relative Frobenius error ||kernel - ref|| / ||ref||, computed in fp32."""
    return torch.norm((kernel_out - ref_out).float()) / torch.norm(ref_out.float())


def linear_attention_flops(B: int, H: int, N: int, d_k: int, d_v: int,
                           CHUNK_SIZE: int) -> float:
    """Algorithmic FLOPs for forward chunkwise linear attention.

    Per chunk of length L, Q@S and K^T@V cost 4*L*d_k*d_v FLOPs total,
    while Q@K^T and P@V cost 2*L^2*(d_k+d_v). This counts Q@K^T once,
    so the resulting TFLOP/s is effective algorithm throughput. The current
    Triton kernel recomputes Q@K^T once per state-column program.
    """
    assert CHUNK_SIZE > 0, "CHUNK_SIZE must be positive"
    full_chunks, tail = divmod(N, CHUNK_SIZE)
    sum_chunk_len_sq = full_chunks * CHUNK_SIZE * CHUNK_SIZE + tail * tail
    per_batch_head = (
        4 * N * d_k * d_v
        + 2 * sum_chunk_len_sq * (d_k + d_v)
    )
    return float(B * H * per_batch_head)

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", CHUNK_SIZES)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
#@pytest.mark.parametrize("B, H, N, d_k, d_v", [(1, 1, 128, 64, 64)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_one_chunk_linear_attention_blank_start(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v)
    kernel_out_o, kernel_out_S = one_chunk_linear_attention_fwd(q, k, v)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", CHUNK_SIZES)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_one_chunk_linear_attention_rand_start(B, H, N, d_k, d_v, dtype):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    S = torch.randn((B, H, d_k, d_v), device="cuda", dtype=torch.float32)

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v, S)
    kernel_out_o, kernel_out_S = one_chunk_linear_attention_fwd(q, k, v, inital_state=S)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("inital_state", INITAL_STATE_EXISTS)
@pytest.mark.parametrize("CHUNK_SIZE", CHUNK_SIZES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_naive_linear_attention(B, H, N, d_k, d_v, dtype, inital_state, CHUNK_SIZE):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    if inital_state:
        S = torch.randn((B, H, d_k, d_v), device="cuda", dtype=torch.float32)
    else:
        S = None

    ref_out_o, ref_out_S = linear_attention_recurrent_oracle(q, k, v, S)
    kernel_out_o, kernel_out_S = naive_chunk_linear_attention_fwd(q, k, v, CHUNK_SIZE=CHUNK_SIZE, inital_state=S)

    err_o = _frobenius_err(kernel_out_o, ref_out_o)
    assert not err_o.isnan().any(), f"O contains nans"
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_out_S, ref_out_S)
    assert not err_S.isnan().any(), f"S containts nans"
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("inital_state", INITAL_STATE_EXISTS)
@pytest.mark.parametrize("CHUNK_COMBINATION", CHUNK_COMBINATIONS)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_naive_linear_attention_chunk_invariance(B, H, N, d_k, d_v, dtype, inital_state, CHUNK_COMBINATION):
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    if inital_state:
        S = torch.randn((B, H, d_k, d_v), device="cuda", dtype=torch.float32)
    else:
        S = None

    CHUNK_SIZE_0, CHUNK_SIZE_1 = CHUNK_COMBINATION
    kernel_0_out_o, kernel_0_out_S = naive_chunk_linear_attention_fwd(q, k, v, CHUNK_SIZE=CHUNK_SIZE_0, inital_state=S)
    kernel_1_out_o, kernel_1_out_S = naive_chunk_linear_attention_fwd(q, k, v, CHUNK_SIZE=CHUNK_SIZE_1, inital_state=S)

    err_o = _frobenius_err(kernel_0_out_o, kernel_1_out_o)
    assert not err_o.isnan().any(), f"O contains nans"
    assert err_o < _frobenius_tol(dtype)

    err_S = _frobenius_err(kernel_0_out_S, kernel_1_out_S)
    assert not err_S.isnan().any(), f"S containts nans"
    assert err_S < 1e-3 #for fp32

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("B", Bs)
@pytest.mark.parametrize("H", Hs)
@pytest.mark.parametrize("N", Ns)
@pytest.mark.parametrize("d_k", d_ks)
@pytest.mark.parametrize("d_v", d_vs)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected")
def test_linear_attention(B, H, N, d_k, d_v, dtype):
    raise NotImplementedError


def bench_naive_linear_attention(B: int, H: int, N: int, d_k: int,
                                 d_v: int, CHUNK_SIZE: int, dtype,
                                 BLOCK_QO_ROW: int = 16,
                                 BLOCK_KV_ROW: int = 16,
                                 BLOCK_SV_COL: int = 16,
                                 warmup: int = 25, rep: int = 100):
    """Benchmark wrapper-loop Triton against the FP32 chunkwise oracle."""
    q = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    k = torch.randn((B, H, N, d_k), device="cuda", dtype=dtype)
    v = torch.randn((B, H, N, d_v), device="cuda", dtype=dtype)
    S = torch.zeros((B, H, d_k, d_v), device="cuda", dtype=torch.float32)

    # Compile the Triton path and check correctness once outside the timed runs.
    ref_o, ref_S = linear_attention_chunkwise_oracle(q, k, v, CHUNK_SIZE, S)
    kernel_o, kernel_S = naive_chunk_linear_attention_fwd(
        q, k, v,
        BLOCK_QO_ROW=BLOCK_QO_ROW,
        BLOCK_KV_ROW=BLOCK_KV_ROW,
        BLOCK_SV_COL=BLOCK_SV_COL,
        CHUNK_SIZE=CHUNK_SIZE,
        inital_state=S,
    )
    err_o = float(_frobenius_err(kernel_o, ref_o))
    err_S = float(_frobenius_err(kernel_S, ref_S))
    assert math.isfinite(err_o) and err_o < _frobenius_tol(dtype), (
        f"output error {err_o:.3e} exceeds tolerance"
    )
    assert math.isfinite(err_S) and err_S < 1e-3, (
        f"state error {err_S:.3e} exceeds tolerance"
    )

    flops = linear_attention_flops(B, H, N, d_k, d_v, CHUNK_SIZE)
    kernel_result = benchmark(
        lambda: naive_chunk_linear_attention_fwd(
            q, k, v,
            BLOCK_QO_ROW=BLOCK_QO_ROW,
            BLOCK_KV_ROW=BLOCK_KV_ROW,
            BLOCK_SV_COL=BLOCK_SV_COL,
            CHUNK_SIZE=CHUNK_SIZE,
            inital_state=S,
        ),
        flops=flops,
        warmup=warmup,
        rep=rep,
    )
    torch_result = benchmark(
        lambda: linear_attention_chunkwise_oracle(q, k, v, CHUNK_SIZE, S),
        flops=flops,
        warmup=warmup,
        rep=rep,
    )

    qk_repetitions = math.ceil(d_v / BLOCK_SV_COL)
    print(
        f"  B={B} H={H} N={N} d_k={d_k} d_v={d_v} C={CHUNK_SIZE} "
        f"tiles=({BLOCK_QO_ROW},{BLOCK_KV_ROW},{BLOCK_SV_COL})"
    )
    print(f"    Triton wrapper : {kernel_result}")
    print(f"    PyTorch oracle : {torch_result}")
    print(
        f"    error O={err_o:.3e} S={err_S:.3e}; "
        f"QK^T repetitions per value tile={qk_repetitions}"
    )
    return kernel_result, torch_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--H", type=int, default=32)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--d", type=int, default=128,
                        help="shared key/value head dimension")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--block-qo-row", type=int, default=16)
    parser.add_argument("--block-kv-row", type=int, default=16)
    parser.add_argument("--block-sv-col", type=int, default=16)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "both"],
                        default="bf16")
    parser.add_argument("--sweep", action="store_true",
                        help="run the Phase 4a Qwen-shaped smoke sweep")
    parser.add_argument("--warmup", type=int, default=25,
                        help="do_bench warmup time in milliseconds")
    parser.add_argument("--rep", type=int, default=100,
                        help="do_bench measurement time in milliseconds")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm/cuda device detected")

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    dtype_names = list(dtype_map) if args.dtype == "both" else [args.dtype]
    cases = LINEAR_ATTENTION_BENCHMARK_CASES if args.sweep else [
        (args.B, args.H, args.N, args.d, args.chunk_size)
    ]

    for dtype_name in dtype_names:
        dtype = dtype_map[dtype_name]
        print(f"\n================ naive linear attention [{dtype_name}] ================")
        for B, H, N, d, CHUNK_SIZE in cases:
            bench_naive_linear_attention(
                B, H, N, d, d, CHUNK_SIZE, dtype,
                BLOCK_QO_ROW=args.block_qo_row,
                BLOCK_KV_ROW=args.block_kv_row,
                BLOCK_SV_COL=args.block_sv_col,
                warmup=args.warmup,
                rep=args.rep,
            )
