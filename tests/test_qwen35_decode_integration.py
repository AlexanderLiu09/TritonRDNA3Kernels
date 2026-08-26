"""Opt-in full-model Qwen3.5 decode parity checks using the local snapshot."""

from __future__ import annotations

import os

import pytest
import torch

from trkernels.bench.qwen35 import build_registry, decode_policy, run_parity


pytestmark = [
    pytest.mark.skipif(
        os.environ.get("TRKERNELS_RUN_QWEN35_INTEGRATION") != "1",
        reason="set TRKERNELS_RUN_QWEN35_INTEGRATION=1 to load the local Qwen3.5 snapshot",
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="No ROCm/cuda device detected"),
]


@pytest.mark.parametrize(
    "convolution,delta_rule",
    [("torch", "fla"), ("fla", "fla"), ("torch", "torch")],
)
def test_local_qwen35_one_prefill_two_decode_steps(convolution, delta_rule):
    result = run_parity(
        decode_policy(convolution, delta_rule),
        build_registry(),
        decode_steps=2,
    )
    assert result["correctness"]["passed"], result["correctness"]
    assert result["correctness"]["generated_tokens_match"]
    assert len(result["correctness"]["steps"]) == 2
    assert result["correctness"]["cache"]["convolution_all_within_tolerance"]
    assert result["correctness"]["cache"]["recurrent_all_within_tolerance"]

    manifest = result["resolution"]["candidate"]
    assert manifest["layers"]["linear_attention"] == 24
    assert manifest["layers"]["full_attention"] == 8
    assert manifest["resolved"]["decode_convolution"]["provider"] == convolution
    assert manifest["resolved"]["decode_delta_rule"]["provider"] == delta_rule
    assert manifest["resolved"]["attention"]["binding"] == "unchanged"

    cache = result["cache"]
    assert len(cache["linear_attention"]) == 24
    assert len(cache["full_attention"]) == 8
    assert all(layer["has_previous_state"] for layer in cache["linear_attention"])
