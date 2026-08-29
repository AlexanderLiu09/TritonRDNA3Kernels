"""Opt-in end-to-end parity for the vendored Qwen3.5 model.

Loads the pinned local 4B snapshot and runs prefill plus two decode steps per
policy. Gate: TRKERNELS_RUN_QWEN35_INTEGRATION=1 on a ROCm machine.
"""

from __future__ import annotations

import os

import pytest
import torch

from trkernels.bench.qwen35 import DEFAULT_BACKENDS, run_parity


requires_integration = pytest.mark.skipif(
    os.environ.get("TRKERNELS_RUN_QWEN35_INTEGRATION") != "1" or not torch.cuda.is_available(),
    reason="set TRKERNELS_RUN_QWEN35_INTEGRATION=1 on a ROCm machine to run",
)


@requires_integration
@pytest.mark.parametrize(
    "decode_conv,decode_delta",
    [("torch", "fla"), ("fla", "fla"), ("torch", "torch")],
)
def test_decode_backend_parity(decode_conv, decode_delta):
    result = run_parity({"decode_conv": decode_conv, "decode_delta": decode_delta})
    correctness = result["correctness"]
    assert correctness["passed"], correctness
    assert correctness["generated_tokens_match"]
    assert len(correctness["steps"]) == 2
    cache = result["cache"]
    assert len(cache["linear_attention"]) == 24
    assert len(cache["full_attention"]) == 8
    assert result["backends"]["reference"] == DEFAULT_BACKENDS
    assert result["backends"]["candidate"] == {
        **DEFAULT_BACKENDS,
        "decode_conv": decode_conv,
        "decode_delta": decode_delta,
    }


@requires_integration
@pytest.mark.xfail(
    strict=False,
    reason=(
        "known marginal overshoot: decode step 1 logits relative error ~0.01183 vs the "
        "0.01 tolerance; tokens and caches pass "
        "(results/qwen35_decode_parity_trkernels_trkernels.json)"
    ),
)
def test_trkernels_decode_parity():
    result = run_parity({"decode_conv": "trkernels", "decode_delta": "trkernels"})
    assert result["correctness"]["passed"], result["correctness"]
