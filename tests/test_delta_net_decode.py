"""Tests for the recurrent Gated DeltaNet decode kernel.

Phase 1 of `deltanet_plan.md`, the kernel that owns the headline decode
tokens-per-second number. The kernel itself
(`src/trkernels/kernels/deltanet/delta_net_decode.py`) is not written yet, so
this file currently holds only the reference it will be graded against.

What the kernel has to match
----------------------------
The fp32 oracle is `gdn_oracles.delta_net_decode_oracle`, re-exported below
under the name this file already used. It has been checked against FLA's
`fused_recurrent_gated_delta_rule` at Qwen3.5 dimensions in
`test_fla_parity.py`, including the two conventions that are easy to get
backwards:

1. The read is **post-write**: `o_t = q_t S_t`, not `q_t S_{t-1}`.
2. `g` is a **log** decay, so the decay factor is `exp(g)` and `g = 0` means no
   gating.

Target shapes come from `trkernels.utils.qwen35`: `d_k = d_v = 128`, 16 key and
query heads against 32 value heads, so `q` and `k` are `(B, 1, 16, 128)`, `v` is
`(B, 1, 32, 128)`, `beta` and `g` are `(B, 1, 32)`, and the state is
`(B, 32, 128, 128)` in fp32.

What to measure it against
--------------------------
`scripts/bench_gdn_baseline.py` prints FLA's numbers on this card. Two of them
matter before optimizing anything:

1. Kernel dispatch costs about 7 microseconds per launch on the native Ubuntu
   boot (about 14 on WSL2), which is 35% of the wall time of a batch-1 decode
   step. The body-only headroom is smaller still: the step must move about
   4.22 MB (state read plus write), worth 9.2 us even at the best bandwidth
   this kernel has demonstrated, so the wall floor is about 16.6 us against
   21.4 measured. A batch-1 rewrite is bounded near 1.3x, and the measured
   body already sits at its byte floor for the bandwidth it achieves. Batch-1
   wins come from fewer launches and fewer bytes; judge body quality at batch
   8 and up (`results/phase0_native_rerun.md` section 7).
2. With dispatch subtracted, FLA's kernel body runs near 50% of the 624 GB/s
   anchor at batch 1. It is not, however, fully tuned: FLA hardcodes
   `num_warps=1`, and `num_warps=4` is worth up to 1.25x at large batch,
   visible from batch 2 up and confirmed on both boots
   (`scripts/bench_fla_gdn_sweep.py`). `BV=8` and `num_stages=3` are already
   right.

So judge a new kernel on the dispatch-subtracted work column, judge end-to-end
decode on launch count rather than per-launch efficiency, and beat the tuned
FLA configuration rather than its default.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdn_oracles import (  # noqa: E402,F401
    delta_net_decode_oracle,
    gated_delta_net_recurrent_oracle,
    gdn_recurrent_prefill_oracle,
)

DTYPES = [torch.float16, torch.bfloat16]
BATCHES = [1, 4]


# Kernel tests go here once `delta_net_decode.py` has a kernel to call. The
# oracle above is ready; nothing in this file is blocked on scaffolding.
