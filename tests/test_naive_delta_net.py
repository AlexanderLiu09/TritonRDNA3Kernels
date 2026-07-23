import math
import torch
# from trkernels.kernels.naive_linear_attention import (naive_chunk_linear_attention_fwd,
#                                                       one_chunk_linear_attention_fwd)
# from trkernels.kernels.linear_attention import chunk_linear_attention_fwd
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
