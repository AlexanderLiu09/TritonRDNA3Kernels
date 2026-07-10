import math
import torch
# from trkernels.kernels.flash_attention import flash_attention_fwd
from trkernels.bench.harness import benchmark
import pytest
import argparse

def linear_attention_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    raise NotImplementedError