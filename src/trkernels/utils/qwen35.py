"""Target-model shape constants for Qwen3.5, in one place.

Every DeltaNet bench and test imports its dimensions from here so that no shape
is ever retyped. Retyping is how the two head dimensions in this model get
confused, which is the single easiest mistake to make (see the warning below).

Provenance
----------
These were read directly from the locally cached GGUF, not from a blog post::

    import sys; sys.path.insert(0, "/home/alexander/llama.cpp/gguf-py")
    from gguf import GGUFReader
    r = GGUFReader("~/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf")
    for f in r.fields.values():
        print(f.name, "=", f.contents())

The architecture identifies itself as ``general.architecture = qwen35``. GGUF
maps the Gated DeltaNet parameters into its generic ``ssm.*`` namespace, so the
names do not read like DeltaNet names:

===============================  =======  ==================================
GGUF key                         value    meaning here
===============================  =======  ==================================
``qwen35.block_count``           32       ``N_LAYERS``
``qwen35.full_attention_interval`` 4      ``FULL_ATTN_INTERVAL``
``qwen35.ssm.state_size``        128      ``D_K`` and ``D_V``
``qwen35.ssm.group_count``       16       ``N_K_HEADS``
``qwen35.ssm.time_step_rank``    32       ``N_V_HEADS``
``qwen35.ssm.inner_size``        4096     cross-check, ``N_V_HEADS * D_V``
``qwen35.ssm.conv_kernel``       4        ``CONV_KERNEL``
``qwen35.attention.head_count``  16       ``ATTN_N_Q_HEADS``
``qwen35.attention.head_count_kv`` 4      ``ATTN_N_KV_HEADS``
``qwen35.attention.key_length``  256      ``ATTN_HEAD_DIM``
===============================  =======  ==================================

Call :func:`assert_matches_gguf` to re-derive and check them against a GGUF file,
so these constants cannot silently rot against a re-quantization or a new model
revision.

Two head dimensions, and they differ
------------------------------------
The model interleaves two kinds of token-mixing layer, and **they do not share a
head dimension**:

1. Gated DeltaNet (linear attention) layers use ``D_K = D_V = 128``.
2. Full softmax attention layers use ``ATTN_HEAD_DIM = 256``.

With ``FULL_ATTN_INTERVAL = 4``, every fourth layer is a softmax layer, giving
``N_GDN_LAYERS = 24`` and ``N_ATTN_LAYERS = 8`` out of 32. Anything sizing a
Flash Attention tile must use ``ATTN_HEAD_DIM``, not ``D_K``.

Grouped-query sharing on the DeltaNet side
------------------------------------------
There are 16 key/query heads but 32 value heads, so each key head feeds
``HEAD_GROUP_SIZE = 2`` value heads. The recurrent state is per *value* head:
``S`` has shape ``[B, N_V_HEADS, D_K, D_V]``, which is 32 separate 128x128
matrices per layer per sequence. FLA's ops accept ``H != HV`` directly and expand
internally, so a wrapper does not need to repeat the key heads itself.

Which numbers are 9B-specific
-----------------------------
``HIDDEN_SIZE`` is the 9B value. Everything else in the GDN block (head counts,
head dimension, conv width) is shared with the 4B, corroborated independently by
the ``config.json`` inspection recorded in ``plan.md`` section 3, Phase 5. The
GDN kernels only ever see head counts and head dimensions, never the hidden size,
so the 4B and 9B present the identical kernel-level problem.
"""

from __future__ import annotations

import torch

__all__ = [
    "N_LAYERS",
    "FULL_ATTN_INTERVAL",
    "N_GDN_LAYERS",
    "N_ATTN_LAYERS",
    "HIDDEN_SIZE",
    "D_K",
    "D_V",
    "N_K_HEADS",
    "N_V_HEADS",
    "HEAD_GROUP_SIZE",
    "CONV_KERNEL",
    "GDN_INNER_SIZE",
    "ATTN_N_Q_HEADS",
    "ATTN_N_KV_HEADS",
    "ATTN_HEAD_DIM",
    "STATE_DTYPE",
    "ACT_DTYPE",
    "gdn_decode_shapes",
    "gdn_prefill_shapes",
    "gdn_state_bytes",
    "gdn_state_elements",
    "assert_matches_gguf",
]

# Model-level layout.
N_LAYERS = 32
FULL_ATTN_INTERVAL = 4
N_ATTN_LAYERS = N_LAYERS // FULL_ATTN_INTERVAL
N_GDN_LAYERS = N_LAYERS - N_ATTN_LAYERS
HIDDEN_SIZE = 4096

# Gated DeltaNet block.
D_K = 128
D_V = 128
N_K_HEADS = 16
N_V_HEADS = 32
HEAD_GROUP_SIZE = N_V_HEADS // N_K_HEADS
CONV_KERNEL = 4
GDN_INNER_SIZE = N_V_HEADS * D_V

# Full softmax attention block. Note the different head dimension.
ATTN_N_Q_HEADS = 16
ATTN_N_KV_HEADS = 4
ATTN_HEAD_DIM = 256

# Dtype policy, matching plan.md section 3 Phase 5: projected activations are
# 16-bit, the recurrent state accumulates in fp32.
ACT_DTYPE = torch.bfloat16
STATE_DTYPE = torch.float32


def gdn_prefill_shapes(batch: int = 1, seq_len: int = 1) -> dict[str, tuple[int, ...]]:
    """Return the GDN tensor shapes for a prefill of ``seq_len`` tokens.

    Shapes follow the ``(B, T, H, d)`` layout used throughout this repo, which is
    also exactly FLA's layout for the gated delta rule ops.

    Args:
        batch: Number of sequences.
        seq_len: Number of tokens per sequence.

    Returns:
        A dict keyed by tensor name. ``q`` and ``k`` carry ``N_K_HEADS`` heads
        while ``v``, ``beta``, ``g``, and ``o`` carry ``N_V_HEADS``, reflecting
        the grouped-query sharing. ``initial_state`` is not sequence-indexed.
    """
    return {
        "q": (batch, seq_len, N_K_HEADS, D_K),
        "k": (batch, seq_len, N_K_HEADS, D_K),
        "v": (batch, seq_len, N_V_HEADS, D_V),
        "beta": (batch, seq_len, N_V_HEADS),
        "g": (batch, seq_len, N_V_HEADS),
        "initial_state": (batch, N_V_HEADS, D_K, D_V),
        "o": (batch, seq_len, N_V_HEADS, D_V),
    }


def gdn_decode_shapes(batch: int = 1) -> dict[str, tuple[int, ...]]:
    """Return the GDN tensor shapes for a single decode step.

    This is :func:`gdn_prefill_shapes` at ``seq_len = 1``, named separately
    because decode is the regime the headline tokens-per-second number is
    measured in.

    Args:
        batch: Number of sequences decoding concurrently.

    Returns:
        The same dict as :func:`gdn_prefill_shapes`, with ``T = 1``.
    """
    return gdn_prefill_shapes(batch=batch, seq_len=1)


def gdn_state_elements(batch: int = 1) -> int:
    """Return the element count of one GDN layer's recurrent state.

    Args:
        batch: Number of sequences.

    Returns:
        ``batch * N_V_HEADS * D_K * D_V``.
    """
    return batch * N_V_HEADS * D_K * D_V


def gdn_state_bytes(batch: int = 1, dtype: torch.dtype = STATE_DTYPE) -> int:
    """Return the byte footprint of one GDN layer's recurrent state.

    Decode is bound by moving this state, not by arithmetic, so this is the
    numerator of the achieved-bandwidth figure reported for the decode kernel.

    Args:
        batch: Number of sequences.
        dtype: State element type. Defaults to :data:`STATE_DTYPE` (fp32).

    Returns:
        Size in bytes. At batch 1 in fp32 this is 2,097,152 bytes per layer,
        so roughly 50 MB across all 24 GDN layers.
    """
    return gdn_state_elements(batch) * torch.empty((), dtype=dtype).element_size()


def assert_matches_gguf(path: str, gguf_py_path: str | None = None) -> dict[str, int]:
    """Re-derive the constants from a GGUF file and assert they still hold.

    The ``gguf`` reader is not a dependency of this project. It ships with
    llama.cpp, so this function takes an optional path to that checkout's
    ``gguf-py`` directory and adds it to ``sys.path`` on demand.

    Args:
        path: Path to a Qwen3.5 ``.gguf`` file.
        gguf_py_path: Directory containing the ``gguf`` package. If omitted,
            ``~/llama.cpp/gguf-py`` is tried, then a plain import.

    Returns:
        The dict of values actually read from the file, so a caller can report
        them even when they match.

    Raises:
        ImportError: If the ``gguf`` package cannot be located.
        AssertionError: If any value disagrees with the constants in this module,
            with a message naming the key and both values.
    """
    import os
    import sys

    candidates = [gguf_py_path] if gguf_py_path else [os.path.expanduser("~/llama.cpp/gguf-py")]
    for candidate in candidates:
        if candidate and os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)
    from gguf import GGUFReader

    reader = GGUFReader(os.path.expanduser(path))
    raw = {name: field.contents() for name, field in reader.fields.items()}

    arch = raw.get("general.architecture")
    assert arch == "qwen35", f"general.architecture is {arch!r}, expected 'qwen35'"

    expected = {
        "qwen35.block_count": N_LAYERS,
        "qwen35.full_attention_interval": FULL_ATTN_INTERVAL,
        "qwen35.ssm.state_size": D_K,
        "qwen35.ssm.group_count": N_K_HEADS,
        "qwen35.ssm.time_step_rank": N_V_HEADS,
        "qwen35.ssm.inner_size": GDN_INNER_SIZE,
        "qwen35.ssm.conv_kernel": CONV_KERNEL,
        "qwen35.attention.head_count": ATTN_N_Q_HEADS,
        "qwen35.attention.head_count_kv": ATTN_N_KV_HEADS,
        "qwen35.attention.key_length": ATTN_HEAD_DIM,
        "qwen35.attention.value_length": ATTN_HEAD_DIM,
    }

    found = {}
    for key, want in expected.items():
        assert key in raw, f"{key} missing from {path}"
        got = int(raw[key])
        found[key] = got
        assert got == want, f"{key} is {got}, but this module says {want}"
    return found
