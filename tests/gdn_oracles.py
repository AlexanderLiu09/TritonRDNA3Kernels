"""Pure-PyTorch fp32 references for DeltaNet and Gated DeltaNet.

These are the ground truth the Triton decode kernel is graded against. They are
written for clarity, not speed: everything runs in fp32, the erase matrix is
formed explicitly, and the recurrence is a plain Python loop over tokens.

This module is deliberately **not** named ``test_*`` so pytest does not collect
it, matching the convention already used by ``legacy_bhtd_delta_net_oracles.py``.

Layout
------
``(B, T, H, d)`` throughout, the layout this repo migrated to in commit
``ae519db``. That is also exactly FLA's layout for the gated delta rule ops, so
no adapter is needed in either direction:

- ``q``, ``k``: ``(B, T, H, d_k)``
- ``v``: ``(B, T, HV, d_v)``
- ``beta``, ``g``: ``(B, T, HV)``
- ``initial_state``: ``(B, HV, d_k, d_v)``, fp32
- ``o``: ``(B, T, HV, d_v)``

Terms used below
----------------
- **Delta rule.** Before writing a new association, read what memory already
  predicts for this key, ``k_t S``, and write only the scaled error
  ``beta_t k_t^T (v_t - k_t S)``. This is what stops similar keys from piling up
  uncorrectably, which is plain linear attention's failure mode.
- **beta**, the write strength, one scalar per token per value head, in ``(0, 1)``
  in practice because the model produces it through a sigmoid.
- **g**, the **log** decay gate, one scalar per token per value head. The decay
  factor itself is ``alpha_t = exp(g_t)``, and ``g`` is a log because the model
  produces it through ``logsigmoid``, which keeps ``alpha_t`` in ``(0, 1)`` and
  makes the cumulative product over a chunk a cumulative sum. Passing ``g=None``
  means no gate, which reduces Gated DeltaNet to plain DeltaNet.

The recurrence
--------------
For each token ``t``, with ``S`` of shape ``(d_k, d_v)``::

    S_t = alpha_t (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t
    o_t = q_t S_t

Two conventions in that pair are load-bearing, and both are checked directly
against FLA in ``test_fla_parity.py`` rather than assumed:

1. **The read is post-write.** Token ``t`` reads the state that already includes
   its own write, ``o_t = q_t S_t``, not ``q_t S_{t-1}``. This matches
   ``legacy_bhtd_delta_net_oracles.py``, ``deltanet_plan.md`` section 3, and
   FLA's own ``naive_recurrent_gated_delta_rule``. It is also why the chunkwise
   form uses ``tril`` **including** the diagonal.
2. **The gate decays the transition, not the fresh write.** ``alpha_t`` multiplies
   everything carried over from ``S_{t-1}``, while ``beta_t k_t^T v_t`` enters
   undecayed. Equivalently, and this is the form FLA's reference actually
   evaluates, decay the state first and then compute the delta error against the
   already-decayed state.

Grouped-query sharing
---------------------
Qwen3.5 uses 16 key/query heads against 32 value heads, so each key head feeds
``HV // H = 2`` value heads. :func:`repeat_kv_heads` expands ``q`` and ``k`` to
``HV`` heads by repeating each head that many times, contiguously. The state is
per value head, so there are ``HV`` separate ``d_k x d_v`` matrices.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "repeat_kv_heads",
    "gated_delta_net_recurrent_oracle",
    "delta_net_decode_oracle",
    "gdn_recurrent_prefill_oracle",
    "causal_conv_prefill_oracle",
    "conv_cache_oracle",
    "causal_conv_decode_oracle",
]


def repeat_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand the head axis of a ``(B, T, H, d)`` tensor by repeating each head.

    Head ``h`` of the input becomes heads ``h * n_rep`` through
    ``(h + 1) * n_rep - 1`` of the output, so the repeats of one source head are
    contiguous.

    Args:
        x: Tensor with shape ``(B, T, H, d)``.
        n_rep: Repeat factor. ``1`` returns ``x`` unchanged.

    Returns:
        A tensor with shape ``(B, T, H * n_rep, d)``.
    """
    if n_rep == 1:
        return x
    return torch.repeat_interleave(x, n_rep, dim=2)


def _prepare_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    hv: int,
    scale: float | None,
    use_qk_l2norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize, scale, and head-expand ``q`` and ``k`` for the recurrence.

    The order is fixed and matters: L2 normalization first, then the scale, then
    the head expansion. ``test_fla_parity.py`` pins this order against FLA.

    Args:
        q: Queries, ``(B, T, H, d_k)``.
        k: Keys, ``(B, T, H, d_k)``.
        hv: Number of value heads. Must be a multiple of ``H``.
        scale: Query scale. ``None`` means ``d_k ** -0.5``, which is FLA's
            default.
        use_qk_l2norm: Whether to L2-normalize ``q`` and ``k`` along the head
            dimension before scaling. Gated DeltaNet in Qwen3.5 does this.

    Returns:
        A pair ``(q, k)`` in fp32, each with ``hv`` heads.
    """
    q = q.float()
    k = k.float()
    if use_qk_l2norm:
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    q = q * scale

    h = q.shape[2]
    if hv % h != 0:
        raise ValueError(f"value head count {hv} is not a multiple of key head count {h}")
    n_rep = hv // h
    return repeat_kv_heads(q, n_rep), repeat_kv_heads(k, n_rep)


def gated_delta_net_recurrent_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the token-by-token (Gated) DeltaNet recurrence in fp32.

    Implements, for each token ``t`` and each value head independently::

        S_t = alpha_t (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t
        o_t = q_t S_t

    with ``alpha_t = exp(g_t)``, or ``alpha_t = 1`` when ``g`` is ``None``. The
    erase matrix ``I - beta_t k_t^T k_t`` is formed explicitly, which is wasteful
    but makes the correspondence to the written recurrence exact.

    Args:
        q: Queries, ``(B, T, H, d_k)``.
        k: Keys, ``(B, T, H, d_k)``.
        v: Values, ``(B, T, HV, d_v)``. ``HV`` must be a multiple of ``H``.
        beta: Write strengths, ``(B, T, HV)``.
        g: Log decay gate, ``(B, T, HV)``. ``None`` gives ungated DeltaNet.
        initial_state: Incoming state, ``(B, HV, d_k, d_v)``. ``None`` starts
            from zeros. Never mutated; a fp32 copy is taken.
        scale: Query scale. ``None`` means ``d_k ** -0.5``.
        use_qk_l2norm: Whether to L2-normalize ``q`` and ``k`` before scaling.

    Returns:
        A pair ``(o, S)``. ``o`` has shape ``(B, T, HV, d_v)`` in ``v``'s dtype,
        and ``S`` has shape ``(B, HV, d_k, d_v)`` in fp32.
    """
    b, t, hv, d_v = v.shape
    d_k = q.shape[-1]
    out_dtype = v.dtype
    device = v.device

    q, k = _prepare_qk(q, k, hv, scale, use_qk_l2norm)
    v = v.float()
    beta = beta.float()
    g = None if g is None else g.float()

    if initial_state is None:
        state = torch.zeros((b, hv, d_k, d_v), device=device, dtype=torch.float32)
    else:
        state = initial_state.float().clone()

    o = torch.empty((b, t, hv, d_v), device=device, dtype=torch.float32)
    eye = torch.eye(d_k, device=device, dtype=torch.float32).expand(b, hv, d_k, d_k)

    for i in range(t):
        q_t = q[:, i].unsqueeze(-2)                       # (B, HV, 1, d_k)
        k_t = k[:, i].unsqueeze(-2)                       # (B, HV, 1, d_k)
        v_t = v[:, i].unsqueeze(-2)                       # (B, HV, 1, d_v)
        beta_t = beta[:, i][..., None, None]              # (B, HV, 1, 1)
        k_t_T = k_t.transpose(-1, -2)                     # (B, HV, d_k, 1)

        erase = eye - beta_t * (k_t_T @ k_t)              # (B, HV, d_k, d_k)
        write = (beta_t * k_t_T) @ v_t                    # (B, HV, d_k, d_v)

        state = erase @ state
        if g is not None:
            state = state * g[:, i].exp()[..., None, None]
        state = state + write

        o[:, i] = (q_t @ state).squeeze(-2)

    return o.to(out_dtype), state


def delta_net_decode_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a single (Gated) DeltaNet decode step.

    This is :func:`gated_delta_net_recurrent_oracle` specialized to ``T = 1``. It
    exists under its own name because decode is the regime the headline
    tokens-per-second number is measured in, and because it is the direct
    reference for the Phase 1 Triton kernel.

    Args:
        q: Query, ``(B, 1, H, d_k)``.
        k: Key, ``(B, 1, H, d_k)``.
        v: Value, ``(B, 1, HV, d_v)``.
        beta: Write strength, ``(B, 1, HV)``.
        g: Log decay gate, ``(B, 1, HV)``. ``None`` gives ungated DeltaNet.
        initial_state: Incoming state, ``(B, HV, d_k, d_v)``.
        scale: Query scale. ``None`` means ``d_k ** -0.5``.
        use_qk_l2norm: Whether to L2-normalize ``q`` and ``k`` before scaling.

    Returns:
        A pair ``(o, S_new)`` with shapes ``(B, 1, HV, d_v)`` and
        ``(B, HV, d_k, d_v)``.

    Raises:
        ValueError: If the sequence axis is not of length 1.
    """
    if q.shape[1] != 1:
        raise ValueError(f"decode expects T = 1, got T = {q.shape[1]}")
    return gated_delta_net_recurrent_oracle(
        q, k, v, beta, g=g, initial_state=initial_state, scale=scale, use_qk_l2norm=use_qk_l2norm
    )


def gdn_recurrent_prefill_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefill a prompt by looping the single-token decode step over it.

    This is Phase 2a of ``deltanet_plan.md``: the simple prefill that unblocks
    running a whole model without needing the chunkwise kernel. It carries the
    state forward one token at a time, so it is slow, but it is numerically the
    same function as the chunkwise form and needs no triangular solve.

    Its purpose in the test suite is to make the plan's claim that the two
    prefills are "numerically identical" checkable rather than asserted: this
    function and :func:`gated_delta_net_recurrent_oracle` take different code
    paths to the same answer, so agreement between them is a real signal.

    Args:
        q: Queries, ``(B, T, H, d_k)``.
        k: Keys, ``(B, T, H, d_k)``.
        v: Values, ``(B, T, HV, d_v)``.
        beta: Write strengths, ``(B, T, HV)``.
        g: Log decay gate, ``(B, T, HV)``. ``None`` gives ungated DeltaNet.
        initial_state: Incoming state, ``(B, HV, d_k, d_v)``.
        scale: Query scale. ``None`` means ``d_k ** -0.5``.
        use_qk_l2norm: Whether to L2-normalize ``q`` and ``k`` before scaling.

    Returns:
        A pair ``(o, S)`` matching :func:`gated_delta_net_recurrent_oracle`.
    """
    t = q.shape[1]
    state = initial_state
    outputs = []
    for i in range(t):
        step = slice(i, i + 1)
        o_i, state = delta_net_decode_oracle(
            q[:, step],
            k[:, step],
            v[:, step],
            beta[:, step],
            g=None if g is None else g[:, step],
            initial_state=state,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
        )
        outputs.append(o_i)
    return torch.cat(outputs, dim=1), state


def causal_conv_prefill_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    use_silu: bool = True,
) -> torch.Tensor:
    """Depthwise causal conv over the fused QKV channels, prefill form.

    Implements, per batch and per channel independently, with ``W`` taps::

        y[t] = sum_j weight[:, j] * x[t - (W - 1) + j]

    with zeros for positions before the sequence start. Two conventions are
    load-bearing and pinned by ``test_delta_net_fused_conv.py`` against FLA
    and the Transformers Qwen3.5 fallback rather than assumed:

    1. **Tap order is cross-correlation.** ``weight[:, W - 1]`` (the last
       column) multiplies the current token, ``weight[:, 0]`` the oldest.
       This matches ``nn.Conv1d``'s checkpoint layout after ``squeeze(1)``.
    2. **SiLU comes after the sum**, computed in fp32, and there is no bias
       (Qwen3.5 sets ``conv_bias=False``).

    Args:
        x: Fused projection output, ``(B, T, HD)``. Any dtype; computation
            runs in fp32.
        weight: Filter taps, ``(HD, W)``.
        use_silu: Whether to apply ``y * sigmoid(y)`` after the sum.

    Returns:
        ``y`` with shape ``(B, T, HD)`` in ``x``'s dtype.
    """
    t = x.shape[1]
    w = weight.shape[-1]
    xf = x.float()
    wf = weight.float()

    # W - 1 zeros in front of t = 0, so x[t - (W - 1) + j] == padded[t + j].
    padded = F.pad(xf, (0, 0, w - 1, 0))
    y = torch.zeros_like(xf)
    for j in range(w):
        y = y + padded[:, j : j + t, :] * wf[:, j]

    if use_silu:
        y = y * torch.sigmoid(y)
    return y.to(x.dtype)


def conv_cache_oracle(x: torch.Tensor, w: int = 4) -> torch.Tensor:
    """The conv cache a prefill of ``x`` must leave behind.

    The cache is the last ``w`` **raw** (pre-conv, pre-SiLU) tokens of the
    prompt, zero-padded on the left when the prompt is shorter than ``w``,
    laid out ``(B, HD, w)`` with taps fastest and slot 0 oldest. This is the
    FLA / Transformers layout, and it is what the decode step consumes: its
    window for the next token is ``[cache[:, :, 1:], x_next]``.

    The cache is a pure copy of input values, never a computation, so tests
    compare it bitwise (``torch.equal``), not to a tolerance.

    Args:
        x: Fused projection output, ``(B, T, HD)``.
        w: Filter width. Defaults to Qwen3.5's ``CONV_KERNEL = 4``.

    Returns:
        The cache, ``(B, HD, w)``, in ``x``'s dtype.
    """
    b, t, hd = x.shape
    cache = x.new_zeros(b, hd, w)
    n = min(t, w)
    cache[:, :, w - n :] = x[:, t - n :, :].transpose(1, 2)
    return cache


def causal_conv_decode_oracle(
    x_t: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    use_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decode step of the depthwise causal conv against a rolling cache.

    Shift, append, dot: the new cache is ``[cache[:, :, 1:], x_t]`` (drop the
    oldest slot, append the new raw token), and the output is that window
    dotted with the taps, in fp32, SiLU after.

    The invariant this encodes: after the update, the cache holds the last
    ``W`` raw inputs **including the current token**, so the current window
    and the post-update cache are the same tensor. The cache always stores
    raw pre-SiLU values; the activation exists only in ``y``. A kernel that
    writes activated values into its cache passes a single-step test and
    diverges from the second step on, which is why
    ``test_decode_two_steps_cache_stays_raw`` chains two steps.

    Args:
        x_t: The new token's fused projection, ``(B, HD)``.
        weight: Filter taps, ``(HD, W)``.
        cache: Incoming cache, ``(B, HD, W)``. Never mutated.
        use_silu: Whether to apply ``y * sigmoid(y)`` after the sum.

    Returns:
        A pair ``(y, new_cache)`` with shapes ``(B, HD)`` and ``(B, HD, W)``,
        both in ``x_t``'s dtype. ``new_cache`` is a fresh tensor.
    """
    new_cache = torch.cat([cache[:, :, 1:], x_t.unsqueeze(-1)], dim=-1)
    y = (new_cache.float() * weight.float()).sum(dim=-1)
    if use_silu:
        y = y * torch.sigmoid(y)
    return y.to(x_t.dtype), new_cache
