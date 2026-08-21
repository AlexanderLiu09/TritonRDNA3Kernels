# Part 1: Kernel Resolution Audit and Launch Census, Stock HF Qwen3.5-4B on gfx1101

Date: 2026-08-21. Scripts: `bench/Qwen35_HF_test/{capture_env.py, trace_decode.py,
parse_trace.py}`. Machine-readable evidence: `results/Qwen35_HF_test/{env.json,
summary.json, e1_run8.json, e1_run24.json, e1_warmup.json, warmup_console.log}`,
raw traces under `results/Qwen35_HF_test/raw/`.

> **Premise correction (addendum to the task brief).** The installed transformers
> 5.14.1 does not contain the `use_kernel_func_from_hub_with_fallback` decorators the
> task brief assumed. A grep of the installed modeling file records 0 hits
> (env.json, `modeling_evidence.markers.spec_assumed_decorator`). Kernel selection in
> this version is import-time availability checks plus `__init__`-time or-binding,
> documented with line numbers in Section 2. All other objectives are answered as
> written; E2's trace remains ground truth and agrees with the E1 introspection.

## 1. Environment

Audited on a single AMD Radeon RX 7800 XT (RDNA3, gfx1101, 16 GB GDDR6), native
Ubuntu, ROCm 7.2.4, torch 2.9.1+rocm7.2.1, triton 3.5.1+rocm7.2.1, native gfx1101
target, no HSA_OVERRIDE_GFX_VERSION. Non-idle desktop; see env.json for session state.

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7800 XT, gcnArchName gfx1101, agent-verified in both traces |
| torch | 2.9.1+rocm7.2.1.gitff65f5bc (HIP 7.2.53211-e1a6bc5663) |
| triton | 3.5.1+rocm7.2.1.gita272dfa8 |
| transformers | 5.14.1 |
| FLA | 0.5.2, editable clone, git 9c8e42e (tag v0.5.2), clean tree |
| `kernels` / `causal_conv1d` / `mamba_ssm` | not installed (find_spec None for all three) |
| Model | Qwen/Qwen3.5-4B, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, bf16, `attn_implementation="sdpa"` (confirmed via `config._attn_implementation`) |
| Model config | 32 layers: 24 `linear_attention`, 8 `full_attention` at indices 3, 7, 11, 15, 19, 23, 27, 31. hidden 2560, vocab 248320, GDN conv kernel 4, 16 k-heads and 32 v-heads at head dim 128 (conv_dim 8192). No MTP-like config keys; checkpoint `mtp.*` weights are dropped on load (`_keys_to_ignore_on_load_unexpected`, modeling lines 824 and 1607) |
| Cache | `DynamicCache` with mixed `DynamicLayer` / `LinearAttentionLayer` entries (recorded from the live cache object) |
| VRAM | 16.94 of 17.16 GB free at load time; 8.27 GB free after load. Note: rocm-smi at capture time showed 3.4 GB resident for the desktop session; residency varies on a live desktop |
| Desktop state | Active Wayland session (loginctl seat0, WAYLAND_DISPLAY=wayland-0). `glxinfo` is not installed and was not installed for this task, so the desktop renderer is inferred, not proven, from GPU 0 VRAM residency |
| Rules followed | Nothing pip-installed; pinned torch/triton/torchvision wheels untouched. Unavoidable system-cache writes: `~/.cache/huggingface` (model snapshot), `~/.triton/cache` (JIT plus autotune), MIOpen user find-db |

Prompt: fixed 63-token paragraph, batch 1, greedy, seed 0, `logits_to_keep=1`,
no attention_mask, cache object passed through (this model family has no
`cache_position` parameter in transformers v5).

## 2. Resolution findings

### 2.1 Installed mechanism (replaces the assumed decorator model)

Installed file: `~/venvs/trkernels/lib/python3.12/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`.

1. Import-time availability guards at lines 61-77: `is_causal_conv1d_available()`
   returned False (package absent), `is_flash_linear_attention_available()` returned
   True (this venv carries editable FLA 0.5.2, and the gate only requires
   fla >= 0.2.2 plus torch CUDA, which is True under ROCm).
2. `is_fast_path_available` at lines 219-221 evaluates False because both conv
   symbols are None.
3. Per-instance binding in `Qwen3_5GatedDeltaNet.__init__` at lines 421-431:
   `self.causal_conv1d_update = causal_conv1d_update or torch_causal_conv1d_update`,
   `self.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule or ...`.
4. One class-level `@use_kernel_forward_from_hub("Qwen3_5GatedDeltaNet")` at line
   373. With `kernels` absent it is a no-op stub: the class carries
   `kernel_layer_name=None` (recorded in e1_run24.json). Hub resolution is impossible
   by construction on this install for three independent reasons: the `kernels`
   package is not installed, `from_pretrained` defaults to `use_kernels=False`, and
   the transformers hub mapping for this layer targets CUDA SM121 only. The optional
   E1.3 step (`pip install kernels --no-deps`) was skipped per user decision and the
   repo install rules; this is recorded, not silent.

### 2.2 Conv path: pure-torch fallback (confirmed at runtime)

E1 evidence (identical before prefill and after 24 decode steps, e1_run24.json):
module global `causal_conv1d_fn = None`, `causal_conv1d_update = None`; instance
attribute `causal_conv1d_update = <function torch_causal_conv1d_update>` with
`__module__ = transformers.models.qwen3_5.modeling_qwen3_5` (fallback defined at
lines 224-240). Prefill conv is `F.silu(self.conv1d(x))` at line 501 since
`causal_conv1d_fn` is None.

E2 evidence (ground truth): the decode conv region of one GDN layer is exactly this
4-kernel cluster (verbatim names, durations from one steady-state period of run24):

1. `void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<...OpaqueType<2>...>` (7.2 us): the `torch.cat([conv_state, hidden_states])`.
2. `void at::native::elementwise_kernel_manual_unroll<128, 8, ...direct_copy_kernel...>` (8.2 us): the in-place `conv_state.copy_`.
3. `naive_conv_ab_nonpacked_fwd_nchw_ushort_double_ushort` (73.0 us, grid 2,097,152): MIOpen's naive fallback convolution for the depthwise `F.conv1d` (groups=8192). The name encodes ushort (bf16 storage) input and output with a double accumulator.
4. `void at::native::elementwise_kernel_manual_unroll<128, 8, ...silu...>` (9.5 us): the SiLU.

The two dtype casts in `torch_causal_conv1d_update` are bf16-to-bf16 no-ops and
launch nothing, so the region is 4 launches per GDN layer per step, uniform across
all 24 GDN layers and all 16 steady-state periods.

### 2.3 Delta rule: FLA Triton, NOT the torch fallback

E1 evidence: module global `fused_recurrent_gated_delta_rule` and instance attribute
`recurrent_gated_delta_rule` both resolve to
`fla.ops.gated_delta_rule.fused_recurrent`; `chunk_gated_delta_rule` to
`fla.ops.gated_delta_rule.chunk`; the GDN norm is
`fla.modules.fused_norm_gate.FusedRMSNormGated`. The torch fallbacks
(`torch_recurrent_gated_delta_rule`, line 329; `torch_chunk_gated_delta_rule`, line
248) exist in the file but are shadowed by the or-binding.

E2 evidence: at decode the delta-rule core is a single Triton kernel per GDN layer,
`fused_recurrent_gated_delta_rule_fwd_kernel` (12.3 us), called with
`use_qk_l2norm_in_kernel=True` (line 536), so no separate l2norm launches appear.
It is surrounded by 10 small aten gating-prep kernels (sigmoid for beta, bf16-to-fp32
casts, exp, neg, add, softplus, multiply, two `direct_copy` launches for the
`repeat_interleave` GQA expansion of q and k) and followed by one
`__amd_rocclr_copyBuffer` (4.9 us) writing the recurrent state back to the cache:
12 launches per GDN layer per step in the delta region, plus the FLA gated-norm
Triton kernel counted in the norms bucket.

### 2.4 Misleading fallback warning

Because `is_fast_path_available` is False (conv symbols only), transformers logs
"The fast path is not available because one of the required library is not
installed. Falling back to torch implementation..." (captured in e1_run24.json and
warmup_console.log). On this machine the warning is misleading: only the conv path
fell back to torch; the delta rule and the gated norm execute FLA Triton kernels.

### 2.5 Stock in this venv is FLA-augmented

"Stock HF" on this machine is not pure-torch: the presence of editable FLA in
`~/venvs/trkernels` changes what the unmodified model executes. On a machine without
FLA installed, the delta rule would run the pure-torch recurrence. Every comparative
claim built on this baseline must name it "stock HF + FLA 0.5.2".

### 2.6 E1 stability

The E1 binding snapshot taken before prefill equals the snapshot taken after the
last decode step (`e1_snapshots_equal: true` in all three runs), consistent with
binding happening once at `__init__` with no lazy rebinding. The traced kernel names
concur, so introspection and trace agree.

## 3. Launch census (E2)

1. Kernels per single-token decode step, end to end (forward pass, lm_head with
   `logits_to_keep=1`, greedy argmax): **1875, exactly**.
   Differencing: run24 total 47,379 minus run8 total 17,379 equals 30,000 over 16
   extra steps, 1875.000 per step (residual 0.000). Per-period segmentation of
   run24 (anchor: the argmax `reduce_kernel<512, 1, ...ArgMaxOps<float>...>`, 25
   events, one per step plus one after prefill): all 16 steady-state periods
   contain exactly 1875 kernels with identical kernel-name sequences. Both
   estimators agree exactly.
2. Per GDN layer per step: conv region 4 launches (Section 2.2), delta region 12
   launches (Section 2.3), uniform across all 24 GDN layers and 16 periods.
3. Attention dispatch (8 full-attention layers): torch SDPA does NOT dispatch to a
   fused attention kernel. Zero matches for `attn_fwd|aotriton|flash|fmha|mem_eff`
   across all 47,379 kernels of the run24 trace. AOTriton Flash and Mem-Efficient
   backends are gated as experimental on this GPU: torch emitted "Flash Efficient
   attention on Current AMD GPU is still experimental. Enable it with
   TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1" (sdp_utils.cpp:309, and :360 for
   Mem-Efficient; warmup_console.log). SDPA therefore runs the decomposed math path
   in fp32, a 16-launch cluster per attention layer: three bf16-to-fp32 upcasts,
   scale and expand ops, the QK^T GEMM (`Cijk_Alik_Bljk_SB_MT64x128x8_...`, an fp32
   Tensile kernel without WMMA), `softmax_warp_forward<float, float, float, 7,
   false, false>`, a masked-row fix-up cluster (isneginf, any-reduce, fill, where),
   the AV GEMM (`Cijk_Ailk_Bljk_SB_MT64x128x8_...`), and a cast back to bf16.
4. Anchor evidence: the argmax kernel appears exactly decode_steps + 1 times in
   each run and is launched only by the decode loop, never by the model.
5. Memory copies: 0 per decode step (differencing over the memory-copy traces;
   the loop keeps everything on-GPU as designed).
6. One-time in-process effects: the only difference between decode step 1 and the
   steady state is `softmax_warp_forward<..., 6, ...>` replacing `<..., 7, ...>`
   (8 launches each way): the softmax template width follows the KV length crossing
   64 (prompt 63 tokens plus the first generated token). No autotune or MIOpen
   find sweeps appear in either traced run; the untraced warm-up run absorbed them
   (16 Triton autotune cache files present before tracing, recorded in e1 JSONs).
7. Greedy determinism: run8 token ids are an exact prefix of run24 token ids.

## 4. Provisional time composition (E3)

Provisional: measured on a non-idle desktop; durations and percentages are subject
to bandwidth and CPU contention and will be re-measured under the quiet protocol in
Part 2. Kernel names and launch counts are load-robust and final.

Aggregated over the last 16 periods of run24. This is GPU-busy composition (sum of
kernel durations), not wall time. Median GPU-busy per step: 33,959 us (min 33,846,
max 34,088 across the window).

| Bucket | Launches/step | us/step (median) | us/step (mean) | % of step |
|---|---|---|---|---|
| GEMM (projections, MLP, lm_head; bf16 WMMA `Cijk_..._BBS_BH_...MI16x16...` Tensile kernels) | 250 | 25,409 | 25,408 | 74.8 |
| Elementwise / copy / cast / index (decomposed RMSNorms, rope, KV-cache cats, bookkeeping) | 1089 | 3,745 | 3,746 | 11.0 |
| Conv region (torch fallback cluster, 24 layers x 4) | 96 | 2,246 | 2,248 | 6.6 |
| Delta region (gating prep + FLA Triton core + state write-back, 24 x 12) | 288 | 1,659 | 1,659 | 4.9 |
| Attention (SDPA fp32 math clusters, 8 x 16) | 128 | 790 | 792 | 2.3 |
| Norms (FLA `FusedRMSNormGated` Triton kernels, 24) | 24 | 104 | 104 | 0.3 |
| Unclassified | 0 | 0 | 0 | 0.0 |

Notes, all provisional per the label above:

1. The conv region costs 2,246 us/step, about 94 us per GDN layer, of which the
   MIOpen naive conv kernel alone is about 73 us.
2. The 16 SDPA bmm GEMMs run as fp32 Tensile kernels without WMMA
   (`_SB_` variants), unlike the bf16 WMMA projections (`_BBS_BH_..._MI16x16x16x1`).
3. The regex bucket table lives in `parse_trace.py` (positional region labels are
   authoritative; regex classifies only the remainder) and is a durable artifact
   for Part 2. Unclassified share is 0% of step duration, under the 10% gate.

## 5. Implications (strictly factual)

1. Alexander's decode conv kernel will be compared against the pure-torch fallback
   cluster: 4 launches per GDN layer per step (cat, copy_, MIOpen
   `naive_conv_ab_nonpacked_fwd_nchw_ushort_double_ushort`, SiLU), 96 launches per
   step totaling 2,246 us/step of GPU-busy time (provisional).
2. The stock delta rule did NOT fall back to pure torch: it already executes FLA's
   Triton `fused_recurrent_gated_delta_rule_fwd_kernel`, because this venv carries
   editable FLA 0.5.2 and transformers 5.14.1 binds it at import time. Part 2's
   Arm B (FLA-forced delta rule) therefore coincides with stock Arm A for the
   delta-rule core on this machine as configured. Whether Part 2 keeps Arm B as a
   separate arm (for example by hiding FLA to measure the true pure-torch stock)
   is a Part 2 scoping decision; the premise "Arm B is needed because stock fell
   back" is false on this install.
3. Any attention-related comparison must note that stock SDPA on this GPU runs the
   fp32 math path; fused AOTriton attention exists but is gated behind
   TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 and was not enabled.

## 6. Open anomalies

1. None unresolved. Two explained observations: (a) the softmax template-width
   shift between step 1 and steady state (Section 3.6) tracks the KV length
   crossing 64 and is expected; (b) inside the delta gating prep, one
   `vectorized_templated_elementwise_kernel<4, CUDAFunctor_add<float>, ...>` launch
   measured 28 us in the sampled period, large for its apparent operand sizes; its
   exact source line was not pinned and durations carry the Section 4 provisional
   label. Re-examine under the Part 2 quiet protocol if composition matters.
2. Deviation from the spec command line, recorded: `--memory-copy-trace` was added
   to both rocprofv3 invocations (separate CSV stream, does not perturb the kernel
   trace) to prove the 0-memcpy-per-step loop contract.

## 7. Deferred to Part 2

1. E4: Arm A tok/s throughput benchmark (quiet-system protocol).
2. E5: Arm B patch, parity gate, and tok/s; re-scope Arm B first per Section 5.2.
3. Quiet-system protocol and re-measurement of all E3 durations.
4. Longer steady-state windows for duration statistics.
5. Optional hub-resolution experiment (`pip install kernels --no-deps`) if ever
   authorized; skipped here per user decision.
6. Optional: fused-attention arm with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1,
   if attention ever becomes a comparison target.

## Appendix: evidence index

1. Installed modeling file line map: env.json `modeling_evidence.markers`
   (import guards 61-77, fast-path flag 219-221, `torch_causal_conv1d_update`
   224-240, class decorator 373, instance bindings 422-424, prefill conv fallback
   501, `use_qk_l2norm_in_kernel` call site 536, MTP weight drop 824 and 1607,
   spec-assumed decorator 0 hits).
2. Raw traces: `results/Qwen35_HF_test/raw/run8/alexander-ubuntu-pc/28175_*.csv`,
   `results/Qwen35_HF_test/raw/run24/alexander-ubuntu-pc/28272_*.csv`.
3. summary.json: full ordered 1875-kernel sequence of one steady-state period with
   per-kernel bucket labels and durations, verbatim name lists for the conv region,
   delta region, attention cluster, and anchor, all 20 methodology checks (all
   passing), and the E3 table.
4. E1 snapshots: e1_run8.json, e1_run24.json, e1_warmup.json (before/after binding
   reprs, captured transformers warning, cache layer classes, VRAM, Triton
   autotune-cache state).
5. SDPA gating warnings: warmup_console.log (sdp_utils.cpp:309 and :360).
