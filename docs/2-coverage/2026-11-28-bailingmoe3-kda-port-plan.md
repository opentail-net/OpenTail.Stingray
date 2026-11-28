# bailingmoe3 (Ling-3.0-tiny): KDA + MLA hybrid port

Status: planning and reading done 2026-11-28; implementation not started. Wave plan item 22.

## Goal and checkpoint

- Checkpoint: `inclusionAI/Ling-3.0-tiny-GGUF` at revision `01b850e29ed5b44e2b810160ff980a9bb353296f`, file `Ling-3.0-tiny-Q8_0.gguf` (8.41 GB, MIT). Downloaded to `E:\_models\ling3-tiny-q8` (SHA-256 check by `pull`).
- Oracle: llama.cpp at `36d818e16` (`examples/llama.cpp/llama.cpp/build-cpu-evalcb`).
- Done when: a short and a long teacher-forced golden are both Exact, the heavy test is green with `requireExact`, the mutation checks fail, and the descriptor is Admitted with a STATUS row. Until then it stays NotAdmitted (CLAUDE.md rule 14).

## Contracts this must satisfy (verified in llama.cpp 36d818e16)

- **Layer kinds:** `hparams.is_recr_impl[il] = (n_head_kv(il) == 0)` (`src/models/bailingmoe3.cpp` line 36). KDA (recurrent) layers have no KV heads; the others are MLA. The per-layer head count comes from the GGUF (to confirm after download: array or per-layer key).
- **Leading dense block:** layers `< n_layer_dense_lead` use a dense SiLU FFN (`build_ffn`, gate/up/down). Others use MoE plus a shared expert, added together.
- **RoPE:** `llama-model.cpp` line ~3946: `LLM_ARCH_BAILINGMOE3` returns **NORM** (consecutive pairs `(2i, 2i+1)`), or MROPE when the file has mrope sections. **Not NEOX.** The descriptor must not set `UsesNeoxRope`.
- **MLA layers:** `q = wq_a -> attn_q_a_norm -> wq_b` (or `wq`), split into `q_nope` (`qk_nope_head_dim`) and `q_pe` (`qk_rope_head_dim = n_rot`). `kv_all = wkv_a_mqa(x)`: `kv` (kv_lora_rank) is normed by `attn_kv_a_norm`, `k_pe` (rope dims, one head, shared). `q_nope` is absorbed by `wk_b` (per head: `[qk_nope, kv_lora, n_head]`). Attention uses `kq_scale = 1/sqrt(qk_head_dim)` with `qk_head_dim = n_embd_head_k_mla`, and `wv_b` for the values (`value_length_mla`). **Then the output is multiplied per head by `sigmoid(wqkv_gate · attn_input)`** before `wo`. The output gate is absent from the standard DeepSeek MLA path.
- **KDA layers** (`bailingmoe3.cpp` lines 76–88 and 209–276):
  - q, k, v: `x_proj = W_{q|k|v} · x`, then a depthwise causal conv of width `ssm_d_conv` per channel (`ggml_ssm_conv` over a history of `d_conv - 1` past projections, `build_causal_conv1d`), then **SiLU**. Conv state per layer: `3 * (d_conv - 1) * d_inner` floats.
  - Gate: `g = kda_gate_lower_bound * sigmoid(ssm_a[h] * (ssm_f_a · x + ssm_dt_b))`, per channel within each head (`g` has `head_dim` entries per head). `kda_gate_lower_bound < 0` (asserted), so `g <= 0` and `exp(g)` is a decay in `(0, 1]`. `kda_safe_gate` must be true (asserted).
  - `beta = sigmoid(ssm_beta · x)`, one per head.
  - `q` and `k` are L2-normalised per head (`build_gdn_l2_norm`: RMS norm with `eps/n`, scaled by `1/sqrt(n)`).
  - Recurrence (the ggml `gated_delta_net` op, `ggml/src/ggml-cpu/ops.cpp` lines 11340–11460; the state `S` is `[S_v, S_v]` per head, stored transposed as `M[j][i] = S[i][j]`): for each token, per head:
    1. `S[i][:] *= exp(g[i])` for each key-channel `i` (the **per-channel** decay; the scalar-gate GDN path multiplies the whole state by `exp(g[0])`).
    2. `delta[j] = (v[j] - Σ_i S[i][j] k[i]) * beta`.
    3. `S[i][j] += k[i] * delta[j]`.
    4. `out[j] = scale * Σ_i S[i][j] q[i]`, with `scale = 1/sqrt(S_v)`.
  - Output: `out` (per head) → `ssm_o_norm` (RMS, weight `head_dim`) → `* sigmoid(ssm_g_a · x)` (a per-channel **sigmoid** gate, not SiLU) → `wo` (`d_inner -> n_embd`).
- **MoE** (`build_moe_ffn`): `LLM_FFN_SILU`, `expert_weights_norm`, `expert_weights_scale`, `expert_gating_func` from the GGUF, `exp_probs_b` selection bias. Group routing (`n_expert_groups > 1`, see `ForwardPass.Moe.cs` `MaskUnselectedExpertGroups`): read the keys from the GGUF before assuming. Shared expert: `build_ffn` SiLU, added to the routed sum.
- **Residuals:** `ffn_inp = cur + inpSA` (attention residual), `l_out = moe + shared + ffn_inp`.
- **Output:** `output_norm` (RMS), `output` (lm head), no logit scale.

## Reuse map (what exists in OpenTail.Stingray)

| Need | Existing | Status |
|---|---|---|
| Causal depthwise conv + SiLU, conv state | `GdnKernels.CausalDepthwiseConv1dDecode/Prefill`, `Conv1dStepFromWindow` (scalar GDN path) | reuse; check the history layout matches (`d_conv - 1` past steps) |
| L2 norm per head | `GdnKernels.L2NormPerHead` | reuse (check eps convention: `eps/n` inside an RMS norm) |
| Delta-rule recurrence | `GdnKernels.GdnRecurrenceDecode/Prefill` | **not reusable**: scalar alpha per head with softplus and a SiLU output gate. Write `KdaRecurrence` (per-channel decay, sigmoid output gate) |
| MLA with absorbed `attn_k_b` / `attn_v_b` | `ForwardPass.Decode.cs` (`MlaComputeQkv`, absorbed path near line 866) | reuse; the per-head `wqkv_gate` multiply is new |
| MoE sigmoid + bias + group routing + shared expert | `ForwardPass.Moe.cs` (`RouteExperts`, `MaskUnselectedExpertGroups`) | reuse |
| Leading dense block | `LeadingDenseBlockCount`, `IsMoeLayer` | reuse |
| Per-layer state for hybrid models | `HybridGdnForwardPass`, `CommonForwardPassFactory.CreateHybridGdn` | study; KDA needs a per-layer kind (MLA vs KDA) |

## Steps

- [x] **1. Read llama.cpp** (graph, KDA recurrence, conv, MLA gate, rope group, MoE flags). Done 2026-11-28.
- [x] **2. Download the Q8_0 checkpoint** to `E:\_models\ling3-tiny-q8`. Done 2026-11-28 (8.41 GB, SHA-256 verified by `pull`).
- [x] **3. Metadata and scout.** Done 2026-11-28 (`list-metadata` and `list-tensors` into the scratchpad). Facts: 24 blocks; **MLA at blocks 3, 7, 11, 15, 19, 23 (head_count_kv 1), KDA everywhere else (head_count_kv 0)**; block 0 is dense (leading_dense_block_count 1), MoE from block 1. Keys: `kda.head_dim` 128, `kda.gate_lower_bound` -5, `kda.safe_gate` true, `ssm.conv_kernel` 4, `attention.key_length_mla` 192 (nope 128 + rope 64), `value_length_mla` 128, `kv_lora_rank` 512, `q_lora_rank` 256, `rope.dimension_count` 64, `rope.freq_base` 6e6, `expert_count` 128, `expert_used_count` 8, `expert_group_count` 8 used 4, `expert_gating_func` 2 (sigmoid), `expert_weights_norm` true, `expert_weights_scale` 2.5, `expert_shared_count` 1, shared FFN width 512, tokenizer `bailingmoe2` (already mapped). KDA tensors: `attn_q/attn_k/attn_v` [1536 -> 2048] (the conv projections), `ssm_conv1d_q/k/v` [4, 1, 2048] F32, `ssm_beta` [1536 -> 16], `ssm_a` [1, 16], `ssm_f_a` and `ssm_g_a` [1536 -> 2048], `ssm_dt.bias` [2048], `ssm_norm` [128], `attn_output` [2048 -> 1536]. MLA tensors: `attn_q_a`, `attn_q_a_norm`, `attn_q_b`, `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_k_b`, `attn_v_b` (absorbed), `attn_gate` (the output gate), `attn_output`. The GGUF has no `rope_factors` (checked in the tensor list above). Scout: not yet run on this file. `list-metadata` on the GGUF: per-layer `head_count_kv` (or the layer pattern), `kda_head_dim`, `ssm.d_conv`, `kda_gate_lower_bound`, `kda_safe_gate`, `swiglu_clamp_*`, `expert_group_count`, rope dims and type, tensor names (`attn_gate`, `ssm_*`, `attn_k_b`, `attn_v_b`). Confirm every "to verify" item above before coding.
- [x] **4. `KdaRecurrence` kernel (CPU)** (done 2026-11-28: `KdaKernels.Recurrence`, `KdaRecurrenceTests` 4 of 4; scalar-decay mutant fails 3 of 4) in `OpenTail.Stingray.Cpu` (decode and prefill over tokens), following the ggml op above. Reference test in `Tests.ForwardPass.Fast` against a naive double-precision implementation of the four equations, over several head dims and token counts. Mutation: decay by `exp(g[0])` (the scalar form) must fail.
- [x] **5. KDA gate and output path** (done 2026-11-28: `KdaKernels.ComputeGate` and `KdaKernels.OutputGate`, `KdaGateOutputTests` 4 of 4; head-independent `a` mutant fails 1 of 4). The L2 norm of q and k is `x / sqrt(sum x^2 + eps)` (`build_gdn_l2_norm`); the existing `GdnKernels.L2NormPerHead` is to be checked against that form in step 7.
- [x] **6. MLA output gate** (done 2026-11-28: `AttentionOutputGate` and `AttentionOutputGatePerHead` set by the descriptor; the MLA restriction on the gate allocation is lifted. Without the gate, the short golden was 0 of 16; with it, 15 of 16. Layer 3 at position 0 went from a relative error of 2.8 to 0.075.) (`sigmoid(wqkv_gate · x)` per head before `wo`). Partly done 2026-11-28: the engine already has the per-head attention gate (`_attnGate`, `AttentionOutputGatePerHead`, applied to `_attnOut` before `wo`, used by Spark-X, LFM3, Laguna). Its projection ran only in the non-MLA branch, so MLA layers never computed it; moved out of the branch (`ForwardPass.Decode.cs`, Fast suite 1260 of 1260). Still to do: the descriptor sets `AttentionOutputGatePerHead` and the golden checks the MLA gate (mutation: gate removed must change the golden).
- [x] **7. Engine wiring** (done 2026-11-28, `ForwardPass.Kda.cs`: KDA tensors resolved per KDA layer; conv taps transposed at load; per-layer conv histories and H x D x D state; `IsKdaLayer` reads the hyperparameters so it works in the loader; the decode step runs the KDA mixer for KDA layers and appends a zero KV row; prefill runs token by token (`HasRecurrentState`, `RecurrentBatchedPrefillApplies`, `MoeBatchedPrefillSupported` exclude KDA); the MLA loader skips KDA layers and the first attention layer probes the q-LoRA and kv_b tensors. Layers 0 to 2 (KDA) match llama.cpp to about 2e-3 at position 0.)
  - **Earlier contracts (kept): (contracts checked 2026-11-28 against `GdnKernels`: (a) the conv weight there is `[kernel, channels]` with `w[k*C + c]` (k = 0 oldest); the GGUF `ssm_conv1d_q.weight` is `[4, 1, 2048]` with taps fastest, so it must be transposed at load; (b) `GdnKernels.CausalDepthwiseConv1dDecode` has no activation, so the SiLU after the conv is a separate call; (c) `GdnKernels.L2NormPerHead` divides by `max(sqrt(sum), eps)`, but llama.cpp's `build_gdn_l2_norm` gives `x / sqrt(sum + eps)`: the KDA path must use the llama form, so add a dedicated helper rather than reuse it; (d) the `kda_gate_lower_bound` is -5 and `kda_safe_gate` is true.) per-layer kind (KDA when `head_count_kv == 0`), KDA state (conv history for q, k, v and the `[head_dim, head_dim, n_head]` state) allocated and carried across tokens, a sequential prefill fallback first (correctness before speed; the batched prefill gate excludes KDA layers).
- [x] **8. Descriptor** `BailingMoe3Architecture` (done 2026-11-28: NotAdmitted, no NEOX (facts row `neox=False`), both gate flags and group routing through `ApplyModelSemantics`; registered; facts row regenerated; the by-name table has no bailingmoe3 entry). Candidates from the scout: `deepseek2` nearest parent.
- [~] **9. Golden (teacher-forced, llama-server 36d818e16):** short case done 2026-11-28: `ling3-probe.golden.json` (oracle prompt `[678, 7706, 300, 11406, 341]`, 16 tokens): **15 of 16, NearTie** (first mismatch at generated position 11: gap 0.030, reference margin 0.067). Layer check at position 0 (one-token prompt `The`): layers 0 to 2 agree to 1e-3; layer 3 (first MLA block) 7.5e-2 after the gate fix; the later layers 1e-2 to 9e-2. The likely source of the layer-3 gap is that the absorbed `kv_b` is rebuilt in F32 (`BuildKvBFromSplit` dequantises the Q8_0 `attn_k_b` / `attn_v_b`), while llama.cpp multiplies them as Q8_0 with a Q8 activation. Not yet tested (a Q8-faithful rebuild would be the test). **Update 2026-11-28 (later):** the long case (158-token Harwick passage, 32 tokens) is **Exact 32 of 32**. Merged golden (scratchpad `ling3-combined.golden.json`, both cases): `PASS (NearTie)` = long Exact + short 15 of 16. Layer-3 cause located: the MLA attention output before the gate matches llama.cpp `kqv_out_3` (16 heads, relative error 5e-3 overall, Q8 level), so the value path is right. The first layer-3 divergence is the MoE group choice at position 0: llama.cpp keeps groups {0, 1, 2, 7}, with group 7 at 0.205584 and group 3 at 0.204767 (margin 8.2e-4 on the biased sums), and the engine keeps group 3. Layers 1 and 2 match llama.cpp's expert sets exactly. So the short-case mismatch is a float-level group near-tie upstream of the MoE, not a structural error. Candidate fix to test later: a Q8-faithful absorbed MLA path (the F32 rebuild of `kv_b` is the only remaining numeric difference in layer 3). Original plan text: short prompt `The capital of France is` (16 tokens) and a long prompt (about 158 tokens, the Harwick passage used for MiniCPM3), both on the Q8_0 file. `admit-arch --golden` with `requireExact`.
- [ ] **10. Mutation checks on the golden:** KDA decay scalar instead of per-channel, the MLA output gate removed, the KDA gate sign flipped. Each must change the verdict.
- [ ] **11. Admission (only if Exact on both cases; otherwise stays NotAdmitted and is recorded under the owner's near-tie decision):** STATUS row, descriptor Admitted with StatusAnchor, snapshot, timed CLI runs (3 runs, median).

## Open questions (to resolve in step 3, not assumed)

- Exact `head_count_kv` layer pattern (which layers are KDA).
- Whether `swiglu_clamp_exp` / `swiglu_clamp_shexp` are present, and whether llama's `build_ffn` applies them for this arch (read `build_moe_ffn` / `build_ffn` for a clamp before coding it).
- Whether the expert-group keys are present (if `n_expert_groups > 1`, group routing applies as for bailingmoe2).
- KDA state precision and layout in the ggml op (`[S_v, S_v, H]` per sequence, stored `M[j][i]`).

## Log

- 2026-11-28: planning from the llama.cpp sources. Found that bailingmoe3 uses NORM RoPE (not NEOX), has an MLA output gate, and per-channel KDA decay that the existing GDN kernel does not support.
