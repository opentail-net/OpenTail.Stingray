# qwen4exp: older vs newer GGUF layout (name by name)

> **Completed; moved from `docs/plans/qwen4exp-layout-diff.md` on 2026-12-22.** The layout work is in the code and the model runs. Its open list was overtaken by the later goldens, perplexity comparison and live runs. The loader refuses a file that carries `per_layer_token_embd.scale`.

Date: 2026-12-08. Plan: `C:\Git-Public\example\scratch\plans\accuracy-layer-compare-and-qwen4-layout.md` (Part B, B1).

Sources:
- Upstream (new): `C:\Git-Public\example\llama.cpp\src\models\qwen4exp.cpp` (read in full) and `src\llama-arch.cpp` (tensor and key names). The plan says de96f03; this coder could not run `git` in that checkout (sandbox rule), so the revision is not re-confirmed here.
- Port: `src\OpenTail.Stingray.Engine\Qwen4ExpTensorSet.cs`, `Qwen4ExpAlpha.cs`, `Qwen4ExpForwardPass.cs` (ExecutePle, Forward, ExecuteGdnMixer, QsaAppend, ExecuteMoe).
- File: header of `K:\_other_models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf`, read by a header-only script (no tensor data read, no model load). Shard 1 holds the metadata (63 keys) and **no tensors** (`tensors=0`); shards 2 and 3 hold 118 and 764 tensors and only 3 keys each.

## Upstream semantics that matter (verified in qwen4exp.cpp)

- **No block-level `attn_norm`, `post_attention_norm` or `output_norm`.** The block input is `build_hc_mix(res_hc, hc_attn_norm, ...)`. `hc_attn_norm` is a grouped RMSNorm over each of the `hc` streams with a `[n_embd, hc]` gamma. The head uses `hc_head_norm` the same way (`build_hc_mix` with no inject). Grep of the upstream file for `attn_norm|post_attention_norm|output_norm` returns only comments and `hc_attn_norm` lines.
- **Merged pairs (`create_merged`).** When the merged tensor exists, the converter wrote `[a | b]` rows: `attn_qkv_gate` = `[attn_qkv ; attn_gate]`, `ssm_beta_alpha` = `[ssm_beta ; ssm_alpha]`, `hc_*_down_inject` = `[hc_*_down ; hc_*_inject]`. Confirmed from the views: `build_qkvz` takes qkv = first `conv_dim` rows and z = last `value_dim` rows; `build_layer_attn_linear` takes beta = rows `[0, H)` and alpha = rows `[H, 2H)`; `build_hc_mix` takes lo = first `n_lo = ne[1] - hc` rows and inject = the last `hc` rows.
- **Inject scaling.** `build_hc_mix` scales lo and inject by `1/hc` in both the merged and the separate path. `build_hc_combine` uses `2*sigmoid(inject)`. The port applies `1/hc` inside `Combine` instead; the result is identical.
- **Indexer keys use dots.** `LLM_KV_ATTENTION_INDEXER_{HEAD_COUNT,KEY_LENGTH,TOP_K}` = `%s.attention.indexer.{head_count,key_length,top_k}`. `LLM_KV_EMBEDDING_LENGTH_PER_LAYER` = `%s.embedding_length_per_layer_input`.
- **QSA** (`build_layer_attn`): sparse selection only when `compress_ratios[il] > 0`; otherwise dense. Pools are blocks of `kpool` cells in cache order; the pooled key is the mean of raw indexer keys, then RMSNorm (`index_k_norm`), then RoPE at the first member's position. Score = unweighted sum of ReLU head scores scaled by `1/sqrt(idx_dim)`, top `top_k/kpool` pools, plus the incomplete tail.
- **PLE** (`build_ple`): key and value from `ple_key`/`ple_value` on the per-layer embedding; grouped norms; gate = `sigmoid(sgn(s)*sqrt(max(|s|,1e-6)))` with `s = <key,query>/sqrt(n_embd)`; `gated = value * gate`; conv on `ple_norm_conv(gated)`, dilation = ngram size, then SiLU; result `hidden += gated + conv_out`.
- **MoE**: softmax router, top-k, renormalise, optional `expert_weights_scale`; shared expert scaled by `sigmoid(ffn_gate_inp_shexp . x)`.

## Metadata keys (file vs port)

| Key (file, 35B shard 1) | Upstream name | Port before | Port after (B2) | Match |
|---|---|---|---|---|
| `qwen4exp.attention.indexer.top_k` = 2048 | `attention.indexer.top_k` | read `attention.indexer_top_k` = 0 | dotted first, underscore fallback = 2048 | was NO |
| `qwen4exp.attention.indexer.head_count` = 4 | dotted | read underscore = 0 | 4 | was NO |
| `qwen4exp.attention.indexer.key_length` = 128 | dotted | read underscore = 0 | 128 | was NO |
| `qwen4exp.embedding_length_per_layer_input` = 128 | `embedding_length_per_layer_input` | read `embedding_length_per_layer` = 0 | 128 | was NO |
| `qwen4exp.hyper_connection.low_rank` = 256 | same | same | 256 | yes |
| `qwen4exp.hyper_connection.count` = 4 | same | same | 4 | yes |
| `qwen4exp.attention.compress_ratios` = [0,0,0,4,...] (40) | same | same | same | yes |
| `qwen4exp.attention.recurrent_layers` (40 bools) | same | same | same | yes |
| `qwen4exp.full_attention_interval` = 4 | same | same | same | yes |
| `qwen4exp.ple.layers` = [1] | same | same | same | yes |
| `qwen4exp.ple.{ngram_size,heads_per_ngram,conv_kernel,eos_token_id,image_token_id,layer_multipliers,head_offsets,head_vocab_sizes}` | same | same | same | yes |
| `block_count` 40, `embedding_length` 2048, `attention.head_count` 16, `head_count_kv` 2, `key_length` 256, `expert_count` 256, `expert_used_count` 8, `expert_feed_forward_length` 512, `expert_shared_feed_forward_length` 512, `ssm.*` (conv 4, state 128, group 16, dt_rank 32, inner 4096), `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0] | same | same | same | yes |
| `expert_weights_scale` | absent in file | 0 = unscaled | unscaled | yes (as file) |

The two wrong indexer keys mattered more than a wrong name. With `IndexerKeyLength` = 0 the port used `_headDim` = 256 for the indexer key width, but `index_k_proj` (`indexer.k_proj`) has 128 rows. `MatVec(IndexKProj, input, rawIdxK)` with `rows = 256` reads past that tensor's end. With `IndexerTopK` = 0 the selection was silently disabled (dense attention). Both are fixed by the key change.

## Tensors (block 0 = GDN, block 1 = GDN with PLE, block 3 = QSA; globals)

| Tensor (file) | Upstream name / shape | Port name / expectation | Match | Note |
|---|---|---|---|---|
| `blk.N.attn_norm.weight` | none | none in `Qwen4Exp*` | n/a | The error text comes from `HybridGdnForwardPass.cs:551`, not from the qwen4exp path (see open item 1). |
| `blk.N.post_attention_norm.weight` | none | none | n/a | |
| `blk.N.hc_attn_norm.weight` [8192] | `hc_attn_norm` `[n_embd, hc]` | `HcAttnNorm` flat `hc*embd` | yes | Port `Mix(wNorm)` is per-stream, same as upstream. |
| `blk.N.hc_attn_up.weight` [256 x 8192] | `hc_attn_up` `[hc_lr, hc_dim]` | `HcAttnUp` | yes | |
| `blk.N.hc_attn_down_inject.weight` [8192 x 260] | merged `[down ; inject]` | `HcAttnDown` [8192 x 256] + `HcAttnInject` [8192 x 4] | was NO, yes after split | B2: zero-copy row views; rows `[0,256)` down, `[256,260)` inject. |
| `blk.N.hc_ffn_norm/up` | same | same | yes | |
| `blk.N.hc_ffn_down_inject.weight` [8192 x 260] | merged | `HcFfnDown` / `HcFfnInject` | was NO, yes after split | Same as attn. |
| `blk.N.attn_qkv_gate.weight` [2048 x 12288] | merged `[qkv ; gate]` | `AttnQkv` [2048 x 8192] + `AttnGate` [2048 x 4096] | was NO, yes after split | `conv_dim` = 2*16*128 + 32*128 = 8192; `value_dim` = 4096. |
| `blk.N.ssm_beta_alpha.weight` [2048 x 64] | merged `[beta ; alpha]` | `SsmBeta` [2048 x 32] + `SsmAlpha` [2048 x 32] | was NO, yes after split | `H` = dt_rank = 32. |
| `blk.N.ssm_conv1d.weight` [4 x 8192] | same | same | yes | |
| `blk.N.ssm_dt.bias` [32], `blk.N.ssm_a` [32] | same | same | yes | |
| `blk.N.ssm_norm.weight` [128], `ssm_out.weight` [4096 x 2048] | same | same | yes | Gate is sigmoid (`useSigmoidGate: true`), same as upstream `build_norm_gated`. |
| `blk.N.attn_q/k/v/output.weight` [2048 x 8192], [2048 x 512], [2048 x 512], [4096 x 2048] | same | same | yes | |
| `blk.N.attn_q_norm/attn_k_norm.weight` [256] | same | same | yes | |
| `blk.N.indexer.q_proj.weight` [2048 x 512] | `indexer.q_proj` | `index_q_proj` | name NO, fallback added (B2) | 4 heads x 128. |
| `blk.N.indexer.k_proj.weight` [2048 x 128] | `indexer.k_proj` | `index_k_proj` | name NO, fallback added (B2) | |
| `blk.N.indexer.q_norm/k_norm.weight` [128] | `indexer.q_norm/k_norm` | `index_q_norm/index_k_norm` | name NO, fallback added (B2) | |
| `blk.N.ffn_gate_inp.weight` [2048 x 256] (F32) | same | same | yes | |
| `blk.N.ffn_{gate,up,down}_exps.weight` (Q4_K) | same | same | yes | Fused `ffn_gate_up_exps` also handled by the port (not in this file). |
| `blk.N.ffn_{gate,up,down}_shexp.weight`, `ffn_gate_inp_shexp.weight` [2048] | same | same | yes | Shared gate = sigmoid, as upstream. |
| `blk.1.ple_key.weight` [2048 x 8192], `ple_value` [2048 x 2048] | same | same | yes | |
| `blk.1.ple_norm_key/query/conv` [8192], `ple_conv1d` [4 x 8192] | same | same | yes | |
| `per_layer_token_embd.weight` [128 x 160003584] (IQ4_NL) | same | same, dims read from row width | yes | Row width now 128 (key fix). Max row index needed = 150002747 + 10000339 < 160003584. |
| `token_embd.weight` [2048 x 248320] (Q8_0) | same | same | yes | |
| `output.weight` [2048 x 248320] (Q8_0) | same | same | yes | |
| `output_hc_norm.weight` [8192], `output_hc_down.weight` [8192 x 256], `output_hc_up.weight` [256 x 8192] | `output_hc_{norm,down,up}` | same (`Require`) | yes | Head mix is the output norm (no `output_norm`). |
| `blk.40.*` (MTP) | - | - | n/a | No block 40 in the file, so no MTP head. |

## Semantics checked against the port

- **HC mix and combine** (`Qwen4ExpGatedResidual.Mix/Combine`): match upstream `build_hc_mix` and `build_hc_combine` (grouped RMSNorm, `silu(down*xn/hc)`, `up*lo`, `xn*sigmoid(gate)`, mean over streams, `2*sigmoid(inject)` residual scatter). Port applies Q8-block rounding of matmul inputs (`RoundActivations`), which llama.cpp does for quantised weights; not changed.
- **Forward order** (`Qwen4ExpForwardPass.Forward`): PLE, HC mix, token mixer, HC combine, HC mix, MoE, HC combine, head mix, logits. Matches `graph::graph` in upstream.
- **PLE** (`ExecutePle`): matches `build_ple` (see upstream list above). Edge case: `sgn(0)`: upstream gives gate 0.5; port gives sigmoid(1e-3). Not changed (exact-zero dot only).
- **MoE** (`ExecuteMoe`, `Qwen4ExpMoeRouting`): softmax over all router logits, top-k, renormalise, shared sigmoid gate. Matches upstream.

## Decisions taken in B2/B3

1. Newer names win when present; older names are used otherwise. The Flash Next (older) path resolves exactly as before: no merged tensor is present, so `FindPair` returns the same `Find` results, and the indexer and metadata fallbacks take the old names.
2. Merged pairs are split as zero-copy row views (`RowView`: byte offset = row * `DTypeInfo.ByteSize(cols, dtype)`). No dequantisation or re-layout at load time. The forward pass is unchanged.
3. A merged tensor whose row count does not equal the sum from the hyperparameters throws at load with the tensor name and both numbers.
4. Merged tensors without hyperparameters (only possible from the MTP head, which passes none) throw with a clear message. The MTP head only uses the older names.
5. Metadata: dotted indexer and `embedding_length_per_layer_input` keys first, underscore/old keys second.

## Open (not done in this pass)

1. **Which command produced the reported `attn_norm` error.** The qwen4exp descriptor path (`Qwen4ExpArchitecture.BuildForwardPass`, used by `RuntimeInstance`) never reads `blk.N.attn_norm`. The only route to `HybridGdnForwardPass` for this architecture is `PerplexityCommand.cs:441` (`hp.IsHybridSsm`). If the failing run was `stingray perplexity`, this change does not fix it; that route needs its own decision (not in Part B). Check the stack trace before the B5 load test.
2. **QSA selection beyond the top-k window.** Verified structurally (pool size 4, RoPE at first member, cache-order blocks, tail kept) but not line by line against the new upstream `kpool` rules (`kpool_select_tail`, `kpool_by_order`, the fused top-k mask). With `top_k` = 2048 the selection only changes the result for contexts longer than 2048 tokens (512 pools x 4 cells). Open for long-context tests.
3. **PLE hash (`_pleHasher`) and per-head row indices** not re-verified line by line this pass (names and widths were checked).
4. **Recurrent (GDN) kernel** (conv state, delta rule, l2 norm) not re-verified; shared with the Qwen3.5 kernels and unchanged.
5. **`per_layer_token_embd.scale`** (FP8 table) is absent in this file. Upstream multiplies the gathered rows by it; the port's handling was not checked. Not needed for the 35B.
6. **Older upstream (bed0a8566).** The port's comments cite old line numbers (`qwen4exp.cpp:314-398`, `1390-1478`). The current upstream has different line numbers. The old source was not available to diff against, so the claim "same math as bed0a8566" is not re-verified.
7. **Real-weight verification.** Nothing here runs a forward pass. The 35B load and the first token are for the orchestrator (B5).
