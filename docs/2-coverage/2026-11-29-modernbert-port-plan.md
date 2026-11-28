# ModernBERT (`modern-bert`) encoder and reranker port plan (2026-11-29)

Status: **planned.** Steps 1 (reference read) and 2 (checkpoint pulled and verified) are done. No engine code yet. Target: the GGUF backbone and its reranker head, on the CPU, verified against llama.cpp 36d818e16 (`llama-server --reranking`, `/v1/rerank`). Encoder track, like nomic-bert and jina-bert-v2.

## Checkpoint

- `jolleyboy/gte-reranker-modernbert-base-GGUF` (third-party GGUF, converted with upstream llama.cpp's converter per its model card), revision `574c2d4ed756`, file `gte-reranker-modernbert-base-f16.gguf`, 301,060,992 bytes, SHA-256 `772b80e2bfc477e437b9f6d4ce6855cb7f2dc64042b0803bab524084a4bf48dd` (from the pull sidecar, verified by `stingray pull`). Licence on the Hub: Apache-2.0. Base model `answerdotai/ModernBERT-base`. Local: `H:/_models/gte-reranker-modernbert/`, not in the repository.
- The official `answerdotai/ModernBERT-base` has no GGUF in the search results (`docs/2-coverage/2026-11-29-encoder-track-survey.md`). This file is the only one found.

## Metadata (list-metadata, 2026-11-29)

`general.architecture` = `modern-bert`; `block_count` 22; `embedding_length` 768; `feed_forward_length` 1152; `attention.head_count` 12 (head dim 64); `attention.sliding_window` 128; `attention.sliding_window_pattern` 3; `rope.freq_base` 160000; `rope.freq_base_swa` 10000; `context_length` 8192; `attention.causal` false; `attention.layer_norm_epsilon` 1e-5; `vocab_size` 50368; `classifier.output_labels` [LABEL_0]. No `pooling_type` key, no `hidden_act` key, no classifier activation key. Tokenizer `gpt2` BPE with `tokenizer.ggml.pre` = `modern-bert`; `add_bos_token` true (CLS id 50281), `add_eos_token` true (SEP id 50282), `add_sep_token` false; pad 50283, unk 50280.

Tensors (138; weights F16, norms F32): `token_embd` [768, 50368], `token_embd_norm` [768], `output_norm` [768], `cls.weight` [768, 768], `cls.norm` [768], `cls.output.weight` [768, 1], `cls.output.bias` [1]. Per block: `attn_norm` (absent in block 0), `attn_qkv` [768, 2304], `attn_output` [768, 768], `ffn_norm` [768], `ffn_up` [768, 2304], `ffn_down` [1152, 768]. No biases on the backbone.

## Contracts this must satisfy (from the reference, 36d818e16)

1. **Embedding.** `x = LN(token_embd[id])`, LayerNorm with weight and no bias (`src/models/modern-bert.cpp` 149 to 153, `tok_norm`).
2. **Layer layout (pre-norm).** Block 0 has no attention norm (identity). Blocks 1 to 21 do `h = LN(x) * attn_norm`. QKV is one matmul, split into Q, K, V of 768 each, 12 heads of 64 (`build_qkv`, `modern-bert.cpp` 175 to 176). No bias.
3. **Rotary.** NEOX-style pairs offset by n_rot/2 (`llama-model.cpp` 3960: `LLM_ARCH_MODERN_BERT` is in the offset-pairs group). Applied to Q and K on every layer. Base: `rope.freq_base_swa` (10000) on sliding layers and `rope.freq_base` (160000) on full layers. The rule for the base is the SWA override in `get_rope_params`; read it in `llama-model.cpp` before coding.
4. **Layer pattern.** `set_swa_pattern(3, dense_first = true)` (`llama-hparams.cpp`): `is_swa(il) = (il % 3 != 0)`. Full attention on layers 0, 3, 6, 9, 12, 15, 18, 21; sliding on the rest. Non-causal everywhere.
5. **Sliding attention.** Symmetric window (`LLAMA_SWA_TYPE_SYMMETRIC`): a key is masked when `|p1 - p0| > n_swa / 2`, so with window 128 the mask starts beyond 64. Full layers: no mask. Attention scale `1/sqrt(64)`. No KV cache (`build_attn_inp_no_cache`).
6. **Attention output.** `wo` [768, 768], no bias; then `x = x + attn_out`.
7. **FFN.** `h2 = LN(x) * ffn_norm` (no bias). `u = ffn_up(h2)` [2304]. GeGLU with the **erf** GELU (`hparams.llm_ffn_op` defaults to `LLM_FFN_GEGLU_ERF` when `hidden_act` is absent): `act = gelu_erf(u[0:1152]) * u[1152:2304]` (ggml's non-swapped split, `ggml-cpu/ops.cpp` 3045 to 3061). `f = ffn_down(act)` [768]; `x = x + f`.
8. **Final norm.** `y = LN(x) * output_norm` (no bias), over all tokens (`modern-bert.cpp` 221 to 225).
9. **Pooling.** No `pooling_type` in the GGUF, so `pooling_type_cls` defaults to MEAN (`modern-bert.cpp` 26 to 29): mean over the tokens of `y`. **To verify against the golden.** HF's sequence-classification default is the CLS token; if the golden disagrees, the CLS mutant will show it.
10. **Classifier head** (`llama-graph.cpp` 4568 to 4596, applied after pooling): `z = GELU_erf(cls.weight · p + cls.bias)`; `z = LN(z) * cls.norm` (no bias); `score = cls.output.weight · z + cls.output.bias` (one value).
11. **Rerank input** (the GGUF has no rerank chat template, so `format_prompt_rerank` takes its fallback, `tools/server/server-common.cpp` 2172 to 2195): `[BOS] + tokens(query) + [EOS] + tokens(doc) + [EOS]`. `add_sep` is false, so there is no SEP. Query and doc are tokenised without special tokens.
12. **Tokenizer.** `tokenizer.ggml.pre` = `modern-bert` maps to `LLAMA_VOCAB_PRE_TYPE_GPT2` (`llama-vocab.cpp` 2519). OpenTail does not map this label: a grep found no `modern-bert` case in `PreTokenizerPatterns.cs` or `GgufTokenizer.cs`, so it falls to the unknown default with a warning. The port adds the alias to the GPT-2 group.

## What OpenTail already has, and what is missing

- Present: GGUF loading and the tokenizer path for `bert`, `nomic-bert` and `jina-bert-v2` (`EncoderPipelineFactory`); LayerNorm and RMS helpers used by the encoders; NEOX rotary (`GemmaEmbeddingEncoder`); the erf GELU in the HF BERT path; a pooled-head pattern (`HfCrossEncoderPipeline` for HF rerankers).
- Missing: a `modern-bert` encoder (LayerNorm without bias, the layer-0 identity attention norm, the symmetric sliding window, fused QKV and fused GeGLU), the classifier head with the erf GELU and the head LN, the `modern-bert` pre-tokenizer alias, the rerank input builder (BOS and EOS framing), and the factory routing.

## Steps

- [x] 1. Read the reference: `src/models/modern-bert.cpp`; `set_swa_pattern`; the classifier head order (`llama-graph.cpp` 4568 to 4596); the rotary group; the GeGLU split; the rerank input builder (`tools/server/server-common.cpp`).
- [x] 2. Checkpoint pulled (`stingray pull`, SHA-256 verified) and metadata and tensors read (above).
- [x] 3. Golden inputs (done 2026-11-29; draft at `scratchpad/modernbert-rerank-draft.json`, to be committed with the test): run `llama-server` (36d818e16, CPU) with `--reranking` on the file. Check that `/v1/rerank` exists and returns a score per document. Record the token ids of the query and doc (`llama-tokenize --ids`) and the scores for 3 to 4 (query, document) pairs: short; a sentence; a passage past 128 tokens so the sliding window is exercised; and a pair with a very short document. Measured: `llama-server --reranking` (36d818e16, CPU) serves `/v1/rerank`. Query `What is the capital of France?` (7 core tokens) against four documents: `Paris is the capital and largest city of France.` 3.348278 (10 core tokens); `Bananas are a good source of potassium.` -2.521116 (9); a 1727-character passage of 392 core tokens 0.787122; `Yes.` 0.100591 (2). The reference's `/v1/rerank` input for a pair is `[50281] + query + [50282] + doc + [50282]` (20, 19, 402 and 12 tokens), which matches contract 11 and the framing in the draft. A second query (`How do I reset my password?`) scores 2.313337 and -2.262173.
- [x] 4. Tokenizer parity (done 2026-11-29: the `modern-bert` label is an alias of the GPT-2 split in `PreTokenizerPatterns`; `ModernBertTokenizerTests` 3 of 3, none skipped, query and two document ids equal the reference's; the mutant without the alias fails the recognition test; the ids do not change because the unknown-label fallback is the same GPT-2 split, so the alias changes recognition, not ids): add the `modern-bert` GPT-2 alias. Check our ids against `llama-tokenize --ids` on the golden texts.
- [x] 5. `ModernBertEncoder` (contracts 1 to 10) and the classifier head, in `src/OpenTail.Stingray.Engine/Encoders/`. Done 2026-11-29: `ModernBertEncoder.cs` (block 0 without an attention norm; sliding pattern read as llama does, the GGUF scalar or 3, dense first; symmetric window, masked beyond window/2); `ModernBertRerankPipeline.cs` (framing 11, the document is cut first when a pair does not fit, a raw logit score); routing in `EncoderPipelineFactory.CreateReranker` before the bi-encoder fallback (`IsGgufModernBert`). Engine builds with 0 errors and 0 warnings. Embeddings are not routed for modern-bert yet (open item).
- [x] 6. Named heavy test on the real file. Done 2026-11-29: `ModernBertRerankGoldenTests` 3 of 3, none skipped, 4.7 s wall. Measured largest |score − llama-server|: first query (4 documents) 1.01638e-3, second query (2 documents) 4.61578e-4 (both measured with the tolerance temporarily at 0, read from the failure messages, then restored). The tolerance is 2e-3, about twice the largest measured gap. Token totals equal the server's usage (453 and 48). The reference is `Fixtures/modernbert-rerank-llama.json` (core ids, framed ids and scores from llama-server 36d818e16). The framing test needs no weights.
- [x] 7. Synthetic tests (Fast). Done 2026-11-29: `ModernBertSyntheticTests` 5 of 5, 1.8 s. Covers the layer pattern (full on 0, 3, ..., 21), routing (modern-bert yes, nomic-bert no), the loader's pattern (block 0 full, block 1 sliding), the symmetric window (a key at distance 65 leaves query 0 unchanged, below 1e-6; a key at distance 64 moves it by more than 1e-4), and a no-window control in which the distance-65 key is seen (more than 1e-4). Not covered here: the GeGLU half split and block 0's identity norm; the golden and the mutants test them.
- [x] 8. Mutants on the named test (each must fail). Done 2026-11-29: seven mutants, run one at a time (each rebuilt the Fast and Embeddings projects, then ran `ModernBertSyntheticTests` and `ModernBertRerankGoldenTests`; the source was restored byte for byte afterwards and the rebuild passed). Every mutant fails at least one test:
  - M1 window off (`half = int.MaxValue`): synthetic window test; golden first query.
  - M2 RoPE off (Q and K): golden, both queries. The synthetic tests do not catch it.
  - M3 GELU tanh approximation instead of erf in GeGLU: golden, first query only. The second query does not catch it, and the synthetic tests do not either.
  - M4 CLS pooling (first token) instead of mean: golden, both queries.
  - M5 classifier head skipped (`p[0]` as the score): golden, both queries.
  - M6 query and document swapped in the pair: golden, both queries.
  - M7 BOS missing from the framed input: golden, three tests (both queries and the framing test).
  The golden is therefore the only test that catches RoPE and the GELU variant. That is accepted; the gap is recorded here, not hidden.
- [x] 9. Timed rerank (3 runs, median). Done 2026-11-29. Ours: `stingray rerank -m <gguf> -f <four documents>`, the CLI stopwatch covers the rerank call only (model load excluded), 453 tokens, three fresh processes: 1590, 1672 and 1712 ms, median 1672 ms. Reference: llama-server 36d818e16 on the same file, CPU, after one unrecorded warm-up request, three `/v1/rerank` requests on the same body: 0.259, 0.256 and 0.282 s, median 0.259 s. By median the port is about 6.5 times slower. Threads were not pinned on either side, so this is a rough figure. The CLI label fix (`Cross-Encoder`) was checked in the same run. The STATUS row was added after these runs (🟢 🔬 CPU, Notes give the speed gap).
- [ ] 10. Performance pass and DRY pass (CLAUDE.md rule 7). Open: the port is not finished until both are done. The starting measurement is the 6.5x gap above; a change is kept only if a measured run is faster. Status 2026-11-29: DRY pass done (step 10b); performance round 1 done (step 10a); the box stays open for the items under "Still open" below.
  - 10a. Performance, round 1 (done 2026-11-29). Measured in one session: Release CLI, five fresh processes per row, the CLI stopwatch around the call only (model load excluded), 410 tokens for embed and 453 for rerank, threads not pinned on either side. llama-server 36d818e16 on the same file, CPU, one unrecorded warm-up, five timed requests. Scores and vectors checked after each change (golden tests green after the attention, GELU and exp changes; max component drift from the start 5.2e-8 on the embedding vectors).

    | Step | Embed median (range) | Rerank median (range) |
    |---|---|---|
    | Start (f3a10d99, before the pass) | 1550 ms (1522–1658) | 1660 ms (1602–1784) |
    | 1. Attention per head as the packed GEMM (S = QKᵀ, ctx = PV), softmax over the window only | 948 ms (883–987) | not measured |
    | 2. Rope cos/sin tables once per layer (output byte-identical) | 891 ms (841–937) | not measured |
    | 3. GeGLU erf-GELU through `ErfGelu.InPlace` (AVX2) | 752 ms (707–822) | not measured |
    | 4. Softmax exp through `ExpKernels.ExpInPlace` (`TensorPrimitives.Exp` measured about 7 ns per element) | 580 ms (567–596) | 655 ms (633–691) |
    | 10b. DRY: `ModernBertCheckpoint` shared by both pipelines (output byte-identical) | 584 ms (562–630) | 654 ms (618–664) |
    | 5. Round 2: LayerNorm sums in double across four AVX lanes (embed vectors identical). Rotated A/B: embed 575 ms (545–590) against the previous build's 615 ms (598–641), eight rounds, faster in all eight pairs; rerank 605 ms (571–643) against 643 ms (607–661), six rounds, faster in five | 575 ms (A/B) | 605 ms (A/B) |
    | llama-server 36d818e16 (same session) | 236 ms (227–247) | 266 ms (252–289) |

    Left after round 1: about 2.5 times the reference on both paths. The embed profile before step 4 (instrumented build, not kept) put about 300 ms of the 580 in the packed GEMMs (QKV with its norm about 120, GeGLU up about 80, Wo about 40, down about 45), so the shared `PackedSgemmF32` kernel is the largest remaining cost. Attention copies (per-head K and Vᵀ, about 35 ms) and the double-precision LayerNorm (two per layer) are smaller items.
  - 10c. Finding: `ExpApprox256`'s comment said relative error about 1.5e-7 on [-87, 88]. `ExpKernelsTests` measured about 2.8e-6 at x ≈ -52 and 3.4e-6 at x ≈ -71, so the comment was corrected (`SimdKernels.cs`, doc only). The softmax error that reaches the output is far below the golden tolerance (max drift 5.2e-8). `Mamba1Kernels.cs` quotes the same 1.5e-7 figure; not changed here.
  - 10b. DRY (done 2026-11-29): the GGUF load, the tokenizer and encoder load, the failure cleanup and the dispose were duplicated in `ModernBertRerankPipeline` and `ModernBertEmbeddingPipeline`. Moved to `ModernBertCheckpoint` (internal). The public API is unchanged; the embed output is byte-identical to the pre-DRY build.
  - Still open (blocks ticking this box): (i) the shared `PackedSgemmF32` kernel, about half of the embed time now (about 300 ms of about 575). It is used by other models, so a change there needs their goldens and is a separate item (`docs/4-performance`), not a ModernBERT edit. (ii) The per-head copies in `Attention`: V has to be transposed for the GEMM, the transposition is inherent, and a blocked copy might save about 2 to 3%; not tried. The LayerNorm item from round 1 is done (round 2, step 5 above). Each remaining item is kept only if a measured run is faster.

## Open items

- Whether the 36d818e16 `llama-server` in `build-cpu-evalcb` has `--reranking` and `/v1/rerank` (checked at step 3).
- The rank pooling (mean or CLS) is decided by the golden, not by reading.
- Licence: the Hub pages checked give Apache-2.0 for both the base model and the GGUF. No licence wording is added to the repository.

## Embedding route (owner approved 2026-11-29: "worth a try, sure. Go ahead")

Contracts, verified in the 36d818e16 tree (not from memory):

- E1. Framing: `[BOS] + tokens + [EOS]`, since the GGUF sets `add_bos_token` and `add_eos_token` (BOS 50281, EOS 50282). Checked by the golden's prompt token counts.
- E2. Pooling MEAN over the final-normed states of every token (`src/llama-graph.cpp`, `build_pooling`, case `LLAMA_POOLING_TYPE_MEAN`). No classifier head: the head is built only under case `RANK` (`llama-graph.cpp`, the RANK branch).
- E3. Output: 768 dimensions, L2-normalised by default (`common/common.h` 646: `embd_normalize = 2`, and the server applies it, `tools/server/server-context.cpp` 2482).
- E4. No decision head. `src/models/modern-bert.cpp` 37 reads `decision.block_count` as optional with default 0, and the GGUF has no such key (checked from the header).
- E5. Refused, as in the Gemma pipeline: a `Dimensions` value other than 768 (no Matryoshka), and any pooling other than `Mean`.

Steps:

- [x] 11. Golden. Done 2026-11-29: llama-server 36d818e16 with `--embedding --pooling mean` on the file, `POST /v1/embeddings` with three inputs. Prompt tokens 410 (framed lengths 12, 394 and 4), vectors 768-dimensional and unit norm (the server's default normalisation, `embd_normalize = 2`). Fixture `Fixtures/modernbert-embedding-llama.json`; each framed input is checked against the server's total.
- [x] 12. Implementation. Done 2026-11-29: `ModernBertEncoder.HiddenSize`; `ModernBertEmbeddingPipeline.cs` (IEmbeddingPipeline; framing E1, mean pooling E2, normalisation E3, refusals E5); `EncoderPipelineFactory.CreateEmbedding` routes modern-bert before the `EmbeddingEngine` fallback. Engine builds with 0 errors and 0 warnings.
- [x] 13. Tests. Done 2026-11-29. `ModernBertEmbeddingGoldenTests` 4 of 4, none skipped (routing, the golden, framing with the reference ids, and cutting to the context). Measured gaps against llama-server: largest component 1.39e-5, smallest cosine 0.99999988; bounds tightened to 1e-4 and 0.99999. Deviations: (a) no Fast synthetic embedding test, because the synthetic GGUF has no tokenizer, so `Load` cannot run; the framing and the golden cover it. (b) No classifier-head mutant: `Embed` never reaches the head (it exists only in `Score`). Mutants, one at a time, each run against the embedding golden and the rerank golden: E1 no normalisation fails the embedding golden; E2 EOS replaced by BOS fails the embedding golden and both framing tests; E3 CLS pooling fails the embedding golden and both rerank queries; E4 final norm skipped fails the embedding golden and both rerank queries. Each source file was restored byte for byte. Fast synthetic (`ModernBertSyntheticTests` 5 of 5) and `GemmaEmbeddingSyntheticTests` (4 of 4) still pass after the change.
- [x] 14. Timed embed (3 runs, median) against llama-server; update the STATUS row and the encoder doc (the reranker-only text changes). Done 2026-11-29. Ours: `stingray embed -m <gguf> -f <the three golden inputs>` (410 tokens; the CLI stopwatch covers the embed call only, model load excluded), three fresh processes: 1543, 1617 and 1494 ms, median 1543 ms. llama-server 36d818e16 `POST /v1/embeddings` with the same three inputs in one request (`--embedding --pooling mean`, CPU, one unrecorded warm-up): 0.227, 0.236 and 0.247 s, median 0.236 s; `prompt_tokens` 410. So about 6.5 times slower, the same gap as the rerank path (step 9). Caveat: the CLI embeds the three inputs one after another in one call, llama-server gets them in one request. Threads not pinned on either side (no `-t`, no `STINGRAY_CPU_THREADS`). STATUS row, backlog item 6 and encoder doc section 4 now carry the figures. Scratch files (inputs, timing logs, response JSON) are in the session scratchpad, not the repo.

## Log

- 2026-11-29: plan opened. Steps 1 and 2 done; no engine code yet.
- 2026-11-29: steps 3 and 4 done (golden inputs; tokeniser alias pushed in ad687f99).
- 2026-11-29: steps 5 to 7 done (encoder, rerank pipeline, routing; golden 3 of 3 with measured gaps 1.02e-3 and 4.6e-4; synthetic 5 of 5). Step 8 (mutants) next. Architecture literal ratchet (`ArchitectureCapabilitiesBaselineTests`) still passes, 14 of 14, with the two new `"modern-bert"` literals in `PreTokenizerPatterns.cs`; the baseline was not changed.
- Open: the modern-bert embedding endpoint is not routed (`CreateEmbedding` falls to the decoder `EmbeddingEngine`, which does not know this architecture). Whether to serve the backbone's mean-pooled embedding is a scope decision, not made here.
