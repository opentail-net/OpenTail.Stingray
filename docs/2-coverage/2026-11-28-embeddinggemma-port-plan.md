# EmbeddingGemma (`gemma-embedding`, GGUF) port plan (2026-11-28)

Status: **encoder track done (2026-11-28).** Goldens, mutants, synthetic tests and the timed embed are in; the STATUS row and the wave-plan log are written in the same commit. Open: `gemma-embedding2` (not started), and the untested cases listed under Open items. Target: ggml-org EmbeddingGemma-300M, Q8_0, on the CPU, as an embedding model (encoder track, like nomic-bert and jina-bert-v2). Verified against llama.cpp 36d818e16 `/v1/embeddings` (normalised), with the dense head applied.

Reference: llama.cpp `36d818e16`:
- `src/models/gemma-embedding.cpp` (168 lines): loader and graph.
- `src/llama-model.cpp` 3730: `build_dense_out` applies `dense_2` and `dense_3` after pooling, when the tensors are present and `cparams.embeddings` is set (`src/llama-graph.cpp`, `build_dense_out`).
- `src/llama-model.cpp` 3079: `is_swa(il) ? rope_freq_base_train_swa : freq_base` (the layer's rotary base).
- `src/llama-model.cpp` 4339 and `src/llama-model.h` 1164: `load_swa_pattern(ml, 6)`, `dense_first = false`; `llama-hparams.cpp` 8 to 15: `is_swa_impl[il] = (il % 6 < 5)`.
- `src/llama-hparams.h` 585 to 595: `LLAMA_SWA_TYPE_SYMMETRIC` masks a key when `|p1 - p0| > n_swa / 2`.
- Rotary: `llama-model.cpp` 3985 to 4039: `LLM_ARCH_GEMMA_EMBEDDING` is in the NEOX group.

## Checkpoints

- Q8_0 (the target): `ggml-org/embeddinggemma-300M-GGUF` at revision `0f741b5a6585bd53aeb15cd1372c56f2a0f65e12`, file `embeddinggemma-300M-Q8_0.gguf`, 333,590,944 bytes, SHA-256 `b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63`. Local: `E:\_models\embeddinggemma-300m-q8\`. The licence is not stated by the scout; the Hub model is Google's Gemma, under its terms, which the project does not redistribute.
- F16 (for the arithmetic check): `embeddinggemma-300M-f16.gguf`, 621,867,424 bytes, SHA-256 `b1390dd5fdb3aeca7d52b7b6325016c4b4590eaedcf87caaaa6897b1353d97bc`, made from the Q8_0 file by `llama-quantize` (b10306, `--allow-requantize`). Its weights are the Q8_0 values stored as F16, so the F16 golden compares both sides on identical numbers. It is not a native F16 checkpoint. Local: `E:\_models\embeddinggemma-300m-f16\`.

## Metadata and layout (`list-metadata`, `list-tensors`, 2026-11-28)

- `gemma-embedding.block_count` 24, `embedding_length` 768, `feed_forward_length` 1152, `attention.head_count` 3, `attention.head_count_kv` 1, `attention.key_length` 256, `attention.value_length` 256, `attention.layer_norm_rms_epsilon` 1e-6, `attention.sliding_window` 512, `rope.freq_base` 1e6, `rope.freq_base_swa` 1e4, `context_length` 2048, `vocab_size` 262144, `pooling_type` 1 (mean), `dense_2_feat_in` 768 / `_out` 3072, `dense_3_feat_in` 3072 / `_out` 768. No `sliding_window_pattern` key (the default pattern 6 applies).
- Tokenizer: `tokenizer.ggml.model` = `llama` (SentencePiece), `pre` = `default`; `add_bos_token` true (BOS id 2), `add_eos_token` true (EOS id 1), pad 0, unk 3.
- Tensors (316): globals `token_embd.weight` [768, 262144] Q8_0 (204 MiB), `output_norm.weight` [768] F32, `dense_2.weight` [768, 3072] Q8_0, `dense_3.weight` [3072, 768] Q8_0. Per block (12): `attn_norm`, `attn_q` [768, 768], `attn_k` [768, 256], `attn_v` [768, 256], `attn_q_norm` [256], `attn_k_norm` [256], `attn_output` [768, 768], `post_attention_norm` [768], `ffn_norm` [768], `ffn_gate` [768, 1152], `ffn_up` [768, 1152], `ffn_down` [1152, 768], `post_ffw_norm` [768]. **No bias tensors. No position table.**

## Contracts this must satisfy (from the reference)

1. **Embedding.** `x = token_embd[id] · sqrt(768)` (`build_inp_embd(..., sqrtf(n_embd))`). No position or token-type addition.
2. **Layer (pre-norm).** `h = RMS(x) · attn_norm`. `q = attn_q · h` (3 heads × 256), `k = attn_k · h`, `v = attn_v · h` (1 head × 256). `q_h = RMS_256(q_h) · attn_q_norm`, `k = RMS_256(k) · attn_k_norm` (per head, over 256; eps 1e-6). NEOX rotary over the full 256 dims: base `1e4` on sliding layers, `1e6` on full layers. Q is scaled by `1/sqrt(256)` (`f_attention_scale`); the attention scale is then 1.0.
3. **Attention.** Non-causal over the whole input. Sliding layers (`il % 6 < 5`: layers 0 to 4, 6 to 10, 12 to 16, 18 to 22): a key is masked when `|i - j| > 256` (`n_swa / 2`, symmetric). Full layers (5, 11, 17, 23): no mask. GQA: the 3 query heads share the single KV head. `ctx` concatenated (3 × 256 = 768) then `attn_output` (no bias).
4. **Post-attention norm and residual.** `a = RMS(attn_out) · post_attention_norm`; `sa = x + a`.
5. **FFN.** `h2 = RMS(sa) · ffn_norm`; `act = gelu_tanh(ffn_gate · h2) ⊙ (ffn_up · h2)` (1152); `f = ffn_down · act` (768); `fo = RMS(f) · post_ffw_norm`; `x = sa + fo`. The GELU is the tanh form (`LLM_FFN_GELU`, `LLM_FFN_PAR`, ggml `gelu`).
6. **Output.** `y = RMS(x) · output_norm` per token. Mean-pool over all tokens (BOS and EOS included, as `llama-server`). Then `dense_2` (768 → 3072, no bias) and `dense_3` (3072 → 768, no bias) on the pooled vector (`build_dense_out`, after pooling). Then L2-normalise (server default).
7. **Tokenizer.** SentencePiece (`llama`), BOS and EOS added (per the GGUF keys). Ids must equal `llama-tokenize --ids` on every golden text.

## Engine design (as built)

- `src/OpenTail.Stingray.Engine/Encoders/GemmaEmbeddingEncoder.cs`: loads the GGUF tensors. `token_embd` is **not** dequantised as a whole (262144 × 768 floats would be 805 MB); a row is dequantised per token (`SimdKernels.DequantRow`). Layer weights are dequantised to F32 `PackedLinearF32` as the other encoders do.
- `GemmaEmbeddingPipeline : IEmbeddingPipeline` (`GgufTokenizer` SentencePiece ids with BOS and EOS added from the GGUF keys, mean pooling, dense head, L2 normalisation). `Embed` goes through `Tokenize`.
- `EncoderPipelineFactory`: `IsGgufGemmaEmbedding` routes `gemma-embedding` to `GemmaEmbeddingPipeline`, checked before the bert branch. `IsGgufBertEncoder` does **not** accept it (the first draft of this plan said it would; the code never routed it there).
- `TransformerEncoder.GeluTanhInPlace` and `ReadGgufF32` are `internal` so the gemma encoder shares them. No behaviour change.
- No registry entry (encoders are not text generation).

## Steps

- [x] 1. Read the reference: loader and graph, `build_dense_out`, the swa pattern, the symmetric mask, the rotary bases, the NEOX group.
- [x] 2. Scout (`ggml-org/embeddinggemma-300M-GGUF` @ `0f741b5a`, Q8_0 333,590,944 bytes); download, SHA-256 verified; metadata and tensors read (above).
- [x] 3. Reference goldens from llama-server 36d818e16 (`/v1/embeddings`, normalised) on four texts of 9, 7, 155 and 461 tokens. The 461-token text is past the 256-key half-window, so the mask is exercised. Q8_0 golden: `EmbeddingGoldens/gemma-embedding.embedding.json`; F16 golden: `gemma-embedding.f16.embedding.json`.
- [x] 4. Tokenizer parity: the golden test asserts the ids against `llama-tokenize` for each text before it compares any vector. All four are equal.
- [x] 5. `GemmaEmbeddingEncoder` (contracts 1 to 6), `GemmaEmbeddingPipeline`, routing in `EncoderPipelineFactory`. Engine and test projects build clean (`TreatWarningsAsErrors`).
- [x] 6. Named heavy tests (real weights, skipped loudly when absent). `GemmaEmbedding_Q8_EmbeddingMatchesTheRecordedReference`: maxAbs ≤ 3.5e-3, cosine ≥ 0.9995. Measured: maxAbs 0.00313 to 0.00328, cosine 0.99965 to 0.99972. `GemmaEmbedding_F16_EmbeddingMatchesTheRecordedReference`: maxAbs ≤ 1e-4, cosine ≥ 0.9999. Measured: maxAbs 3.4e-5 to 5.2e-5, cosine ≥ 0.9999999.
- [x] 7. Mutants on the F16 test (each must fail; each restored; source byte-identical afterwards; no `MUTANT` markers left): (a) sliding mask off, maxAbs 0.0108; (b) sliding layers on the 1e6 base, 0.0121; (c) dense head skipped, 0.553; (d) CLS instead of mean pooling, 0.14; (e) `sqrt(768)` embedding scale off, 0.162. All five fail.
- [x] 8. Synthetic `GemmaEmbeddingSyntheticTests` (Fast), 4 of 4: the layer pattern (full layers exactly 5, 11, 17, 23), GGUF routing (`gemma-embedding` recognised, `nomic-bert` not, not a bert encoder), refusal of another architecture, refusal of a gemma header without its required keys. Mutants: pattern `< 4` fails; routing string changed fails.
- [x] 9. Timed `stingray embed` of the 461-token text, Q8_0, three runs one at a time: wall 3279, 2538, 2534 ms (median 2538 ms); in-process embed 1674, 1524, 1527 ms (median 1527 ms). Wall time includes process start and model load. One text and one model, so no rotation.
- [x] 10a. STATUS row and wave-plan log entry (this commit).
- [ ] 10b. CI check after push (read every run; not waited on).

## Open items

- `gemma-embedding2` (`src/models/gemma-embedding2.cpp`, 225 lines): a second variant in the reference. Not started.
- Not tested: a native F16 checkpoint (the F16 golden uses the Q8_0 values stored as F16); inputs over 461 tokens (the context is 2048).
- `docs/models/embeddings-encoders.md` (the catalog) does not list the GGUF encoder families yet (nomic, jina and bert GGUF are not there either). The STATUS row carries the evidence.

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done.
- 2026-11-28: the earlier embedding cosine of 0.777 came from `Embed` calling the raw tokenizer, which skipped BOS and EOS. Routing `Embed` through `Tokenize` fixed it: the pooled embedding then sat at the Q8_0 gap.
- 2026-11-28 (layer debugging, corrected): the layer-by-layer divergence recorded earlier (cosine 0.99 at layer 2, down to 0.85 at layer 23) was a debug artefact. The dumps were written for every text, so the 461-token text overwrote the 9-token dumps, and the comparison paired different inputs. With the dumps gated to the 9-token text, every layer from 0 to 22 matches the F16 reference (relRMS 6e-5 to 4e-4, cosine 1.0000000). Layer 23's dump from the reference holds one row: the reference run did not set `embeddings`, so llama kept only the last token's output, and that row matches our last token (cosine 1.0000000, relRMS 1.7e-4). The embeddings path does keep every row, which is why the mean pooling is over all tokens.
- 2026-11-28: the Q8_0 gap is quantisation. Our Q8_0 output sits at the reference's own Q8_0-versus-F16 distance on each text (maxAbs 0.00313 to 0.00328 against 0.00310 to 0.00327), so the difference is the Q8_0 weights, not the port.
- 2026-11-28: all temporary debug code removed (no `TEMP DEBUG` or `STINGRAY_DBG` left in the encoder or pipeline).
- 2026-11-28: the licence item was dropped from this plan. The project does not ship model weights (standing project rule).
