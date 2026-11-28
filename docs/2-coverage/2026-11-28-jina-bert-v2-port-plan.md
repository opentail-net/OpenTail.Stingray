# jina-bert-v2 (GGUF embeddings) port plan (2026-11-28)

Status: **ported and verified on the encoder path (embeddings), CPU.** F16 matches llama.cpp 36d818e16 to 2.5e-5; the Q8_0 checkpoint differs from its Q8_0 reference by exactly the reference's own Q8_0 error. Not in the text-generation registry (an encoder family, verified by embedding goldens).

Reference: llama.cpp `36d818e16`. Loader and graph: `src/models/jina-bert-v2.cpp` (66 lines; `f_max_alibi_bias = 8`, separate biased Q/K/V, optional gate, `ffn_up` with `n_ff` or `2·n_ff` rows). The shared BERT graph: `src/models/bert.cpp` (`LLM_ARCH_JINA_BERT_V2` FFN branch: `LLM_FFN_GELU` with `LLM_FFN_PAR` when a gate exists).

## Checkpoint

- `ggml-org/jina-embeddings-v2-base-en-Q8_0-GGUF` at revision `c4e88d968641ee4fa4941e083980160867fd8bf2` (Apache-2.0; scout: `jina-bert-v2`, Q8_0 146,218,816 bytes, SHA-256 `c4743c5cfcf2b1c6…` verified by `pull`). Local: `E:\_models\jina-v2-base-en-q8\`.
- F16 used for the like-for-like golden: `llama-quantize --allow-requantize <Q8_0> F16` from the pinned `tools/llama.cpp` (b10306; weight-type conversion only, no reference numerics involved). 274,367,296 bytes, SHA-256 `54d5b2f2fe44…`. Local: `E:\_models\jina-v2-base-en-f16\`.

## Metadata and layout (`list-metadata`, `list-tensors`, 2026-11-28)

- `general.architecture` = `jina-bert-v2`. Keys: `jina-bert-v2.embedding_length` 768, `.block_count` 12, `.attention.head_count` 12, `.feed_forward_length` 3072, `.context_length` 8192, `.attention.layer_norm_epsilon` 1e-12, `.pooling_type` 1 (mean), `.vocab_size` 30528. No ALiBi key (the loader hard-codes 8).
- Tokenizer: `bert` (WordPiece), `tokenizer.ggml.pre` = `jina-v2-en`, token types 2.
- Tensors (16 per block, 192 in total): `attn_q/k/v.weight` [768, 768] and `.bias` (separate, biased), `attn_output.{weight,bias}`, `attn_output_norm.{weight,bias}`, `ffn_gate.weight` [768, 3072] (no bias), `ffn_up.weight` [768, 3072] (no bias), `ffn_down.{weight,bias}` [3072, 768], `layer_output_norm.{weight,bias}`. Globals: `token_embd.weight`, `token_types.weight` [768, 2], `token_embd_norm.{weight,bias}`. **No position table, no `cls`.**

## Contracts this must satisfy (from the reference)

1. **ALiBi.** `llama-model.cpp` 1768: `use_alibi` is set whenever `f_max_alibi_bias > 0`. `llama-graph.cpp` 674: the non-causal mask holds `-|p0 - p1|` for every visible pair. `ggml-cpu/ops.cpp` soft-max: `wp[i] += slope · mask[i]`. So the score bias is `-slope_h · |i − j|` on both sides of the query. Slopes: the same formula as `ModelHyperparams.AlibiSlope` (checked against `ops.cpp` 5974 to 5993).
2. **FFN.** `bert.cpp`: `LLM_FFN_GELU` with `LLM_FFN_PAR` and a gate: `ggml_geglu_split(gate_output, up)`, i.e. `gelu(gate · x) ⊙ (up · x)`, with `gelu` in its tanh form (`ggml-cpu/ops.cpp` `GeluF32`: `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`). No gate or up bias; `ffn_down` has a bias.
3. **Projections.** Separate Q, K, V with biases; `attn_output` with bias; no rotary; no position table; no token-type addition beyond type 0 (the bert path); embedding LayerNorm; post-LN residuals; mean pooling; Euclidean normalisation (server default).
4. **Tokenizer.** WordPiece as for `bert`; ids must equal `llama-tokenize --ids` (checked by the golden, all three texts).

## Engine changes

- `EncoderFamily.JinaBertV2`; `EncoderConfig.AlibiMaxBias` (8 for jina, from the loader's constant); `FromGguf` accepts `jina-bert-v2`.
- `TransformerEncoder`: the FFN gate is now a `GluKind` (`None`, `SwiGlu` for nomic, `GeluTanh` for jina) replacing the `SwiGlu` flag; ALiBi slopes computed in the constructor and `sc[j] -= slope · |j − i|` in the attention loop; `LoadGguf` reads absent biases as zeros for the lenient families (nomic and jina; bert stays strict) and a position table only when the file has one.
- `EncoderPipelineFactory.IsGgufBertEncoder` routes `jina-bert-v2`.

## Steps

- [x] 1. Read the reference: `jina-bert-v2.cpp`, the FFN branch of `bert.cpp`, the ALiBi mask (`llama-graph.cpp`), `use_alibi` (`llama-model.cpp`), the CPU soft-max and GLU kernels (`ggml-cpu/ops.cpp`).
- [x] 2. Scout the Q8_0 repo (`jina-bert-v2`, Apache-2.0, Unsupported as expected); download, SHA-256 verified; metadata and tensors read.
- [x] 3. Engine changes (see above). Engine builds clean.
- [x] 4. F16 derivative (`llama-quantize`), golden on F16 and on Q8_0 from llama-server 36d818e16 (`/v1/embeddings`, normalised), three texts: 9, 7 and 150 tokens. Files: `EmbeddingGoldens/jina-bert-v2.f16.embedding.json`, `EmbeddingGoldens/jina-bert-v2.embedding.json`.
- [x] 5. Tokenizer parity: the golden checks the ids of every case against `llama-tokenize`; equal.
- [x] 6. Named tests: `JinaBertV2_F16_EmbeddingMatchesTheRecordedReference` and `JinaBertV2_Q8_EmbeddingMatchesTheRecordedReference` (real weights, heavy).
- [x] 7. Synthetic test `EncoderConfigGgufTests.JinaBertV2_Header_…` (Fast): family, ALiBi 8, gated family, context 8192, no rotary.
- [x] 8. Tolerance from measurement, not from the F16 bound. The reference's own Q8_0 output against its F16 output on the same texts: maxAbs 0.00317 / 0.00304 / 0.00261, cosine 0.999659 / 0.999675 / 0.999763. Our Q8_0 output against the Q8_0 reference: maxAbs 0.00317 / 0.00305 / 0.00262, cosine 0.999659 / 0.999675 / 0.999763. Identical to the reference's own quantisation gap, so the engine's arithmetic agrees with the reference in both cases. Q8 bounds set at maxAbs 3.5e-3 and cosine 0.9995, just above that gap.
- [x] 9. Mutants (each must fail its test; each restored; `grep MUTANT` empty):
  - J1: ALiBi off → F16 test FAIL (maxAbs 0.0286, cosine 0.9626).
  - J2: `+slope · j` (absolute key index) instead of `−slope · |i − j|` → F16 test FAIL (maxAbs 0.037, cosine 0.9543).
  - J3: erf GELU instead of tanh GELU in the gate → **passed the first F16 bound (1e-4)**: the max difference is 4.9e-5 to 5.1e-5, so 1e-4 was too loose. Tightened the F16 bound to 4e-5 (the correct port is 1.7e-5 to 2.5e-5); J3 then FAILS (maxAbs 4.86e-5 > 4e-5). Recorded as a test-sensitivity fix.
  - K1: ALiBi bias 4 in the header → synthetic config test FAIL.
- [x] 10. Named results on the final code: F16 maxAbs 2.53e-5 / 2.22e-5 / 1.70e-5, cosine 1.0000000 (three texts); Q8 as in step 8; nomic re-run unchanged (3.5e-5 / 4.7e-5 / 3.5e-5).
- [x] 11. Test runs: `Tests.ForwardPass.Fast` 1272 total, 0 failed, 16 skipped. `Tests.Core`: `EmbeddingTests` 10 total, 0 failed, 1 skipped; `EncoderTokenizerTests` 11 skipped (checkpoints absent, named); `BertWordPieceTokenizerGoldenTests` 1 skipped; `ArchitectureCapabilitiesBaselineTests` 14/14; `ArchitectureDocsContractTests` 4/4; `ArchitectureDescriptorContractTests` 11/11; `ModelDescriptionTests` 8/8; `PerLayerFeedForwardPlanningTests` 1/1.
- [x] 12. Timed `stingray embed` of the 150-token passage (Q8_0, CLI, three runs): 203, 195, 215 ms; median 203 ms. The timer covers `engine.Embed` (tokenise, forward, pool), not the model load.

## Open items

- **Resolved 2026-11-28 (see `2026-11-28-gguf-bert-gelu-plan.md`):** the GGUF `bert` path now uses the tanh GELU (llama.cpp's form); bge-small F16 passes at the nomic bound (was 3.35e-4 with erf). The HF path is unchanged. Earlier note: **GGUF `bert` GELU form (found while reading the reference).** `TransformerEncoder` applies `ErfGelu` for the bert family (the HF BERT form). The reference's BERT graph (`bert.cpp`, `LLM_FFN_GELU` with no gate) uses `ggml_gelu`, the tanh form. So a GGUF `bert` checkpoint (bge, MiniLM, e5 as GGUF) may differ from llama.cpp by the GELU form. The HF path matches its ONNX/HF references to 3e-5; the GGUF `bert` path has no llama.cpp embedding golden. Next step: a GGUF `bert` golden against llama-server (bge-small-en-v1.5 F16), then decide the form for the GGUF path. Not verified.
- Q8_0 matches the reference's Q8_0 output to the reference's own quantisation gap; a Q8 reference that quantises activations is not reproducible on this engine, so the Q8 test bound is the quantisation gap, by design.
- `pooling_type` 1 and Euclidean normalisation: as the reference server. Other poolings are not used by this family.

## Log

- 2026-11-28: plan opened after the nomic-bert port. Reference read (ALiBi, FFN, loader), checkpoint scouted and downloaded (Q8_0), F16 derivative made, goldens captured, engine implemented, mutants J1 to J3 and K1 run; the F16 bound was tightened after J3 passed at 1e-4.
