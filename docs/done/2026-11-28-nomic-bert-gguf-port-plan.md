# nomic-bert (GGUF embeddings) port plan (2026-11-28)

Status: **done (2026-11-28): ported and verified on the encoder path (embeddings), CPU, F16 golden against llama.cpp 36d818e16.** Code on origin in `d8163649`; the STATUS row is the existing text-embeddings row with the nomic evidence appended. The header was stale ("planned, not started in code") until 2026-11-29; the boxes are the evidence. Target: the GGUF `nomic-bert` architecture (NomicBERT, nomic-embed-text v1.5) on the existing encoder path, CPU. It is an embedding model, so it is verified against llama.cpp embedding vectors, not logits.

Reference: llama.cpp `36d818e16`. Graph: `src/models/bert.cpp` (`llama_model_bert::graph`, the NOMIC branch, lines ~68 to 140: no position table, RoPE on Q and K, bias-free QKV and output, SwiGLU FFN). Loader: `src/models/nomic-bert.cpp` (51 lines). Converter tensor mapping: `gguf-py/gguf/tensor_mapping.py` (`encoder.layers.{bid}.mlp.fc11` to `ffn_up`, line 749; `mlp.fc12` to `ffn_gate`, line 813).

Engine code already in place: `src/OpenTail.Stingray.Engine/Encoders/TransformerEncoder.cs` (NomicBert family, `LoadNomicLayer` for the HF layout, `ApplyRope` NeoX halves, SwiGLU with `[gate | up]` packing), `EncoderConfig.FromFile` (HF `nomic_bert`). Missing: the GGUF side.

## Checkpoint

- `nomic-ai/nomic-embed-text-v1.5-GGUF` at revision `0188c9bf409793f810680a5a431e7b899c46104c`, licence Apache-2.0 (scout: `scratchpad\scout-nomic-embed.json`).
- File used for the port: `nomic-embed-text-v1.5.f16.gguf` (274,290,560 bytes, SHA-256 `f7af6f66802f...` verified by `pull`), local at `E:\_models\nomic-embed-text-v1.5-f16\`. Q8_0 (146 MB) is a later check.
- Scout verdict: `Unsupported` (the text-generation registry has no `nomic-bert`; the embedding path is separate). Recorded, not a blocker.

## Metadata and layout (`list-metadata`, `list-tensors`, 2026-11-28)

- `general.architecture` = `nomic-bert`. Keys: `nomic-bert.embedding_length` 768, `.block_count` 12, `.attention.head_count` 12, `.feed_forward_length` 3072, `.context_length` 2048, `.attention.layer_norm_epsilon` 1e-12, `.rope.freq_base` 1000, `.pooling_type` 1 (mean), `.attention.causal` false, `.vocab_size` 30522.
- Tokenizer: `tokenizer.ggml.model` = `bert` (WordPiece, handled by `BertWordPieceTokenizer.FromGgufVocab`), `tokenizer.ggml.token_type_count` 2.
- Tensors per block (9, 108 in total): `attn_qkv.weight` [768, 2304] (no bias), `attn_output.weight` [768, 768] (no bias), `attn_output_norm.{weight,bias}`, `ffn_gate.weight` [768, 3072], `ffn_up.weight` [768, 3072], `ffn_down.weight` [3072, 768] (no bias), `layer_output_norm.{weight,bias}`. Globals: `token_embd.weight` [768, 30522], `token_types.weight` [768, 2], `token_embd_norm.{weight,bias}`. **No `position_embd.weight`.** Weights are F16.

## Contracts this must satisfy

1. **`EncoderConfig.FromGguf`** (`EncoderConfig.cs`, line 55): today it accepts only `general.architecture == "bert"` and reads `bert.*` keys. It must also accept `nomic-bert`, reading keys under `{arch}.`: `embedding_length`, `block_count`, `attention.head_count`, `feed_forward_length`, `context_length`, `attention.layer_norm_epsilon` (default 1e-12), `rope.freq_base` (new `RopeTheta`), `vocab_size`. Family `NomicBert`, `HiddenAct` "swiglu", `PositionOffset` 0. The `bert` result must not change (same keys, same values).
2. **`TransformerEncoder.LoadGguf`** (line 123): today it reads `position_embd.weight`, `attn_qkv.bias`, `attn_output.bias`, `ffn_up.bias`, `ffn_down.bias` unconditionally, and builds `Ffn1` from `ffn_up` alone with GELU. For `NomicBert` it must: skip the position table (no `position_embd`); take the QKV and output projections without bias (null); build `Ffn1` from `[ffn_gate ; ffn_up]` rows (gate first, `2 * IntermediateSize` rows, matching the HF `LoadNomicLayer` order `[fc12 | fc11]` and the converter mapping) with `SwiGlu = true`; `Ffn2` from `ffn_down` without bias. The `bert` branch must keep reading exactly what it reads now.
3. **RoPE:** the constructor already builds `_ropeInvFreq` for `EncoderFamily.NomicBert` from `RopeTheta` (line 64). `ApplyRope` is NeoX halves (pairs `(i, i + d/2)`), matching the reference's NEOX group for `BERT`/`NOMIC_BERT` (`llama-model.cpp` line 4039 return).
4. **Pooling** (`HfEncoderEmbeddingPipeline.LoadGguf`, line 97): reads `bert.pooling_type`. It must read `{arch}.pooling_type` (`bert` unchanged). Normalisation stays on (`normalize: true`), matching llama-server's default `embd_normalize = 2` (`common/common.h:646`).
5. **Routing** (`EncoderPipelineFactory.cs`, line 49): the GGUF check `arch == "bert"` must also accept `nomic-bert`. The HF list (line 22) already has `nomic_bert`.
6. **Tokenizer:** unchanged. `tokenizer.ggml.model` = `bert` goes to WordPiece; `[CLS]` and `[SEP]` are added as in the reference (`llama-tokenize` ids to be compared).
7. **Position offset:** GGUF has no offset (`PositionOffset` 0); there is no position table, so `Embed` must skip the position add when `_posEmb` is null (it already does, line 296).

## Steps

- [x] 1. Read the reference: `bert.cpp` NOMIC branch, `nomic-bert.cpp` loader, the NEOX return for BERT/NOMIC (`llama-model.cpp` 4039), converter mapping (fc11/fc12), server `embd_normalize` default.
- [x] 2. Scout (remote) of `nomic-ai/nomic-embed-text-v1.5-GGUF`: arch `nomic-bert`, Apache-2.0; `Unsupported` in the text registry (expected).
- [x] 3. F16 download, SHA-256 verified; metadata and tensors read (above).
- [x] 4. Config and loader changes (contracts 1, 2, 4, 5, 7). Build clean (Engine, Cli and test projects, 0 warnings). Files: `Encoders/EncoderConfig.cs` (`FromGguf` accepts `nomic-bert`, keys under `{arch}.`), `Encoders/TransformerEncoder.cs` (`LoadGguf`: no position table, zero biases where absent, `[gate | up]` SwiGLU packing), `Encoders/HfEncoderEmbeddingPipeline.cs` (pooling from `{arch}.pooling_type`), `Encoders/EncoderPipelineFactory.cs` (routing accepts `nomic-bert`). The bert branch reads what it always read.
- [x] 5. Tokenizer parity: the golden test compares our WordPiece ids with `llama-tokenize --ids` for every case (9, 7 and 150 tokens, `[CLS]` 101 and `[SEP]` 102 at the ends); all equal. A separate tokenizer-only row is not needed for this family.
- [x] 6. Golden (`llama-server` 36d818e16 CPU build, `--embedding -ngl 0 -c 512`, `POST /v1/embeddings`, Euclidean normalised; capture script in the scratchpad): `tests/OpenTail.Stingray.Tests.ForwardPass/EmbeddingGoldens/nomic-bert.embedding.json`. Three texts: "The capital of France is Paris.", "The capital of France is", and the 150-token Harwick passage. Full SHA-256 pinned from the `pull` sidecar; no machine paths.
- [x] 7. Named heavy test `EncoderEmbeddingGoldenTests.NomicBert_F16_EmbeddingMatchesTheRecordedReference` (real F16 weights, skipped loudly when absent): PASS. maxAbsDiff 3.51e-5, 4.74e-5, 3.51e-5; cosine 1.0000000, 0.9999999, 1.0000000 (thresholds 1e-4 and 0.9999).
- [x] 8. Synthetic tests: `Tests.ForwardPass.Fast/EncoderConfigGgufTests.cs` (4 of 4: nomic keys, rope base 1000, default 10000 without the key, bert header unchanged, unknown architecture refused). The gate/up packing is covered by the named golden test (mutant N2), not a separate synthetic test.
- [x] 9. Mutants on the named test, each failed: N1 rotary off (`Failed: 1`); N2 gate and up swapped (`Failed: 1`); N3 CLS pooling (`Failed: 1`). Synthetic mutant C1 (rotary base read from a wrong key) failed the nomic header test (`Failed: 1`). Each restored; `grep MUTANT` empty. Not run: an epsilon mutant (the threshold may not see a 1e-12 vs 1e-5 change; recorded as a gap).
- [x] 10. Timed `stingray embed` of the 150-token passage (CLI, F16, three runs): 221, 204, 191 ms; median 204 ms. The timer covers `engine.Embed` (tokenise, forward, pool), not the model load.
- [x] 11. STATUS row (the existing text-embeddings row, with the GGUF `nomic-bert` evidence appended). Wave plan: not in the queue (encoder track, not text generation); recorded in its log.

Test runs on the final code: `Tests.ForwardPass.Fast` 1271 total, 0 failed, 16 skipped; `Tests.Core` architecture classes 14/4/11 pass; `EmbeddingTests` 10 total, 0 failed, 1 skipped; `EncoderTokenizerTests` 11 skipped (checkpoints absent, loud); `BertWordPieceTokenizerGoldenTests` 1 skipped.

## Open items

- Q8_0 (146 MB) and the other quants: not verified (the F16 golden first).
- `nomic-bert-moe` (the MoE variant): not started.
- Long inputs near the 2048 context: not verified.
- Push: done. The commits are on origin (`d8163649` and the wave-plan commit). The hold recorded on 2026-11-28 was for a CI failure on a stale `Server.Fast` assertion, fixed later; the wave plan's CI log has the detail.

## Log

- 2026-11-28: plan opened after the OpenELM admission. Steps 1 to 3 done.
