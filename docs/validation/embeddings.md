# Embeddings validation: GGUF `bert`-architecture encoders

Written 2026-10-03 (Phase 1 of the TensorSharp selective-port plan). Scope: GGUF BERT / XLM-R embedding models loaded
through `HfEncoderEmbeddingPipeline.LoadGguf` (routed by `EncoderPipelineFactory.IsGgufBertEncoder`), and the
`/v1/embeddings` + `/api/embed` wire formats. HF-safetensors encoders were already verified; see `docs/STATUS.md`.

## Checkpoints used

| Model | File | Source | Size | SHA-256 |
|---|---|---|---|---|
| all-MiniLM-L6-v2 Q8_0 | `all-MiniLM-L6-v2.Q8_0.gguf` | `leliuga/all-MiniLM-L6-v2-GGUF` | 25,008,064 | `e5ec722e8c82dc4ffaf965175ca472f5da3f97b695590b5b0780bdbfa29bcaf3` |
| Snowflake Arctic Embed L v2.0 Q8_0 | `snowflake-arctic-embed-l-v2.0-q8_0.gguf` | `Savyasaachin/snowflake-arctic-embed-l-v2.0-Q8_0-GGUF` | 634,554,784 | `30b0d43dd5825809d2999fa2f4013a1d788c1539ad9ec163d1d305fa3b586ed8` |
| Arctic Embed L v2.0 F16 (reference only) | `snowflake-arctic-embed-l-v2.0-f16.gguf` | `embedme/snowflake-arctic-embed-l-v2.0-f16.gguf` | 1,157,672,256 | not recorded; deleted after the run |

Community conversions, pinned only by the hashes above (no revision pin; see the model-manifest phase).

## Reference

llama.cpp `bed0a8566` (CPU build, `examples/llama.cpp/llama.cpp/build-ref`), `llama-embedding --embd-output-format json`,
pooling and normalisation taken from the GGUF (MiniLM mean, Arctic CLS; L2-normalised). Vectors are committed as
fixtures in `tests/OpenTail.Stingray.Tests.Embeddings/Fixtures/`.

## Results (CPU, our F32-accumulate path over dequantised Q8_0 weights)

| Model | Check | Result |
|---|---|---|
| MiniLM Q8_0 | cosine, ours vs llama.cpp Q8_0 (3 texts incl. accents) | 0.9997 - 0.9998 |
| MiniLM Q8_0 | token ids vs the verified HF WordPiece path | identical on the one text compared (12 ids); the 3-text cosine above is the broader check |
| Arctic L v2 Q8_0 | cosine, ours vs llama.cpp Q8_0 (4 texts incl. French and Chinese) | 0.9991 - 0.9996 |
| Arctic L v2 Q8_0 | cosine, ours vs llama.cpp **F16** | 0.9995 - 0.9997 |
| Arctic L v2 Q8_0 | cosine, llama.cpp Q8_0 vs llama.cpp **F16** | 0.9987 - 0.9992 |
| Arctic L v2 Q8_0 | pairwise text similarity, ours vs F16 | within 0.009 |

Reading the Arctic rows: llama.cpp also quantises activations to Q8_0 inside its matmuls; ours accumulates in F32.
Against the near-exact F16 run, ours is *closer* than llama.cpp's own Q8_0 path, so the gap between ours and llama.cpp Q8_0
is llama.cpp's quantisation noise, not an encoder error. The test asserts exactly that ordering
(`GgufBertEncoderTests.ArcticEmbedLV2Q8Gguf_MatchesLlamaEmbedding`).

A first run scored cosine 0.17 against llama.cpp: llama.cpp's converter stores BERT WordPiece vocabularies in a
"phantom space" form (`▁word` for word starts, bare continuations, `[SPECIAL]` verbatim), which read directly as a WordPiece
vocab turned most words into `[UNK]`. `BertWordPieceTokenizer.FromGgufVocab` inverts it (`BertGgufVocabTests`).

## Wire format (`EmbeddingEndpointTests`, no model required)

- `input` as a string or an array of strings on both routes; empty strings, empty arrays and non-string items are
  rejected with 400 instead of being dropped (the array form used to fail as "Invalid JSON").
- OpenAI error shape `{"error":{"message","type":"invalid_request_error"}}` on `/v1/embeddings`; Ollama's `{"error":"..."}`
  on `/api/embed`; 404 when no encoder is configured (never synthetic vectors).

## HTTP against a real encoder (2026-10-03)

`EmbeddingEndpointTests.RealEncoder_FloatBase64AndBatchAgree_OverHttp` (Server.Fast) runs a real MiniLM Q8_0 GGUF through the
host: a two-text batch gives 384-d unit-norm vectors with correct indices and `usage`; the single call with
`encoding_format=base64` decodes to the same floats (5 decimal places); `/api/embed` with `dimensions=64` returns a
re-normalised 64-d prefix. It is skipped, visibly, when no checkpoint is found. It ran on
`F:\_models\embed\all-MiniLM-L6-v2-Q8_0.gguf`, SHA-256 `263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed`:
the `second-state/All-MiniLM-L6-v2-Embedding-GGUF` file TensorSharp pins, a different conversion from the `leliuga` file
above, so the same encoder code now has two independent MiniLM conversions behind it (cosine against llama.cpp was
measured on the leliuga file only). Also new: `encoding_format` other than `float`/`base64` and `dimensions <= 0` are 400s.

## Runtime (2026-10-03)

`ResidentEmbedder` (Engine) serialises callers on one loaded encoder in arrival order, without holding a thread while
waiting; the server calls it instead of locking. `ResidentEmbedderTests` (5): never two calls inside the encoder, each
caller gets its own result, a queued caller cancels at once while the running call finishes and the survivor completes
(the cancelled request never reaches the encoder), unload waits for the running call then frees the model and later
calls are rejected, and on real MiniLM Q8_0 24 interleaved concurrent requests are bit-identical to single calls,
a batch agrees with the single calls (dot product within 1e-4), and unload then reload gives the same vector.

## Not validated

- Batch-versus-single and repeated-input determinism: tested only for MiniLM Q8_0 (`MiniLmQ8Gguf_BatchEqualsSingle_...`).
- Arctic Embed over HTTP (only MiniLM was run through the endpoints).
- Ollama `truncate`, `options`, `keep_alive`; integer token-array `input` (TensorSharp accepts it; we reject it).
- Coalescing of waiting requests into one encoder call, and cancelling a call that is already inside the encoder.
- GGUF `nomic-bert` and other non-`bert` encoder architectures; long inputs near the 8192-token limit.
- Speed: the encoder dequantises weights to F32 at load (a Q8_0 model uses about 4x its file size in RAM).
- GPU backends.


## EmbeddingGemma 2 CPU text (2026-12-29)

The `gemma-embedding2` text route loads through `stingray embed` and the embedding endpoints. It uses bidirectional attention, the per-layer input projection and gates, layer output scales, mean pooling and the final projection. The context is capped at 8192 tokens. Requests can select 128, 256, 512 or 768 dimensions, with L2 normalization after truncation when requested. Image and audio embeddings are unverified and remain outside this route.

The checkpoint is [ggml-org/embeddinggemma-2-GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF), revision `6ea3e3a309d12a4779cfda98b8c19800d2d5da71`, `embeddinggemma-2-Q8_0.gguf`, 309855456 bytes, SHA-256 `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`. The conversion card lists Apache 2.0. Review the [base model terms](https://huggingface.co/google/embeddinggemma-2) for use of the underlying weights.

The [TensorSharp comparison](https://github.com/zhongkaifu/TensorSharp/tree/d702de716f28008f0efaf61f431105b81346f298) identified this candidate. Independent goldens use CPU llama.cpp `ce54623002ad98e7dca6620e43af2a5ca1086a73`, `llama-tokenize --ids` and `llama-embedding -ngl 0 -c 1024 -b 1024 -ub 1024 -t 4 --pooling mean --embd-output-format json`. The [fixture](../../tests/OpenTail.Stingray.Tests.ForwardPass/EmbeddingGoldens/gemma-embedding2.embedding.json) records the inputs and vectors.

On the Ryzen 7 5700G, five cases had identical token IDs, cosine 0.9998964 to 0.9999463 and maximum absolute difference 0.00103 to 0.00193. The 587-token case crosses the 512-token local radius. The relevant passage ranked above the unrelated passage. The focused run also checks requested dimensions and the HTTP route. A single CLI run processed the five texts, 653 tokens, in 3.705 s after loading; this is an observation, not a comparative performance claim.

The BF16 checkpoint from the same revision, SHA-256 `68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216`, was checked on the same five inputs. Cosine was 0.9999961 or higher and maximum absolute difference was 0.000341. [BF16 fixture](../../tests/OpenTail.Stingray.Tests.ForwardPass/EmbeddingGoldens/gemma-embedding2.bf16.embedding.json) records the reference vectors.
