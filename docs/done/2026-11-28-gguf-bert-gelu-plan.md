# GGUF `bert` GELU form (2026-11-28)

Status: **fixed for the GGUF loader; the HF path is unchanged.** Found while reading the reference for the jina port (the open item in `2026-11-28-jina-bert-v2-port-plan.md`), measured on a real GGUF `bert` checkpoint against llama.cpp 36d818e16.

## The question

The engine's `bert` encoder applies the erf GELU (`ErfGelu`, the HF BERT form) to the plain FFN. llama.cpp's BERT graph uses `ggml_gelu`, the tanh form. Both load the same GGUF weights. Which form a GGUF `bert` embedding should use is the reference's choice, not the HF checkpoint's.

## Contracts (from the reference, read 2026-11-28)

- `src/llama-graph.cpp` 2222 to 2226: the non-gated FFN with `LLM_FFN_GELU` calls `ggml_gelu(ctx0, cur)`. The BERT graph (`src/models/bert.cpp`, the `LLM_FFN_GELU` / `LLM_FFN_SEQ` branch) reaches it.
- `ggml/src/ggml-cpu/vec.h` 992 to 998: `GELU_COEF_A = 0.044715`, `ggml_gelu_f32(x) = 0.5 x (1 + tanh(sqrt(2/pi) · x · (1 + 0.044715 x²)))`. The tanh form, not erf.
- The HF BERT checkpoints (`FromFile`, `hidden_act` "gelu") use the erf form, and the HF path is verified against its ONNX references (STATUS, to 3e-5).

## Engine change

- `EncoderConfig.GeluTanh` (new, default false): the plain FFN's GELU form. `FromGguf` (the `bert` branch) sets it true. `FromFile` leaves it false.
- `TransformerEncoder`: the constructor copies it into `_geluTanh`; the plain (non-gated) FFN applies `GeluTanhInPlace` when it is set and `ErfGelu` otherwise. Gated FFNs (nomic SwiGLU, jina GELU-gated) are unchanged.

## Measurements (bge-small-en-v1.5 F16, CompendiumLabs revision d32f8c04, llama-server 36d818e16 golden, three texts: 9, 7 and 150 tokens)

| Engine path | short | france-sentence | passage | cosine |
|---|---|---|---|---|
| erf (before) | maxAbs 3.35e-4 | not measured (test stopped at the first text) | not measured | 0.9999994 (short) |
| tanh (after) | 3.63e-5 | 5.74e-5 | 4.03e-5 | 1.0000000 (all) |

The residual (3.6e-5 to 5.7e-5) is the reference's own F16-activation noise: the nomic F16 golden sits at 3.5e-5 to 4.7e-5 and the jina F16 golden at 1.7e-5 to 2.5e-5, on the same kind of reference.

## Tests

- `EncoderEmbeddingGoldenTests.BertGguf_BgeSmall_F16_EmbeddingMatchesTheRecordedReference` (real weights, heavy): PASS at the nomic F16 bound (maxAbs ≤ 1e-4, cosine ≥ 0.9999). The erf mutant (G1: `GeluTanh = false` on the GGUF bert path) FAILS: maxAbs 3.35e-4 on the first text.
- `EncoderConfigGgufTests.Bert_Header_IsReadAsBefore_…` (Fast, synthetic): asserts `GeluTanh` is true for the GGUF bert header.
- Existing: nomic and jina goldens pass unchanged (gated FFNs untouched); `Tests.ForwardPass.Fast` 1272 total, 0 failed, 16 skipped; `EmbeddingTests` 10 (0 failed, 1 skipped); `EncoderTokenizerTests` 11 skipped and `BertWordPieceTokenizerGoldenTests` 1 skipped (checkpoints absent, named); architecture contracts 14, 4, 11 pass.
- **Not run here:** the HF safetensors bert real-weight checks (their checkpoints are absent on this machine, so they skip). The HF path is unchanged by construction: `GeluTanh` defaults to false, `FromFile` does not set it, and the non-gated branch then runs the same `ErfGelu` call as before (only the `if` around it changed).

## Steps

- [x] 1. Read the reference: `llama-graph.cpp` non-gated GELU, ggml's `gelu_f32` (tanh).
- [x] 2. Scout and download the checkpoint (CompendiumLabs bge-small-en-v1.5, `bert`, MIT; F16 67,308,128 bytes; SHA-256 verified by `pull`).
- [x] 3. Reference golden from llama-server 36d818e16 (`/v1/embeddings`, normalised); ids equal `llama-tokenize`.
- [x] 4. Measure erf versus tanh on the three texts (table above). The erf result on the first text is 3.35e-4, over the 1e-4 bound.
- [x] 5. Config flag and the tanh form for the GGUF bert path only; synthetic assertion.
- [x] 6. Named test at the nomic F16 bound; mutant G1 (erf on the GGUF path) fails it; restored.
- [x] 7. Other goldens re-run on the final code: nomic, jina F16, jina Q8 pass.

## Open items

- The HF safetensors bert real-weight test was not run here (checkpoints absent). Its equality to the erf path is by code path, not by a run on this machine.
- The `bert` GGUF path's other differences from the reference (none seen; the three texts agree to F16 noise) are covered by this golden only for bge-small. Other BERT-family GGUFs (MiniLM, multilingual-e5 as GGUF) are not verified.

## Log

- 2026-11-28: found in the jina reading, measured on bge-small F16, fixed for the GGUF path.
