# Qwen3-Embedding and Qwen3-Reranker for document search

Owner, 2026-12-22: wants both, in small sizes, so Qwen4 gets better passages from documents.

## Where it stands

| Model | Today |
|---|---|
| Qwen3-Embedding 0.6B (Q8_0, 0.64 GB) | Runs through `EmbeddingEngine` and was checked earlier; its file was deleted from this PC and is needed again |
| Qwen3-Reranker 0.6B (Q8_0, 0.64 GB) | Runs since 2026-12-22 (`QwenRerankPipeline`) |
| bge-m3, bge-reranker-v2-m3 | Both run; the reranker's GGUF since 2026-12-22 |

Published results put the Qwen3 models ahead of bge. **Not measured here**, so nothing becomes the default before step 4.

## How the reranker works

From llama.cpp's converter (`conversion/qwen.py`, read 2026-12-22):

- An ordinary Qwen3 text model. The GGUF adds a two-row output head (`cls.output.weight`) made from the "yes" and "no" rows of the output layer,
  `pooling_type` RANK, the labels `["yes", "no"]`, and a chat template named `rerank` with `{query}` and `{document}`.
- The template asks whether the document meets the request, and the answer is read at the last token. The score is the share of "yes" against "no", 0 to 1.
- Some GGUF files on the Hub lack the head or the template and give scores near zero. Such a file must be refused with the reason.

## Contracts this must satisfy

- `IRerankerPipeline.Rerank`: one result per document, best first, `Index` pointing at the input order, `TopN` and `ReturnDocuments` honoured,
  and the number of tokens read.
- `/v1/rerank` runs one request at a time per model (it locks the pipeline) and turns a failure into an error that names the file.
- Documents longer than the model's context are cut in the document, never in the template's ending: the score is read there.
- Scores of different rerankers are on different scales (bge gives raw logits, this one 0 to 1). The documentation has to say so.

## Steps

- [x] 1. Get `Qwen3-Embedding-0.6B-Q8_0.gguf` (Qwen) and `qwen3-reranker-0.6b-q8_0.gguf` (ggml-org), and check their checksums.
- [x] 2. `QwenRerankPipeline`: recognise the file by its head and RANK pooling, render the template from the file, run the text model, take the last
  token's hidden state after the final norm, apply the head, softmax.
- [x] 3. Tests: the template without a model; with the model, scores against `llama-server --rerank`. The planned 0.02 was a guess and too tight for
  the Q8_0 file: one document differed by 0.033. On the F16 file all 12 agree to 0.00012, so the code is right and the test allows 0.05 on Q8_0.
  The cutting rule has no test of its own yet.
- [ ] 4. Compare with bge on the same questions: at least 30 questions over this repository's own documents, with the right passage known. Count how
  often it is first and in the first five, and the time per query. The better pair becomes the recommendation in `docs/models/qwen4.md`.
- [ ] 5. Queries for Qwen3-Embedding need an instruction in front ("Instruct: ... Query: ..."), documents do not. Check the model card, and decide
  whether the server adds it or the guide explains it.
- [ ] 6. STATUS, `docs/guides/search-embeddings-rerank.md` (it shows the embedding model used as a reranker), `docs/models/embeddings-encoders.md`.

## Not in this plan

- The 4B and 8B sizes: more memory beside Qwen4, and slower. Look again if step 4 shows 0.6B falls short.
- A document store inside Stingray.
