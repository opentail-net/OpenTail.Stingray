# Guide: search by meaning (embeddings and reranking)

**You get:** two building blocks for search and retrieval.

- **Embeddings** turn text into a vector of numbers so similar texts are close together.
- **Reranking** scores candidate documents against a query, so you can put the best first.

The usual pattern: embed your documents once, find the nearest few to a query, then rerank those
few for a better order.

## Embeddings

```bash
stingray embed -m models/qwen3-embedding-0.6b/qwen3-embedding-0.6b-q8_0.gguf -p "Hello world"
stingray embed -m <model> -f lines.txt -o vectors.json     # one text per line, vectors to JSON
```

- The vectors are length-normalised by default (`--no-norm` turns that off).
- `-d 512` shortens the vector (Matryoshka-style models such as Qwen3-Embedding support it).
- `--pooling mean|cls|last` overrides the model's own choice, which is the right default.
- **Qwen3-Embedding wants an instruction in front of a question**, and none in front of a document:
  `Instruct: Given a web search query, retrieve relevant passages that answer the query`, a new line, then `Query:` and the question. Without it the
  right passage came first for 19 of 40 test questions instead of 26. Add it yourself with `stingray embed` and `/v1/embeddings`; collections (below)
  do it for you.
- On the reference machine one short text takes about 0.3 s (1024 dimensions).

## Reranking

```bash
stingray rerank -m models/qwen3-reranker-0.6b-q8_0.gguf \
                -q "how do I reset my password" \
                -d "To reset your password, open Settings and choose Security." \
                -d "Our office is closed on public holidays."
```

`-d` is repeated per candidate, or give `-f docs.txt` with one per line. `-k 5` keeps the top 5.
`-o results.json` writes the ranking.

## Which models

Checked against independent references (see [STATUS.md](../STATUS.md)):

- **Embeddings:** BERT, MiniLM, BGE, E5, XLM-R, MPNet and NomicBERT families; BGE-M3 (dense, sparse
  and ColBERT scores); Qwen3-Embedding.
- **Rerankers:** `ms-marco-MiniLM`, `bge-reranker-v2-m3` and Qwen3-Reranker 0.6B. Scores are on different scales: Qwen3-Reranker gives 0 to 1,
  the others raw values, so compare scores only within one model. An embedding model given to `rerank` compares vectors instead.
- **CLIP:** image and text embeddings in one space, for searching images by text (library API).

**Which pair to pick:** on 40 questions over this repository's own documents, Qwen3-Reranker put the right passage first for 34 and bge-reranker-v2-m3
for 30. Qwen3-Embedding was slightly ahead of bge-m3 (26 against 22). The Qwen3 pair takes about 2.5 times as long: about 1.0 s against 0.4 s for each
passage reranked. The [plan](../done/2026-12-22-qwen3-search-models-plan.md) has the full table and its limits.

The CLI takes a model directory or GGUF as shown in the examples above; the model each command
accepts is in `stingray embed --help` and `stingray rerank --help`.

## Over HTTP

`POST /v1/embeddings` (OpenAI format) and `POST /v1/rerank` (Cohere format). See the
[serving guide](serve-an-api.md).

### Let the server keep the documents

Collections split, embed, store and search documents for you. Set `STINGRAY_EMBEDDING_MODEL`, and `STINGRAY_RERANK_MODEL` for a better order; the files
go in `STINGRAY_COLLECTIONS_DIR`, or in `_collections` beside the chat model.

```bash
curl http://127.0.0.1:8080/v1/collections/manuals/documents -H "Content-Type: application/json" \
     -d '{"documents":[{"name":"printer.md","text":"..."}]}'
curl http://127.0.0.1:8080/v1/collections/manuals/query -H "Content-Type: application/json" \
     -d '{"query":"how do I change the toner?","top_n":3}'
```

Add `"stingray_collection": "manuals"` to a `/v1/chat/completions` request and the model answers from those documents.

Documents are cut into pieces of 800 characters when a reranker is set and 1,200 without one. To choose another size, send `"chunk_chars"` (200 to 8,000) with the first
documents; later ones are cut the same way. With a reranker, smaller pieces are quicker to search and leave the chat model less to read; without one, larger pieces are found more often.

## Limits

- Collections are for modest amounts of text: every search reads the whole collection. For more, keep the vectors in your own store.
- Use the same model for the documents and the query. Vectors from different models are not
  comparable.

### Uploading documents with citations

The collection documents endpoint also accepts `{"name":"report.pdf","data_base64":"..."}` in place of a text document. PDF pages, explicit DOCX page breaks, and XLSX sheets are indexed as separately named documents. Search and chat citations include the page or sheet name. Word pagination without explicit page breaks is not calculated. Spreadsheet formulas use their stored values.

Each upload is limited to 16 MiB and Office archives to 64 MiB expanded. Scanned PDFs need OCR before upload.
