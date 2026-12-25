# Text Embeddings, Rerankers & Encoders (BERT, BGE, MiniLM, E5, NomicBERT, BGE-M3, T5)

[← Back to Architecture Cards](README.md)

Related: [llama](llama.md), [qwen](qwen.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Architectures** | `bert`, `xlm-roberta`, `nomic-bert`, `mpnet`, `bge-m3`, `t5` |
| **Engine Implementations** | `TransformerEncoder`, `BgeM3Pipeline`, `T5Model`, `BertWordPieceTokenizer`, `UnigramTokenizer` |
| **Model Formats** | Hugging Face SafeTensors (`model.safetensors` + `tokenizer.json`) and GGUF |
| **Pooling Modes** | Mean pooling, CLS token pooling, and ColBERT multi-vector representation |
| **Numerical Parity** | 🔬 **Golden-Verified** (Cosine similarity $\ge 0.9999997$ against reference ONNX models) |
| **Status & Confidence** | 🟢 **Admitted & Level 2 Proven** (Verified in server `/v1/embeddings`, `/v1/rerank` and CLI `embed`/`rerank`) |

---

## 1. Overview & Architectural Highlights

In addition to generative autoregressive LLMs, OpenTail.Stingray provides native, in-process evaluation of bidirectional transformer encoders for text embeddings, semantic search, cross-encoder reranking, and sequence-to-sequence translation.

### Key Architectural Characteristics
* **Native Bidirectional `TransformerEncoder`:**
  * Runs standard bidirectional self-attention without causal masking.
  * Evaluates post-encoder sentence-transformers pooling strategies (Mean, CLS, normalized embeddings).
* **High-Precision Numeric Parity:**
  * Verified to 7 decimal places against official ONNX exports across `bge-small-en-v1.5`, `bge-large-en-v1.5`, `all-MiniLM-L6-v2`, `multilingual-e5-small`, `all-mpnet-base-v2`, and `nomic-embed-text-v1.5`.
* **BGE-M3 (Multi-Functionality Embedding):**
  * Evaluates **Dense** representations via shared XLM-R backbone.
  * Evaluates **Sparse lexical** representations (`sparse_linear.pt`).
  * Evaluates **Multi-Vector ColBERT** representations (`colbert_linear.pt`) using PyTorch ZIP `TorchCheckpointReader`.
* **Cross-Encoder Rerankers:**
  * Evaluates pair-wise relevance scores for `ms-marco-MiniLM-L6-v2` and `bge-reranker-v2-m3` directly inside the engine.
* **T5 Sequence-to-Sequence (`T5Model`):**
  * Full encoder-decoder with gated-GELU, relative position biases, and KV-cached greedy generation.

---

## 2. Checkpoints & Recommended Models

| Model | Task | Parameters | Typical Size | Hugging Face Repository |
|---|---|---|---|---|
| **all-MiniLM-L6-v2** | General Text Embedding | 22M | ~80 MB | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| **bge-small-en-v1.5** | High-Accuracy Retrieval | 33M | ~130 MB | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| **bge-reranker-v2-m3** | Cross-Encoder Reranking | 560M | ~2.1 GB (GGUF: 1.2 GB F16, 0.6 GB Q8_0) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| **BGE-M3** | Dense + Sparse + ColBERT | 560M | ~2.2 GB | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| **nomic-embed-text-v1.5** | Long-Context Embedding (8k) | 137M | ~540 MB | [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) |
| **flan-t5-small** | Seq2Seq Translation / Reasoning | 77M | ~300 MB | [google/flan-t5-small](https://huggingface.co/google/flan-t5-small) |

**Memory:** a GGUF keeps its own weight type in memory. bge-m3 Q8_0 takes 1.05 GB and bge-reranker-v2-m3 Q8_0 1.2 GB, working memory included (3.2 and 3.4 GB before
2026-12-25, at the same speed and with the same results). Safetensors files are unpacked to 32-bit floats.

---

## 3. Usage & Code Examples

### C# Text Embeddings

```csharp
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;

// 1. Initialize text embedding pipeline from local SafeTensors folder
using var pipeline = HfEncoderEmbeddingPipeline.Load("models/bge-small-en-v1.5");

// 2. Generate normalized semantic embedding vector
var result = pipeline.Embed(new EmbeddingRequest
{
    Inputs = ["How do I evaluate embedding models in .NET?"],
    Normalize = true
});

float[] embedding = result.Data[0].Vector;
Console.WriteLine($"Generated embedding vector with {embedding.Length} dimensions.");
```

### CLI Command & Server Endpoints

```bash
# Generate embeddings from CLI
stingray embed -m models/bge-small-en-v1.5 -i "Semantic search in managed C#"

# Rerank search candidates
stingray rerank -m models/bge-reranker-v2-m3 -q "What is SIMD?" -c "SIMD stands for Single Instruction Multiple Data" -c "A CPU is a central processing unit"
```

In the OpenAI-compatible server (`OpenTail.Stingray.Server`), set `STINGRAY_EMBEDDING_MODEL` to automatically expose `/v1/embeddings`.

## Qwen3-Reranker (GGUF)

`qwen3-reranker-0.6b-q8_0.gguf` from `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` (0.64 GB) runs with `stingray rerank` and `/v1/rerank`. It is a text
model that answers "yes" or "no" to whether a document fits the query; the score is the share of "yes", **0 to 1**. bge and ms-marco give raw
scores instead, so a cut-off chosen for one does not fit the other. Conversions without `cls.output.weight` and the `rerank` prompt are refused,
because their scores mean nothing. Query and document together are read up to 8,192 tokens; a longer document is cut at its end.

Compared with bge on 40 questions (2026-12-22): it ordered the passages better and took about 2.5 times as long
([table](../3-product-and-runtime/2026-12-22-qwen3-search-models-plan.md#steps)). Questions for Qwen3-Embedding need an instruction in front; the
[guide](../guides/search-embeddings-rerank.md) shows it.

## 4. ModernBERT reranker (GGUF `modern-bert`)

Checkpoint: `jolleyboy/gte-reranker-modernbert-base-GGUF`, file `gte-reranker-modernbert-base-f16.gguf` (revision `574c2d4ed756`, SHA-256 `772b80e2bfc477e437b9f6d4ce6855cb7f2dc64042b0803bab524084a4bf48dd`). It is a cross-encoder reranker on the ModernBERT backbone. Run it with `stingray rerank -m <file.gguf> -q <query> -f <documents>`. The GGUF is routed by `EncoderPipelineFactory.CreateReranker`. The same GGUF also serves embeddings (`stingray embed`, mean pooling, L2-normalised, verified on 2026-11-29 against llama-server `/v1/embeddings`).

Verified on 2026-11-29 against llama-server 36d818e16 `/v1/rerank` on the same file (see the status row and the plan `docs/2-coverage/2026-11-29-modernbert-port-plan.md`): the largest score gap is 1.02e-3 on a four-document query and 4.6e-4 on a two-document query, with the tolerance at 2e-3. Token totals equal the server's usage. Embedding speed (plan steps 10c and 14, 2026-11-29; after the third performance round): 0.45 s median for `stingray embed` on the three golden inputs (410 tokens; 8 threads, the physical core count) against 0.26 s median for llama-server 36d818e16 `/v1/embeddings` (`-t 8`), about 1.7 times slower after the third round. Before that round it was 0.59 s (plan step 14), and before the first round 1.55 s.

Speed on this machine (CPU, same session; plan step 10c; ours runs the packed GEMM on 16 logical threads, not 8, see plan step 14; llama-server `-t 8`; step 10e, about 4% faster on the embed path, was not re-measured for rerank): 0.48 s median for the CLI on the 453-token, four-document rerank, against 0.27 s median for llama-server (`-t 8`), about 1.8 times slower after the third performance round. Before that round it was 0.65 s, and before the first performance round 1.66 s. The DRY pass is done; the performance pass is not finished (plan step 10, "Still open").
