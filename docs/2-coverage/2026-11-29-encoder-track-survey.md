# Encoder track survey (2026-11-29)

Status: survey only, no code. Next encoder item: ModernBERT, once a GGUF checkpoint and a reference are in place (see below).

Method: the pinned llama.cpp 36d818e16 tree (`examples/llama.cpp/llama.cpp`) for the reference graph and the converter (`convert_hf_to_gguf.py`); Hugging Face search for GGUF builds (web search, one query per candidate; not a full Hub filter).

## Candidates

| Architecture | Reference graph (36d818e16) | Converter in the pinned tree | GGUF checkpoint found | Status |
|---|---|---|---|---|
| NeoBERT (`neo-bert`) | `src/models/neo-bert.cpp` (123 lines): pre-norm RMS, fused QKV, rotary, fused SwiGLU up, no biases, mean pool | no | none found; the official `chandar-lab/NeoBERT` is safetensors with custom code | **blocked**: no GGUF and no converter, so no independent reference |
| EuroBERT (`eurobert`) | `src/models/eurobert.cpp` (113 lines) | no | none found; the official release is ModernBERT-based safetensors | **blocked**: no GGUF |
| ModernBERT (`modern-bert`) | `src/models/modern-bert.cpp` (298 lines) | no (no `ModernBert` class) | `jolleyboy/gte-reranker-modernbert-base-GGUF` (third-party, F16 287 MB, made with upstream llama.cpp's converter; the file is a reranker on the ModernBERT backbone); no GGUF of `answerdotai/ModernBERT-base` found | **next candidate**: the reranker file gives an independent reference for the backbone |
| nomic-bert-moe | `src/models/nomic-bert-moe.cpp` (not read yet) | no (`NomicBert` is not in the converter either; the ported nomic GGUF came from a third party) | not searched yet | queued |

## Notes

- The pinned converter has no entry for any encoder family in this list, not even NomicBert. Earlier encoder GGUFs (nomic, jina, bge) came from third-party conversions, so the converter is not the gate. The gate is a GGUF file that 36d818e16 can load, plus its tensor names.
- A converter written in this repo would be a new artifact with its own validation burden. It is not started.
- ModernBERT's reranker head is a classifier. The reference for the backbone must be the hidden state (or a pooled embedding) of the same GGUF, read from llama-server or from its embedding endpoint with the pooling the GGUF declares. This needs checking against the server before any golden is written.

## Owner decisions

None taken here. The NeoBERT and EuroBERT blocks need either a GGUF from someone else or a decision to write a converter.
