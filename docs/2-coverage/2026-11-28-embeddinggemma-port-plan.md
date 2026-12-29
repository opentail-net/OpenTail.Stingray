# EmbeddingGemma (`gemma-embedding`, GGUF) port plan (2026-11-28): open items

> Finished items moved to [../done/2026-11-28-embeddinggemma-port-plan-completed-items-2026-12.md](../done/2026-11-28-embeddinggemma-port-plan-completed-items-2026-12.md) on 2026-12-22. This file keeps the open work.

Status: **encoder track done (2026-11-28); open items below.** The completed sections (checkpoints, metadata, contracts, engine design, steps 1 to 10a and the log) moved on 2026-11-29 to [docs/done/2026-11-28-embeddinggemma-completed-items-2026-11.md](../done/2026-11-28-embeddinggemma-completed-items-2026-11.md). The encoder is verified against llama.cpp 36d818e16 (the STATUS row carries the figures). The plan keeps its path because the STATUS row and the wave-plan log point here.

## Open items

- [x] `gemma-embedding2` CPU text encoder: Q8_0 vectors and token IDs verified against llama.cpp on five inputs, including 587 tokens. Supports 128, 256, 512 and 768 dimensions. [Evidence](../validation/embeddings.md#embeddinggemma-2-cpu-text-2026-12-29).
- [ ] Not tested: a native F16 checkpoint (the F16 golden uses the Q8_0 values stored as F16); inputs over 461 tokens (the context is 2048).
- [ ] `docs/models/embeddings-encoders.md` (the catalog) does not list the GGUF encoder families yet (nomic, jina and bert GGUF are not there either). The STATUS row carries the evidence.
