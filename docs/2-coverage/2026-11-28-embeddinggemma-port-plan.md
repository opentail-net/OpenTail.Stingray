# EmbeddingGemma (`gemma-embedding`, GGUF) port plan (2026-11-28): open items

Status: **encoder track done (2026-11-28); open items below.** The completed sections (checkpoints, metadata, contracts, engine design, steps 1 to 10a and the log) moved on 2026-11-29 to [docs/done/2026-11-28-embeddinggemma-completed-items-2026-11.md](../done/2026-11-28-embeddinggemma-completed-items-2026-11.md). The encoder is verified against llama.cpp 36d818e16 (the STATUS row carries the figures). The plan keeps its path because the STATUS row and the wave-plan log point here.

## Steps

- [x] 10b. CI check after push: the commit that added the STATUS row and the wave-plan entry (`56f68c90`) has CI run `46160206004`, success (2026-11-29 check).

## Open items

- `gemma-embedding2` (`src/models/gemma-embedding2.cpp`, 225 lines): a second variant in the reference. Not started.
- Not tested: a native F16 checkpoint (the F16 golden uses the Q8_0 values stored as F16); inputs over 461 tokens (the context is 2048).
- `docs/models/embeddings-encoders.md` (the catalog) does not list the GGUF encoder families yet (nomic, jina and bert GGUF are not there either). The STATUS row carries the evidence.
