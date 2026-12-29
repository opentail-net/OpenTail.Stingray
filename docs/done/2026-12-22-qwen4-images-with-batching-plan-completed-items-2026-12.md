# Completed items split from 2026-12-22-qwen4-images-with-batching-plan.md (2026-12-29)

Finished items moved word for word out of [../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md). Open items stay there (step 7b). Each block notes the section it came from.

> from: ## Steps (steps 1 to 8 except 7b, moved 2026-12-29; their boxes were already ticked)

- [x] 1. `RopeDelta` in `Qwen4ExpSequenceState` (clone, restore, reset; export refuses a state that has one) and in `ExecuteQsaMixer`.
- [x] 2. Batch adapter: `PrefillImage`; no drafts for a request with pictures (the draft head has no hidden rows for picture tokens).
- [x] 3. Shared picture encoding and prompt expansion, used by the batching engine.
- [x] 4. Scheduler: picture steps; cacheable prefix capped at the first picture; no final-state retention for these requests.
- [x] 5. Loader and wrapper: enable the pair; `SupportsImageInput` and the image call forwarded by `OwnedDisposableEngine`.
- [x] 6. Tests without a model: expansion, order of steps, cap on retention, text requests unaffected, count mismatch, cancellation.
- [x] 7. Real model (2026-12-22, `STINGRAY_MAX_BATCH=4` against 1, greedy, thinking off): the same words in all seven cases: a 256x256 picture, a
  larger one, both in one question, text alone, a question on a 900-token list, a picture after that list, and a follow-up question on a picture.
  Four of them sent together (three with a picture) also gave the same words. A text request waits for pictures sent with it: 59 s for 89 tokens
  beside three pictures, against 9 s alone (PC in use).
- [x] 8. STATUS and `docs/models/qwen4.md` (2026-12-23). RUNNING has no Qwen4 row to change.
