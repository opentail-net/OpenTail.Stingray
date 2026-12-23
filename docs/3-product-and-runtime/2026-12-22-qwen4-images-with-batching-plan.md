# Qwen4: pictures together with batching and saved document caches

Goal: `STINGRAY_MMPROJ` works with `STINGRAY_MAX_BATCH` above 1, so one server can read pictures, reuse saved document caches and
answer several requests. Until now the loader refuses the pair (`InferenceEngineLoader.cs`).

## Contracts this must satisfy

- **`IInferenceEngine.GenerateImageChunksAsync`**: one `<|image|>` marker per picture; same chunk kinds as text. A count mismatch is an error.
- **`ContinuousBatchingEngine`**: a token's index is its position (`StartPosition + Consumed`, `ActiveSeq.Position`), and the Qwen4 pass
  checks it (`Shared block at ...`, `BatchVerify at ...`).
- **Qwen4 M-RoPE**: a picture of nx by ny takes nx*ny tokens but moves the text position by max(nx, ny). So index and position part ways.
- **Prefix cache and saved caches**: entries match by token ids. Two pictures give the same pad ids, so nothing at or after the first picture may be
  retained or matched.
- **Text requests** must stay bit for bit the same.

## Design

- The sequence state gets a `RopeDelta` (position minus index; 0 without pictures). It is copied with the state and added in one place, where
  `ExecuteQsaMixer` turns a position into an angle. The rest of the engine keeps using the index.
- A prompt is expanded before admission: each pad becomes nx*ny pad tokens, with a list of pictures by start index. Length checks, the KV budget and
  usage counts are then right without special cases.
- The vision encoder runs on the caller's side, one picture at a time, so other requests keep decoding meanwhile.
- Prefill stops at a picture's start, runs it as one step, and carries on with the text.

## Steps

State 2026-12-22: steps 1 to 6 are built and pass their model-free tests (`ContinuousBatchingPictureTests`). **Not yet run on the real model with a picture.**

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
- [ ] 7b. Not checked: text speed against the build before this change; a picture after a document cache loaded from disk.
- [x] 8. STATUS and `docs/models/qwen4.md` (2026-12-23). RUNNING has no Qwen4 row to change.

## Not in this plan

- Video in batching mode: refused with a clear message.
- Reusing the state after a picture between turns (needs the picture's hash in the cache key).
- A picture is one long step: other requests wait while it is read. Measure in step 7, split if it hurts.
