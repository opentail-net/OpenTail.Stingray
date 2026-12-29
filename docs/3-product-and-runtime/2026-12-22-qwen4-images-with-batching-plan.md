# Qwen4: pictures together with batching and saved document caches

> Open items moved to [the open work plan](../4-performance/2026-12-29-qwen4-open-work-plan.md) on 2026-12-29. Closed items are in [the done file](../done/2026-12-22-qwen4-images-with-batching-plan-completed-items-2026-12.md). This file keeps the history and evidence.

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

State 2026-12-29: every step is built and tested, and steps 1 to 8 are in the done file. Step 7 ran on the real model on 2026-12-22 (the same words in all seven cases). Step 7b is open.

## Not in this plan

- Video in batching mode: refused with a clear message.
- Reusing the state after a picture between turns (needs the picture's hash in the cache key).
- A picture is one long step: other requests wait while it is read. Measure in step 7, split if it hurts.
