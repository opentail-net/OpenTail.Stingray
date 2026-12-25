# Code review findings, 2026-12-22

A logic review of the newer server, session and batching code. It follows [the November review](../2026-11-26-full-review.md),
which covered the build, security basics and tidiness and did not read most of the source. Its open items (S1 to S10, N1 to N11)
are **not repeated here**; its own table holds their status.

**How far to trust these.** Every item was found by reading the code named, at `8944a213`. None has been reproduced by a running
test yet, so each fix starts with a test that fails. No code was changed by this review.

**Read:** the batching engine's request entry, main loop and shutdown; the Qwen4 batched adapter; saved caches; document
collections; the server tool loop and MCP client; the image generator; speech with reference audio; parts of cold sessions.
**Not read:** most of the engine's forward passes, Vulkan, CUDA, tokenizers and templates, the Responses route, the audio and
diffusion pipelines themselves, and the CLI.

## Must fix

- [x] **R1. One failed decode step leaves the server hanging while it reports healthy.**
  - Where: `ContinuousBatchingEngine.cs`, `BatcherLoop` (`catch (Exception ex) { fatal = ex; }` and the `finally` after it),
    `GenerateChunksAsync`, `GenerateRetainedChunksAsync`; `HealthEndpoints.cs`, `/health`.
  - What happens: an exception in a decode step ends the loop. Requests already in flight get the error. The request queue is
    not closed (only `Dispose` calls `_queue.Writer.TryComplete()`) and `_disposed` stays false, so a later request is accepted
    and waits for a reader that no longer exists, until its client gives up. `/health` always answers "ok".
  - A single request can cause it: the "not permitted by choice constraint" exception is thrown inside the shared loop.
  - Fix: on a fatal error, close the queue with that error, so new requests fail at once, and have `/health` report it. Then
    decide whether the engine should restart its loop or the model should be reloaded. Fail only the request concerned when the
    error belongs to one request.
  - Test: a fake forward pass that throws once; a second request must fail promptly, and `/health` must not say "ok".
  - **Done 2026-12-22.** The queue is closed with the error, later requests get `EngineFailedException` at once, and `/health`
    answers 503 `"failed"` (`/status` says "failed" too). An error in one request's own sampling or constraint ends that request
    only. Found while fixing: a first token that failed left its request on no list, so it was never answered, and
    `AllowedChoices = [""]` was enough to stop the engine. Tests: `ContinuousBatchingFailureTests` (3) and
    `Health_And_Status_ReportAFailedEngine`; the three engine tests fail with the fix switched off.
  - [x] Decided 2026-12-22 (AFK): a failed engine does not restart itself. After a step that threw, the caches and scratch shared by
    the requests are in an unknown state, and going on could give wrong answers that nobody notices. The server says 503
    `"failed"`, so a person or a supervisor restarts it.

## Should fix

- [x] **R2. One damaged collection file breaks the whole list.** `CollectionStore.ListAsync` parses every file in one loop, so one
  `CollectionFormatException` makes `GET /v1/collections` answer 500 for all of them. `SavedCacheStore.ListAsync` already handles
  this per file. Fix: list the damaged one with its reason. While there: listing reads every file in full, vectors included, just
  to count, and holds the lock that queries need. Read the counts without the vectors.
  **Done 2026-12-22:** a damaged file is listed with its reason in `error`, and vectors are skipped, not read. The lock is still
  held, for less time. Also fixed: a header that is not valid JSON was an unhandled error on every collection route. Test:
  `List_ShowsADamagedCollectionWithItsReason_AndTheOthersAsUsual`.
- [x] **R3. One failed MCP call can break other calls to the same server.** `McpToolSource.WithClientAsync` drops and disposes the
  shared connection on any exception except cancellation, while other requests may be using it. Fix: drop it only when the
  connection itself failed, and dispose it once its other calls have finished. To check first: which exception the SDK throws when
  the server merely rejects a call; if it is an ordinary one, a bad argument is enough to trigger this.
  **Done 2026-12-22:** the SDK reports a refused call as `McpProtocolException`, which no longer drops the connection; a dropped
  one is closed when its last call has ended. Also fixed: a server that exited between calls made every later call wait out its
  time limit, because a time limit never drops a connection. Tests: `McpToolSourceConnectionTests` (2), against a real MCP server
  in process. The refusal test fails with the old rule; the reconnect test's failing run was seen before its fix.
- [x] **R4. An image keeps being made after its client has gone.** `ServerImageGenerator.GenerateAsync` and `EditAsync` pass the
  cancellation token to `Task.Run`, which only checks it before starting; the SDXL, Z-Image and FLUX.1 pipelines take no token.
  The next image waits, and chat stays slower, until it ends. The tool time limit (default 120 s) has the same gap: the call does
  not return on time. Fix: check a token between denoising steps.
  **Done 2026-12-22:** the pipelines' per-step callback now stops the image within one denoising step (not during text encoding or
  the final decode). `EditAsync` also lacked the thread cap that new images have; it has it now. Tests:
  `ServerImageGeneratorCancellationTests`, with a stand-in for the drawing; not run with a real image model.
- [x] **R5. A voice recording can be left in the temp folder.** `OpenAiAudioEndpoints.cs`, `/v1/audio/speech`: `reference_audio` is
  written to `stingray-ref-*.wav` before the `try` whose `finally` deletes it. A client that disconnects during the write, or a
  failed write, can leave a partial or whole recording of someone's voice. Fix: move the write inside that `try`.
  **Done 2026-12-22.** The existing test covers removal after a normal request; a write cut short is not tested.
- [ ] **R6. The CPU thread limit is not applied everywhere.** `STINGRAY_CPU_THREADS` and `--threads` set `SimdKernels.CpuThreads`,
  but many loops call `Parallel.For` without it, so they may use every logical processor. Examples: `GdnKernels.GdnStepFast` (used
  by Qwen4), `PackedSgemmF32`, `Q8_0BatchedLinear`, `RepackedGemm`, `BlockwiseQuant`, `SkipLayerNorm`, parts of `SimdKernels`, and
  the encoders. Some are deliberate (`ParallelForUncapped`), and `MmapPrefault` waits on the disk, so do not change them in bulk.
  Fix: go through them one by one and time each on the path that uses it, because a cap can also slow a loop down.
  **Sites listed 2026-12-22 (by reading; nothing timed).** The cap is `SimdKernels.ParallelOpts`; a plain `Parallel.For` ignores it and
  the spin pool as well. In this order:
  - [x] (Capped 2026-12-23, `8eb95a01`; ticked 2026-12-25.) `GdnKernels.cs:825` (`GdnStepFast`): Qwen4, every token, every GDN layer.
  - [x] (Capped 2026-12-23, `8eb95a01`; ticked 2026-12-25.) `GdnKernels.cs:850` (`GdnRecurrenceChunk`): Qwen4 prompt reading and draft checking, every GDN layer.
  - [ ] `SimdKernels.cs:653` and `:794`: preparing batched matrix products, other text models.
  - [ ] `ForwardPass.Attention.cs:1141` and `:1189`: attention at decode in other text models (`ParallelForUncapped`).
  - [ ] `PackedSgemmF32.cs:109`: audio, vision, diffusion and encoders; time each user, one change moves all of them.
  - Corrections to the examples above: Qwen4 does not use `PackedSgemmF32`, and `Q8_0BatchedLinear` serves audio only. Audio (about 325
    loops) and vision (83) apply no cap at all; diffusion has its own (`DiffusionParallel`). `CpuSgemm` is deliberate: it was measured.

## Notes

- [x] **R7. Listing saved caches can make a save fail.** `SavedCacheStore.ListAsync` opens files outside the file lock with
  `FileShare.Read`. On Windows, replacing a file that is open that way is refused, so a save to the same name at that moment
  can fail. The old file stays intact. Fix: open with `FileShare.Read | FileShare.Delete`, or list under the lock.
  **Done 2026-12-22:** each file is read under the lock. Test: `ListingWhileSaving_NeverMakesASaveFail`. Not covered: a save while
  the same cache is being loaded, which also holds the file open.
- [x] **R8. The image generator can be disposed while it is working.** `ServerImageGenerator.Dispose` does not wait for its lock, so
  stopping the server during an image can free the pipeline under it. Fix together with R4.
  **Done 2026-12-22:** `Dispose` stops the image, waits up to 60 s, and leaves the memory to process exit if it has not stopped.
- [x] **R9. The message for a missing Z-Image text encoder names the wrong pattern.** It says `Z-Image-*.gguf`; the search is for
  `Z-Image-Abliterated*.gguf`. A user who follows the message still gets the error. **Done 2026-12-22.**
- [x] **R10. The tool step limit is not explained.** At the limit the client receives the model's last request for a *server* tool,
  which it cannot run. A test covers this, so it is intended, but `docs/models/qwen4.md` says the client receives the final answer.
  Add a sentence there. **Done 2026-12-22.**

## Looked at and dropped

- Large request bodies: ASP.NET Core's default size limit applies, and nothing in the server project raises it.
- Large saved sessions against the 100 MB block limit: the state is cut into 32 MiB blocks when it is written.
- `NotImplementedException` in `MemoryHierarchy`: internal, and `Prefetcher.cs` already says so.

## Order

R1 first. Then R5 and R2 (small), R4 with R8, and R3. R6 needs timing runs on a quiet machine. R7, R9 and R10 whenever those files
are next open.
