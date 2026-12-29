# Qwen4 open work: outside review, checked against the code (2026-12-29)

Historical review. Later work and remaining acceptance criteria are tracked in the [current open work plan](2026-12-29-qwen4-open-work-plan.md).

Review notes for [the open work plan](2026-12-29-qwen4-open-work-plan.md). An outside assessment of Qwen4 and the Stingray runtime around it was checked claim by claim, against the source files and docs named below. Verdicts: **Confirmed**, **Partly**, **Stale** (true once, not now), **Not checked**. Nothing here was re-measured; numbers are the ones recorded in the docs.

## Claim checks

| # | Claim in the outside review | Verdict | Evidence |
|---|---|---|---|
| 1 | Server tool loop runs calls one after another | Confirmed | `src/OpenTail.Stingray.Server/Endpoints/ServerToolLoop.cs:121-124`: `foreach` with `await RunServerCallAsync` |
| 1b | A mix of server and client tool calls goes back to the client | Confirmed | `ServerToolLoop.cs:115-117`: server calls run only when `calls.All(...)` names a server route |
| 1c | Default loop limit 8 steps; results truncated | Confirmed | `OpenTailStingrayServerOptions.cs:357` (`ToolMaxSteps = 8`), `:369` (`ToolResultMaxChars = 16000`); `ServerToolLoop.cs:192` |
| 1d | Not yet run against a live OpenTail Orca server | Confirmed | [qwen4.md](../models/qwen4.md) (tool section): "tested with a fake tool source ... Not yet run against a live OpenTail Orca server" |
| 2 | Qwen4 loader requires a GGUF file | Confirmed | `src/OpenTail.Stingray.Engine/Architectures/Qwen4ExpArchitecture.cs:25`: "qwen4exp needs a GGUF model." No SafeTensors path exists for Qwen4 |
| 3 | 64k and 128k measured; 256k declined; 1M not practical | Confirmed | [features plan, 7.4](../done/2026-12-12-qwen4-features-plan.md): owner stopped at 128k on 2026-12-17; 1M needs about 53 GB of state beside the 31 GB model |
| 3b | 112,622 tokens, about 67.5 minutes of prefill, 5.03 GB of state, correct answer after a restart | Confirmed, one run | Same plan: prefill 4,050.9 s, state 5,400,869,908 bytes, reload 37.0 s, planted fact `KESTREL-2956` answered. One needle, one run; not a retrieval study |
| 3c | (not in the outside review) first autoload on default settings refused the 128k cache | Caveat | Same plan, 7.5: "would need 5150 MB, more than the prefix cache's 4096 MB"; the reload above is valid only after the 2026-12-18 change |
| 3d | Model guide describes measurements only to 33K | Stale, fixed | [qwen4.md](../models/qwen4.md) row "Long context" said "measured to 33k tokens"; updated in the same commit as this note |
| 4 | Video input needs ffmpeg | Confirmed | [qwen4.md](../models/qwen4.md) feature table: "needs ffmpeg on PATH" |
| 4b | Video requests need `STINGRAY_MAX_BATCH=1` | Confirmed | [qwen4.md](../models/qwen4.md) (video note); `OpenAiEndpoints.cs:271-273`: video cannot be combined with separate image or audio parts |
| 4c | Six-second clips took about 102 and 115 seconds | Partly | "102 s and 115 s per clip" is in [features plan](../done/2026-12-12-qwen4-features-plan.md) (video section). The clip length (six seconds) was not checked |
| 4d | API token accounting leaves out video frames | Confirmed for Qwen4 video | `src/OpenTail.Stingray.Engine/InferenceEngine.cs:1149-1158`: the prompt count has branches for MUSE and LFM3 video and for images, but none for Qwen video, so it falls back to the token array (one pad per video). Prefill still runs every frame (`SpliceQwenVideos`, line 479) |
| 4e | MTP is disabled when a request has image or video input | Confirmed, and audio too | `InferenceEngine.cs:1296`: `useMtp = false; useDSpark = false;` when there are images, videos or audio |
| 4f | Images work with batching | Confirmed | [qwen4.md](../models/qwen4.md) image row; [images plan](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md) step 7 |
| 5 | No Qwen4 Vulkan implementation | Confirmed | No Qwen4 file in `src/OpenTail.Stingray.Vulkan` (search for "qwen4", none found) |
| 6 | Rollback only to the start of the current turn; no fork from an older checkpoint | Partly | Qwen4 keeps a snapshot per turn (`Qwen4ExpBatchedForwardPass.cs:362`, `KeepsTurnSnapshot => true`; `HotSession.cs:131`). Recurrent state can only be rolled back to a saved position ([handover](../4-performance/2026-12-19-qwen4-speed-handover.md), "Traps"). Whether forks from older checkpoints are refused was not checked. Fork code exists (`Sessions/HotSession.cs`, `ISessionTree.cs`) |
| 7 | Thinking and JSON-schema output cannot be combined | Confirmed | `OpenAiEndpoints.cs:174-180`: an explicit request for thinking with a schema gets a 400. `ResponsesEndpoints.cs:130-132`: thinking is turned off for schema output. Reason recorded: thinking on gave no output at all (2026-12-17) |
| 8 | Collections are loaded into memory | Confirmed | `src/OpenTail.Stingray.Server/Collections/CollectionStore.cs` reads the whole file; `CollectionFile.Nearest` is a linear cosine scan over every chunk |
| 8b | Reranker architecture support is limited | Not checked | No evidence gathered |

## Points the outside review did not raise

- **C1 may already be fixed.** The plan's C1 (image tokens counted as one in `usage.prompt_tokens`, 48 against 117) was measured on 2026-12-11. The single-request path now counts expanded image tokens (`InferenceEngine.cs:1158`, `ExpandedImageTokenCount`). Measure before closing.
- **Audio also turns MTP off** (claim 4e). Any MTP change for multimodal input has to cover audio too.
- The plan's S6 covers long-context decode only. Long-context prefill is the bigger number: 112,622 tokens averaged about 27.8 tokens a second, against 36 at 64k (features plan, 7.4). Saved state was about 47,970 bytes a token.

## Suggested order (outside review; the owner decides)

1. Concurrent tool calls, and mixed server and client calls (R1, R2).
2. A live OpenTail Orca test (R3).
3. A SafeTensors path for Qwen4, with parity against the GGUF output (R5).
4. Video batching and video token accounting (R7, R8).
5. MTP with image, video or audio input (R9).
6. Session rollback and forks (R10).
7. Long context at 64k to 128k: speed, repeatability, and more than one needle (R6).
8. Vulkan for Qwen4 (R13), only if a discrete GPU shows a gain (CLAUDE.md rule 13).
