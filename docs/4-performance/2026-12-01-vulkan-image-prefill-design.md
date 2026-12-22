# Vulkan image-token prefill: design note (Queue 5 item 7)

Status: 2026-12-01. The CPU half is written and tested: `ForwardPass.PrefillEmbeddingsWithCache` and the shared `CanPrefillEmbeddingsWithCache` guard (`src/OpenTail.Stingray.Engine/ForwardPass.Decode.cs`), with `PrefillEmbeddingsWithCacheTests` (Tests.ForwardPass, heavy, Qwen2.5-0.5B Q4_K_M). The GPU handoff (step 2 below) is not written. Parent: `docs/00-current-work.md`, Queue 5 item 7 (measurement at its "Qwen3-VL-2B" entry, 2026-12-01).

## Problem (measured)

Qwen3-VL-2B-Instruct Q8_0 with mmproj Q8_0, one 512 px image (256 soft tokens, 273 prompt tokens), `--temp 0 --no-thinking --single-turn -n 16`, three interleaved runs per backend:

| Backend | Image prefill, median | Path |
|---|---|---|
| CPU (`-g 0`) | 101.4 tok/s (95.7, 104.3, 101.4) | one batched `ForwardPass.PrefillEmbeddings` for the soft-token block |
| Vulkan, full GPU (`-g -1`) | 12.4 tok/s (12.4, 12.4, 12.5) | one `GpuForwardPass.ForwardEmbedding` call per soft token |

About 8.2 times. Each backend gives the same text in its three runs. The two backends differ from each other at the end of the answer, so equal output holds within a backend only.

## Current code paths

- Image block, `src/OpenTail.Stingray.Cli/RunCommand.Image.cs` (about lines 295 to 306): the CPU `ForwardPass` takes the batched `PrefillEmbeddings` call (line 299); any other pass takes the per-token `ForwardEmbedding` loop (line 305).
- Segmented images (Step3-VL), same file (about lines 270 to 285): the CPU batched segment branch (line 274, from commit `b02977e7`) batches each segment; the per-token loop (line 283) remains for other passes. The Vulkan segment path still feeds tokens one at a time.
- Vulkan K/V handoff, `src/OpenTail.Stingray.Engine/GpuPrefillHandoff.cs` `TryPrefillViaCpuHandoff(IReadOnlyList<int> tokens, int startPos)` (line 95): runs the CPU pass on token ids into an explicit `PagedKvCache` (`PrefillWithCache`), copies the logits, then `HandoffKv(cache, startPos + n)` and `TruncateTo(startPos + n)`. It is called only from `GpuForwardPass.Prefill` (`GpuForwardPass.cs` line 1414), that is, for token lists. Its family gate uses `HandoffPath.VulkanFullGpu` (line 88).
- The Vulkan embedding entry point, `GpuForwardPass.ForwardEmbedding` (`GpuForwardPass.cs` line 2315): uploads the row, skips the sqrt(d) embedding scale (soft tokens arrive final), handles deepstack slices (`_deepstackActive`), and calls `UploadMRopePairPositions`.

## Building blocks that already exist

- CPU `PrefillCore(tokens, cache, startPos, ..., embeddingRows, embeddingWidth)` (`ForwardPass.PrefillCore.cs` line 9): takes an explicit cache and a start position, and replaces every token lookup with the supplied rows when `embeddingRows` is set. Rows of width `embDim * (1 + nDeepstack)` carry deepstack slices.
- CPU `PrefillWithCache(tokens, cache, startPos)` (`ForwardPass.BatchedIO.cs` line 92): the token-id version of the same call, used by the text handoff.
- CPU `PrefillEmbeddings(rows, count, startPos)` (`ForwardPass.Decode.cs` line 98): the embedding version. It calls `PrefillCore` only when a batched-eligibility check passes (`RecurrentBatchedPrefillApplies`, no per-layer head dims, no unweighted norm, no per-token trunk, no TurboQuant KV, no per-layer token embedding, MoE batched support); otherwise it loops `ForwardEmbedding`. It writes into the pass's own `_kvCache`, not an external cache.
- M-RoPE: `AddMRopeImage(startSlot, nx, ny)` exists on the CPU pass (`ForwardPass.Decode.cs` line 721) and on the GPU pass (`GpuForwardPass.cs` line 2293). `GpuForwardPass.TruncateTo` (line 115) keeps the image list. `GpuForwardPass.ResetCache` (line 1389) clears it; the GPU pass's own `Prefill` path does not call `ResetCache`.

## Proposed design

1. **CPU, new wrapper:** `PrefillEmbeddingsWithCache(rows, count, cache, startPos)` mirroring `PrefillWithCache`: it calls `PrefillCore(new int[count], cache, startPos, embeddingRows, width)`. This is a thin change, since `PrefillCore` already takes the cache. It must apply the same eligibility guard as the batched branch of `PrefillEmbeddings` (see the first risk below).
2. **GPU, new handoff for a mixed prompt:** `TryPrefillSegmentsViaCpuHandoff`. It runs the CPU pass in order, one call per piece, all into the same external cache:
   - text pieces: `PrefillWithCache(ids, cache, pos)`;
   - image pieces: `AddMRopeImage(pos, nx, ny)` on the CPU pass, then `PrefillEmbeddingsWithCache(rows, n, cache, pos)`.
   Then it copies the last logits, calls `HandoffKv(cache, total)` and `TruncateTo(total)`. The GPU's own `AddMRopeImage` calls must be made at the same start slots before the handoff, because the handoff does not run the GPU's per-token loop and `TruncateTo` keeps the list as it is.
   This avoids a mixed-row call in `PrefillCore`, which does not exist: that core replaces all lookups when rows are given.
3. **Entry:** `RunCommand.Image.cs` calls the new handoff for a Vulkan full-GPU pass, with the same `CpuPrefillEnabled`, minimum-token, KV-budget and family gates as the token handoff.

### Steps

- [x] CPU wrapper `PrefillEmbeddingsWithCache` with its eligibility guard (2026-12-01)
- [ ] `TryPrefillSegmentsViaCpuHandoff` for a mixed text and image prompt
- [ ] The call from `RunCommand.Image.cs`, behind the same gates as the token handoff
- [ ] The parity test below, with its mutation checks
- [ ] Three interleaved timing runs per arm

## Risks and blockers

- **The batched-eligibility guard (closed on the CPU side, 2026-12-01).** `PrefillEmbeddings` and `PrefillEmbeddingsWithCache` now share `CanPrefillEmbeddingsWithCache`, the same expression as before. The wrapper throws when it is false, so the handoff must check it first and refuse to the per-token GPU path. Tested: the refusal test (one row), and mutant B (guard removed) fails it. Each other condition (TurboQuant, per-layer head dims, unweighted norm, per-token trunk, per-layer token embedding, MoE without batched support) still needs its own refusal case when the GPU handoff is written; only the one-row case is covered now.
- **Family receipt (blocker for default use).** `PrefillHandoffFamilies.Classify` (`PrefillHandoffFamilies.cs` line 159) matches the receipt by the exact `general.architecture` key and path. The checkpoint's key is `qwen3vl` (checked with `stingray list-metadata`). The full-GPU receipts (`VulkanFullGpu`, lines 99 to 108) cover olmoe, qwen2moe, gemma4 and phimoe only. The `qwen3` receipt (lines 62 to 64) is `VulkanHybrid` only. So `qwen3vl` is Unverified on the full-GPU path used by `-g -1`, and `Refusal` (line 186) refuses it unless `STINGRAY_HYBRID_CPU_PREFILL=all`. **So Qwen3-VL text prefill on the full-GPU path is also per token today.** A receipt needs the parity test below.
- **Deepstack.** Rows of width `embDim * (1 + nDeepstack)` must reach the CPU pass for the Qwen3-VL soft tokens, as the CPU batched path already does. The GPU per-token path handles the same width (`GpuForwardPass.ForwardEmbedding`).
- **Embedding scale.** Soft-token rows arrive final (no sqrt(d) scale), on both paths. Text pieces use the token lookup, with the scale, as in `PrefillWithCache`. The two must not be mixed by hand.
- **Numerics (not measured).** The CPU batched pass and the GPU per-token path already differ on this image (see Problem). Whether the CPU batched pass itself causes the difference is not measured; the backlog's int8-alignment entry (Queue 5 item 2, the Q8_K gap) is a candidate, not a finding. Greedy text can change at near-ties. So the parity test compares the GPU per-token image path with the GPU image handoff (same backend), not with the CPU.
- **Gates.** TurboQuant, per-layer head dimensions, bf16 KV, layer placement and the KV budget are refusals in `CpuPrefillRefusal` (`GpuPrefillHandoff.cs` line 68 for the full-GPU path; the hybrid and CUDA variants are separate). The check must be made for the image path with its image-length total.

## Parity test (to write before any receipt or default)

Heavy-gated test in `tests/OpenTail.Stingray.Tests.Vulkan`, on Qwen3VL-2B-Instruct Q8_0 with its mmproj and a fixed 512 px image. `HybridCpuPrefillHandoffTests` covers the hybrid path only, so the full-GPU counterpart is new:
- arm A: the GPU per-token image path (the current behaviour, the reference);
- arm B: the GPU image handoff (new, with the minimum forced through the gate);
- assert: the handoff is taken; prefill logits cosine above a floor, and decode min cosine above a floor, both measured first (not guessed) with margin, as in the `Handoff_ShortAndLongPrompts` test; per-step argmax agreement is reported, not asserted.
- mutation checks: drop the GPU `AddMRopeImage` registration before the handoff, skip the deepstack slices, and remove the eligibility guard; each must fail the test.

Measurement after the change: three interleaved runs per arm, the per-token build against the handoff build, equal output within the build, as for Step3-VL.

## Owner decisions (recorded, not made here)

- Whether a parity receipt for `(qwen3vl, VulkanFullGpu)` may be added. That admits the Vulkan text and image handoffs for Qwen3-VL by default, and it is an admission decision, not a STATUS row.
- Whether the Vulkan text handoff for Qwen3-VL should wait for that receipt or run under `all` for measurement only.
