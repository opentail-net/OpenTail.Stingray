# Correctness items resolved — November 2026

## 25. CPU batched-int8 prefill numerical parity — characterized

**Resolution (2026-11-21):** the CPU batched-Q8 prefill path is a faster, lower-precision alternative whose numerical effect depends on model, prompt, and metric. The parity investigation did not isolate a correctness defect in the Q8 implementation or establish a generally more accurate mode. Keep sequential per-token prefill as the default because it follows the same computation path as token-by-token decode; keep batched Q8 opt-in with `STINGRAY_CPU_PREFILL_Q8=1` (see [ADR 0003](../reference/adr-0003-cpu-int8-prefill-default.md)). Reopen this item if a reproducible discrepancy is found in the Q8-eligible route or requirements change.

Evidence is recorded in [A9c](../00-current-work.md) and `Q8PrefillGreedyParityTests`:

- Paired 2048-token `wiki.test.raw` runs: SmolLM2 `[1024,+)` PPL was 6.9839 per-token, 6.9437 batched F32, and 6.9891 batched Q8 (llama.cpp b10306: 6.9414). Qwen2.5-0.5B was 11.9818 per-token and 11.9693 Q8 (llama.cpp: 12.0055).
- First-64 teacher-forced checks: SmolLM2 mean absolute NLL error was 0.3097 per-token vs 0.1141 Q8; Qwen2.5-0.5B was 0.0575 vs 0.0565. Differences vary by model and metric.
- Raw greedy/logprob checks cover SmolLM2, Qwen2.5, Granite 4 H 350M MoE, Phi-2, and Gemma 1.1. Q8 sometimes matches more reference tokens, but other prompts favor per-token or both modes agree; neither is a universal numerical winner. Gemma's `The answer is` check has a shared divergence after eight tokens, while its math prompt matches all 16 reference tokens in both modes with identical per-position logprobs.
- `Q8PrefillGreedyParityTests` built without warnings/errors and passed 5/5 on 2026-11-21 with local model assets.

## 26. Batched embedding dropped the gated-FFN biases (jais) — fixed 2026-11-29

`ForwardPass.ExtractHiddenStatesBatch` (the path `EmbeddingEngine` takes for a GGUF with more than one input) ran the gated FFN of `EmbedBatch` without the gate, up and down biases. `PrefillCore` and llama.cpp `build_ffn` apply them (gate and up before the activation, down after the down matmul). Found by comparing batched with one-at-a-time embeddings of the same two sentences: jais `jais-family-590m-chat.Q4_K_M` gave cosine 0.19 and 0.35 against the single vectors (1.0 expected). Qwen3-0.6B, which has no FFN biases, was already bit-identical.

Fix: `ForwardPass.EmbedBatch.cs`, gated branch, the same bias placement as `PrefillCore`. After the fix the jais batch is bit-identical to the single path (cosine 1.0, max |diff| 0); Qwen3 is unchanged.

Regression test: `tests/OpenTail.Stingray.Tests.Embeddings/BatchedEmbeddingBiasTests.cs` (jais, and Qwen3 as the control; real weights, 3.1 s, none skipped). Against the pre-fix code the jais test fails (cosine 0.189837, max |diff| 0.537), so it catches the bug. Other families are not touched: the branch runs only when the FFN has biases.

## 27. Real-model tests that pass silently when the checkpoint is absent (CLAUDE.md rule 12) — fixed 2026-11-29

Model-file guards in the test projects returned early when a checkpoint or fixture was missing. The test then reported "passed" in a fraction of a second without checking anything. Each now uses `Assert.SkipUnless`, so the class shows `[SKIP]` on a machine without the file. The guards that print a "skip" message and then return were converted too.

Converted, with the commits that carry them:

- `Tests.Core/EmbeddingTests.cs`: all five real-model tests (f42afc9a, 435c47a6).
- `Tests.Vision`: five parity guards (1b1bdbe1). Pixtral, Hunyuan and GLM-4 run real checks in 3 to 6 s; Llava and the base test skip visibly.
- The rest, in the commit that closes this item: Audio 1, Diffusion 14 (nine files, including `RealEsrganRealWeightsTests` and the multi-line Wan guards), ForwardPass.Fast 2, Core `Gemma4ToolTemplateTests` 4, Diffusion `WanAppleDiagnosticTests` 1.

Verified on the Release builds: each converted class ran and either passed a real check or showed visible skips. Example runs: `GoldenParityRunnerTests` 20 of 20 real passes, `WanCrossAttnReplayTest` and `Sd3TimestepEmbedParityTests` real passes, the rest `[SKIP]`. Builds for Core, Audio, ForwardPass.Fast, Diffusion and Vision all had 0 errors and 0 warnings.

Not in scope and kept as item 28: the CUDA tests, which return early for hardware or configuration reasons and need a CUDA machine to check.

## 29. Batched embedding threw for Gemma 4 26B-A4B (parallel dense plus MoE) — fixed 2026-11-29

`ExtractHiddenStatesBatch` ran `EmbedBatch` for any MoE model whose guard passed, and `MoeFfnBatched` throws for `ParallelDenseMoe` layers, because they need the raw residual rows (`Gemma4MoeBatched`). Reproduced on the real 17 GB Q4_K_M checkpoint: an unhandled `InvalidOperationException` and exit code 127 for a two-input `stingray embed`.

Fix: `SupportsBatchedHiddenStateExtraction` excludes `ParallelDenseMoe`, so those models take the sequential extraction. On the checkpoint the two-input batch now equals the one-at-a-time vectors (cosine 1.0, max |diff| 0, 2816 dimensions, 0.97 s for the batch).

Regression test: `BatchedEmbeddingBiasTests.Gemma4_BatchedEmbeddingsMatchOneAtATime` (real weights, skipped visibly when absent). The class runs 3 of 3 with no skips, 11.9 s. It checks batch against single input; it does not compare with llama.cpp, and no Gemma 4 embedding golden exists.
