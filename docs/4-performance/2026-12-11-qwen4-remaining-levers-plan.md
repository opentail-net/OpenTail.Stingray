# Qwen4-35B-A3B: remaining speed levers against llama.cpp (plan, 2026-12-11)

> Open items moved to [the open work plan](2026-12-29-qwen4-open-work-plan.md) on 2026-12-29. Closed items are in [the done file](../done/2026-12-11-qwen4-remaining-levers-plan-completed-items-2026-12.md). This file keeps the history and evidence.

Owner request (2026-12-11): "make a plan for the remaining levers, so we know how to address those properly".
Model: bartowski Qwen4-35B-A3B Q4_K_M (`qwen4exp`), CPU, `-t 12`, Ryzen 7 5700G, AVX2. Reference: llama.cpp at
`-t 12` (llama-server / llama-bench). History and finished work: [2026-12-10-qwen4-cpu-performance-plan.md](2026-12-10-qwen4-cpu-performance-plan.md).

Summary of everything tried, for whoever continues: [2026-12-19-qwen4-speed-handover.md](2026-12-19-qwen4-speed-handover.md).

## Where we stand (measured 2026-12-11, CLI, quiet machine unless noted)

| Case | Stingray | llama.cpp | Ratio |
|---|---|---|---|
| Prompt reading, 620 tokens | 47.4-47.7 tok/s | 59.9 | 0.80x |
| Prompt reading, 8,200 tokens | 50.8 | 52.4 | 0.97x |
| Prompt reading, 33,100 tokens | 45.0 | 38.9 | 1.16x |
| Decode, short context | 9.5-9.9 | 10.4 | 0.91-0.95x |
| Decode at 8.2k | 8.4-8.5 | 9.8 | 0.86x |
| Decode at 33k | 8.1 (with lever C1) | 9.0 | 0.90x |

llama.cpp figures were taken earlier the same day, not interleaved; this machine drifts about 10% over a day.

Prompt profile at 8,200 tokens (`STINGRAY_Q4E_PROFILE=1`, ms per prompt token, total about 20 after the QSA fix):
routed experts 7.5 (gate+up 4.4, down 2.2), GDN mixer 5.9, QSA mixer about 3 at 8k, HC mix 2.9, PLE 1.7,
shared expert 0.9, router 0.24. llama.cpp per-op at 512 tokens (section-by-section table in the history plan):
routed experts ~3.7, HC mix ~2, GDN recurrence 0.55, shared 0.62, router 0.09.

Decode profile (older, about 105 ms per token at the time; re-profile is step 0.2): routed experts 23-26, GDN 31,
HC mix 14.4, logits 10.7, QSA 10, shared 4.

**Prompt reading again, 2026-12-25** (CLI, `-t 12`, quiet PC, `STINGRAY_Q4E_PROFILE=1`; llama.cpp not run): 788 tokens at 55.8, 56.9 and 57.2 tok/s, 3,696 tokens at 54.7.
Milliseconds per token at 788 and 3,696 tokens: routed experts 6.4 and 5.7 (gate+up 3.8 and 3.4, down 1.8 and 1.6), GDN mixer 5.2 and 5.2, HC mix 2.5 and 2.6, sparse attention 2.3 and 3.5,
shared expert 0.78 and 0.77, PLE 0.28 and 0.33, router 0.22 and 0.20. The small pieces are used up. What is left is the experts' arithmetic, and its lever is A5, which the owner parked.

## Contracts this must satisfy

- **Bit-identical by default.** Every default-on change keeps the CLI text md5 unchanged on the baselines below and
  passes all `Qwen4Exp*` Core test classes. A change that alters numerics ships as a setting, default off, with a
  perplexity number against llama.cpp (4.70) recorded before any default change (owner rule 2026-12-10: owner
  decisions become settings with my default).
- **`MultiTokenMatVec`** (`MatVec`, `MatVecGroups`, `MatVecMany`, `MatVecQ4KQ8K`): each token's output is bit-identical
  to the single-token kernel (`SimdKernels.DotQ4K_Q8KS` and friends). The unit tests pin this; a new tile must be
  added to them.
- **`IForwardPass` MTP members** (`MtpForward`, `PrefillMtp`, `BatchVerify`, `RestoreBatchSnapshot`,
  `MaxBatchVerifyTokens` = 48 on Qwen4, `MtpAutoEligible`): `MtpDecoder` relies on BatchVerify returning the logits
  after each token and on RestoreBatchSnapshot rewinding GDN and QSA state to any length inside the block.
  `Qwen4ExpSpeculativeLosslessTests` pins greedy MTP output = plain output.
- **`Qwen4ExpQsa.SelectTopKPools`**: picks exactly the set `SelectTopKPoolsBySelectionSort` picks (theory test).
- **Environment switches**: every new `STINGRAY_*` name goes into `KnownEnvironmentVariables`,
  `EnvironmentVariableClasses` and `docs/reference/env-var-inventory.md` in the same commit (the inventory test fails
  otherwise).
- **Measurement method**: interleaved A/B on a quiet machine (owner not on the PC), at least 2 runs per side,
  `scratchpad/perf/pf.sh <tag> <runs> <prompt> <ngen>`; keep a change only if measurably better (CLAUDE.md rule 7).
  md5 baselines: `prompt.txt -n 128` a69d6308, `long.txt -n 8` 2ac83115, `hay-8k.txt -n 32` fdc74b40,
  `hay-32k.txt -n 32` 539fa2aa.

## Order and why

C (finish) -> F (minutes) -> A (largest prompt gap, and gates B) -> B (the only lever that could put decode ahead) ->
D, E (small, independent) as filler between long runs.

## A. Routed experts at small batches (prompt reading; gates MTP)

Why: the largest prompt-reading gap (7.5 against ~3.7 ms per token). With 8 of 256 experts per token, a 512-token
chunk gives most experts 1-16 tokens, and our Q4_K x Q8KS kernel drops to 56 G multiply-adds/s at 4 tokens
(against 79-105 at 128). The same weakness makes MTP's 2-4-token verify cost nearly as much as 2-4 single steps.

## B. MTP self-speculative decoding (decode)

Why: the file ships an MTP draft head. Measured 2026-12-11: greedy output identical, 68% of drafts accepted, but
7.9-8.0 against 9.3-9.4 tok/s plain, so Auto leaves it off. At 68% acceptance with one draft per step, a verify step
that cost about one plain step would give roughly 1.3-1.5x; ours costs much more.

- Tried 2026-12-19, not kept: confident depth. With one draft per step, go on to three (a 4-token verify) when the head's top
  probability is at least 0.80 after the first and second draft. 3 rounds interleaved, text identical: JSON 13.2/13.4/13.3
  -> 13.9/14.1/13.0, new code 12.8/12.8/11.8 -> 11.8/12.6/11.6. Block cost on the code prompt: 2 tokens 136 ms, 3 tokens
  176 ms, 4 tokens 196 ms; the extra drafts (about 5 ms each, many discarded) use up the gain.

## C. Long-context decode

## D. Small prompt-reading pieces (each bit-identical, each its own A/B)

## E. Decode internals (each bit-identical)

- **The floor, measured 2026-12-25** (`kernel-bench-cs q8-bandwidth`, quiet PC): plain reading reaches 39 GB/s, the Q8_0 kernel 34, 37 and 38 GB/s with 8, 12 and 16 threads. One word reads about 3.1 GB: GDN 1.07, experts 0.63, logits 0.55, HC mix 0.37,
  sparse attention 0.33, shared expert 0.14, router 0.09. That is about 80 ms, or 12 tokens a second at best on this PC. Profile the same day (160 words, 16 threads): 92.3 ms in the timed stages, 9.6 tokens a second.
  | Stage | Now, ms | At 39 GB/s, ms |
  |---|---|---|
  | GDN mixer | 29.7 | 27.5 |
  | Routed experts, with the router | 24.8 | 18.3 |
  | HC mix | 13.0 | 9.4 |
  | Logits | 10.9 | 14.1 (so this stage reads faster than the bench did) |
  | Sparse attention | 8.6 | 8.5 |
  | Shared expert | 4.1 | 3.6 |

  What is left is about 6 ms in the experts and 4 ms in the HC mix, together a tenth of a word's time.

## Not doing

- Vulkan on the iGPU: shares RAM with the CPU on this machine (CLAUDE.md rule 13).
- OpenBLAS: never (owner directive).
- More bit-identical expert-kernel micro-tweaks beyond A3/A4: the 2026-12-11 bench showed ggml's own loop order
  slower in our code (95 against 160 G/s).

## Owner decisions

- Compact attention (C2): on by default since 2026-12-22 (see C2).
- **2026-12-22: the owner delegated three defaults** (decide from measurements): compact attention, the thinking limit, and the
  chat image model.

## G. Several conversations, and saving one to disk (owner request 2026-12-11)

Measured first: two agent conversations taking turns (A1, B1, A2, B2, ..., `gaps/tools/agent2.js`, 11 turns).

| Server | Time | Prompt tokens reused |
|---|---|---|
| Stingray default (single-conversation engine) | 156 s | 0 of 6,106 |
| llama-server defaults (slots, RAM prompt cache, checkpoints) | 86 s | 3,874 of 5,737 |
| Stingray `STINGRAY_MAX_BATCH=2`, before the fixes below | 100 s | 3,356 of 6,106 |
| Stingray `STINGRAY_MAX_BATCH=2 STINGRAY_PREFIX_CACHE_MB=4096`, after | **73 s** | **5,030 of 6,106** |

Times approximate (the owner used the PC during some runs); reuse counts are exact.

## H. Final comparison (2026-12-11, quiet machine, one session)

`scratchpad/perf/final.sh`. Text md5 unchanged in every Stingray run.

| Case | Stingray | llama.cpp |
|---|---|---|
| Prompt reading, 141 tok | 42.1-42.6 | 58.88 (llama-bench pp141) |
| Prompt reading, 620 tok | 52.4-53.3 | 59.45 (pp620) |
| Decode, short prompt | 9.7-10.0; **MTP 10.3** (plain 9.9 in the same pairs) | 10.82 (tg128) |
| Prompt reading, 8,200 tok | 51.0 | 52.6 (llama-server) |
| Decode at 8.2k | 8.8 | 9.5 |
| Prompt reading, 33,100 tok | 43.4 | not re-measured (the owner needed the PC; 38.9 earlier the same day) |
| Decode at 33k | 8.0 | 9.0 earlier the same day |

## I. Image generation next to the chat model (owner, 2026-12-11: "make sure diffusion works with it")

`POST /v1/images/generations` answered 501. `ServerImageGenerator` now runs the checkpoint at `STINGRAY_IMAGE_MODEL`
(`OpenTailStingrayServerOptions.ImageModelPath`) with the CLI's SDXL pipeline and defaults (distilled checkpoints 4 steps,
guidance off; others 20 steps, guidance 7.5), loaded on the first request, one image at a time, PNGs as `b64_json`.
Extensions: `negative_prompt`, `seed`, `steps`, `guidance_scale`. Unset: 501 as before; a missing or non-SDXL checkpoint:
501 with the reason; bad `size`/`n`/`response_format`: 400 before any load. The diffusion assembly loads only when an
image is made. Tests: `OtherEndpointParameterTests` (missing/unsupported model, bad size and count).

## J. Client compatibility (2026-12-11, AFK)

## K. Left over from the features plan

The [features plan](../done/2026-12-12-qwen4-features-plan.md) is done. These are the notes it left open.
