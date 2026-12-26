# Qwen4-35B-A3B: remaining speed levers against llama.cpp (plan, 2026-12-11)

> Finished items moved to [../done/2026-12-11-qwen4-remaining-levers-plan-completed-items-2026-12.md](../done/2026-12-11-qwen4-remaining-levers-plan-completed-items-2026-12.md) on 2026-12-22. This file keeps the open work.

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

- [x] **Done 2026-12-25; what was left outside the kernels is gone.** At 1,309 tokens the experts took 6.2 ms per token: gate and up 3.6, down 1.65, copying inputs together 0.13, copying results back 0.21.
  - Each token's input was copied and rounded once for every expert that reads it: eight experts, gate and up. `MultiTokenMatVec.MatVecPicked` rounds each token once and lets the experts pick theirs from there;
    the results stay where the experts wrote them until they are added up. The same bits.
  - Experts 6.2 → 5.0 ms per token. Three warm pairs of neighbouring runs: 52.7 → 57.0, 52.4 → 55.7, 60.5 → 63.7 tokens/s; the process's own memory 1,015 to 1,039 → 919 to 924 MB; the same answer.
  - Products cut into few pieces (up to 8 per thread) hand them out in turn now (`SimdKernels.KernelPieces`): at 512 tokens the mix's 260-row product takes 16 and 12% less time in two runs, a 2,048-row one 3 and 16%, the same bits.
    That is 1 to 2% of a prompt, too little to see in whole runs, which vary by 8%. Not for the experts: their thousands of pieces took 36% longer that way.
  - A2 (original item) In-model split: the existing sub-timers (`.. ex gate/up`, `.. ex down`, gather, scatter, combine) at 620 and
  8k tokens against the A1 kernel time for the same counts. Why: the 2026-12-11 notes found about 25 ms per layer
  per 512 tokens outside the kernels before the buffer reuse; check what is left.
- [ ] **Low priority since 2026-12-25, not tried.** The four-input Q4_K product was rewritten on 2026-12-22 (31 to 42 GMAC/s on one core), and the rounded inputs are shared by all experts now (A2),
  so there is less for this to save than when it was written. Only the gates are Q4_K in this file; the experts' up and down matrices are Q6_K.
  - The Q6_K product was tried the same day, in a bench outside the repository, on one core: decoding the row once into a buffer for eight inputs gave 63.1 against 63.7 GMAC/s at 2,048 inputs and 51.5 against 48.4 at 512;
    four inputs in one pass was slower (49.1 against 59.1). The same bits, no clear gain, so the code stays.
  A3 (original item) Bit-identical small-batch tile: two weight rows times 4 tokens per pass (`DotQ4K_Q8KS_2Row` exists for one
  token, `_4In` for one row). Each output must equal `DotQ4K_Q8KS` for its row and token, so the unit-test pattern of
  the existing tiles applies. Why: halves the activation loads and reuses the unpacked scales across rows. Keep only
  if A1's bench and an interleaved 620-token A/B both improve.
- [ ] A5 Repacked Q4_K -- **parked by the owner (2026-12-11: "keep this in the back pocket")**. (owner said "do that", 2026-12-11; built as a setting, default off): interleave 8 rows of Q4_K
  at load into ggml's q4_K 8x8 layout and port its AVX2 gemm/gemv (llama.cpp `ggml-cpu/repack.cpp`, MIT; record the
  revision). Setting `STINGRAY_Q4E_Q4K_REPACK=1` (registered as experimental). Memory: the weights are a read-only
  mapping of the file, so repacking needs either a second copy of the routed gate tensors (about 1/3 of the 21 GB
  file) or a copy-on-write mapping whose repacked pages replace the file pages (no net growth, but they become private
  memory the OS can no longer drop and re-read). The owner discarded copy-based expert residency on 2026-11-09 for
  its duplicate memory, so which of the two is acceptable is an owner question before A5 starts. Gate for a default change: prompt speed better
  in interleaved A/B, perplexity within 0.01 of the Q8KS default, owner agrees.
- Done when: routed experts below 5 ms per prompt token at 620 tokens, or A1-A5 measured and recorded.

## B. MTP self-speculative decoding (decode)

Why: the file ships an MTP draft head. Measured 2026-12-11: greedy output identical, 68% of drafts accepted, but
7.9-8.0 against 9.3-9.4 tok/s plain, so Auto leaves it off. At 68% acceptance with one draft per step, a verify step
that cost about one plain step would give roughly 1.3-1.5x; ours costs much more.

- [x] B2b Small-chunk efficiency (target: verify of 2 tokens about 120 ms, MTP near 11 tok/s). **Reached 2026-12-25.** Processor only, 12 threads, PC quiet, 200 tokens written at
  temperature 0, three rounds taking turns, the same text in every round of a setting:

  | Tokens a second | Drafts off | Drafts on (the default) | Accepted | One step (a draft and the check of 2 tokens) |
  |---|---|---|---|---|
  | Prose | 9.6 / 10.8 / 10.9 | 12.7 / 13.9 / 13.8 | 75% | 127 ms |
  | Code | 10.6 / 10.8 / 10.8 | 14.3 / 14.4 / 14.4 | 80% | 122 ms |

  The two settings write different words because plain writing applies the repeat penalty and drafting does not.
  - Tried 2026-12-19, no gain, not kept: smaller row blocks in MultiTokenMatVec for fewer than 32 tokens (about four
    blocks per thread, so the 260-row HC down gets 44 blocks instead of 17). Verify 17.3-17.5 s either way.
  - [x] HC down (260 rows, 9 row blocks of 32) at n = 2: too few work items for 12 threads. **Not worth more work (2026-12-25):** the whole mix, down and up, takes 12 ms of a step for
    two tokens and 9.3 for one, so 3 ms of about 125 is the most there is to win.
  - Interleaved plain vs MTP (3 rounds, machine in use): plain 8.6 / 8.6 / 8.1, MTP 8.5 / 8.5 / 8.6. Level; Auto stays
    off until MTP wins on a quiet machine across three prompts (B4).
- Done when: B4 decided from data.

- Tried 2026-12-19, not kept: confident depth. With one draft per step, go on to three (a 4-token verify) when the head's top
  probability is at least 0.80 after the first and second draft. 3 rounds interleaved, text identical: JSON 13.2/13.4/13.3
  -> 13.9/14.1/13.0, new code 12.8/12.8/11.8 -> 11.8/12.6/11.6. Block cost on the code prompt: 2 tokens 136 ms, 3 tokens
  176 ms, 4 tokens 196 ms; the extra drafts (about 5 ms each, many discarded) use up the gain.

## C. Long-context decode

- [x] **C2 decided 2026-12-22 (delegated by the owner): on by default**, `STINGRAY_Q4E_QSA_COMPACT=0` turns it off. Perplexity over
  32,767 tokens of one book at `-t 12`: 2.0903 off, 2.0845 on; 962 s off, 919 s on (one run each, off first; the PC was in light
  use, and builds and tests ran during the "on" run, so the speed is a rough figure in its disfavour). Earlier: no loss at 8k on
  three texts, and one 33k run gave prompt 43.5 -> 49.6 and decode 8.2 -> 8.5 tok/s. Text at long context can differ from before
  in the last bits, so the 8k and 32k md5 baselines above no longer hold. Test: `Qwen4ExpCompactAttentionTests`.
- [x] C2 (original item) Attention over the selected tokens only (about 2,050 of 33k) instead of a softmax over every cached token with
  the unselected ones at minus infinity. Changes the last bits (the vectorised sum sees fewer zeros), so a setting,
  default off: `STINGRAY_Q4E_QSA_COMPACT=1`. Measure decode at 33k and max logit difference against the default; then
  perplexity. Why: removes about 31k wasted exponentials per head, layer and token at 33k.
- Done when: decode at 33k within 10% of llama.cpp (9.0), or C2/C3 measured and recorded.

## D. Small prompt-reading pieces (each bit-identical, each its own A/B)

- [x] **Built on 2026-12-11 (`93029d03`), ticked 2026-12-25: 0.20 to 0.22 ms per token now.** D1 Router (0.24-0.49 against 0.09 ms per token): one batched F32 multiply per chunk instead of one matvec per
  token, keeping each row's dot in the same order (check that the batched F32 path computes each output exactly as
  the per-token matvec; if it cannot, drop it).
- [x] **Checked 2026-12-25: it does (`ExecuteMoeMulti` hands the whole chunk to `DenseMulti`); 0.78 ms now, so at most 0.16 to gain.** D2 Shared expert (0.9-1.0 against 0.62): check it uses the multi-token path with the chunk's full token count.
- [x] **Profiled 2026-12-25; no bit-identical lever left.** D3 HC mix (2.9 against ~2): profile which of down, inject, collapse dominates at 620 tokens.
  - 2.70 ms per token at 1,309 tokens (`STINGRAY_Q4E_PROFILE=1` prints the parts now): down and inject 1.18, up 1.00, collapse 0.27, norm 0.24. The two products are most of it.
  - Not kept: eight exponentials at a time in the collapse. 2.8 times as fast on their own, but two thirds of the values change in the last digit, for at most 1% of the prompt's time.
  - Built, off by default: `STINGRAY_CPU_PREFILL_FLOAT=1` works for Qwen4 too. The large products of a prompt (HC mix, GDN and attention projections, shared expert, PLE) leave their inputs in float; the routed experts
    and everything while writing stay as they were, and so do chunks that several conversations share. Neighbouring runs, three rounds: 219 tokens 0 to 2% faster, 926 tokens 1 to 9%, 3,710 tokens 4 and 25% (two pairs; the PC's own
    speed varied by 15% between rounds). Since the products share their work better (`TakeTurns`, later the same day), 1,309 tokens: 62.2, 56.8 and 62.4 → 66.8, 68.4 and 68.1 tokens/s in float, against 57.0 to 64.1 in int8. Perplexity on 2,048 tokens of wikitext 4.8447 against 4.8621, which is level. It changes numbers, so the default is the owner's decision; the gain is small.
  - Kept, same bits: `PackedSgemmF32.GemmQuant` cuts the tokens finer where a product has fewer pieces than threads. The mix's 260-row product takes 1.3 to 1.4 times less time at 512 tokens; the search models' shapes are unchanged.
- [x] **0.28 to 0.33 ms per token on 2026-12-25 (at 788 and 3,696 tokens; not timed at 8k).** D4 PLE (1.7 ms per token at 8k): not in llama.cpp's table; check what it does per token. Probably the disk waits removed
  in B19; still to be timed at 8k.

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
- [x] **E3 Writing on the waiting threads (2026-12-25), on by default for every text model.** A word starts and ends a few hundred short loops; on the pool of [the TensorSharp plan](../2-coverage/2026-10-02-tensorsharp-takeaways-plan.md) its 8 threads stay awake between them.
  The two earlier trials saw nothing, probably because the pool then ran 16 threads, its worst case (it now takes one per physical core at most). Used for all of Qwen4 it also slowed prompt reading from 60 to 39 tokens a second, so only the steps that write a word, a draft or a check of up to 4 drafts use it (`SimdKernels.ForWriting`).
  | Model, processor only, tokens a second (mean of 3 each way, taking turns; texts identical) | Off | On |
  |---|---|---|
  | Qwen4 Q4_K_M, drafts on (the default) | 10.7 | 11.2 (+4%) |
  | Qwen4 Q4_K_M, drafts off | 9.2 | 9.9 (+8%) |
  | SmolLM2 1.7B Q4_K_M | 19.2 | 22.1 (+15%; its runs differ: 20.5 to 23.0) |
  | Qwen2.5 0.5B Q4_K_M | 57.4 | 63.3 (+10%) |
  | Qwen3 4B Q4_K_M | 11.1 | 11.6 (+5%) |
  | Granite 4.0 H 1B Q8_0 | 21.0 | 22.1 (+5%) |
  | Qwen3 0.6B Q8_0 | 34.8 | 36.2 (+4%) |
  | OLMoE 7B Q4_K_M | 30.6 | 31.9 (+4%) |
  | Qwen3.5 0.8B Q4_K_M | 44.6 | 45.0 (nothing) |

  Prompt reading does not change. **Two models writing at the same time in one process lost 10%** in the first version, so the pool is left alone while a second one writes and for a second after: 0.99 to 1.03 times with two and three models (`SpinPoolConcurrencyBenchTests`). `STINGRAY_CPU_POOL=off` switches it off.
- [x] E1 Decode experts (26.1 ms against a bandwidth floor near 19.5) and HC mix (12.3 against about 9): both are
  read-bound kernels running below the machine's bandwidth; `kernel-bench-cs moe-decode` measured 33.5 GB/s for the
  expert pass in isolation. Logits are already at the floor (Q8_0, 515 MB, 10.7 ms).
  **Closed 2026-12-25: writing without drafts is at the memory's limit.** With the waiting threads (E3) a token takes 80.2 ms in the timed stages (12 threads, 252 tokens), and reading its
  3.1 GB takes about 80. The experts read their 739 MB in 18.5 ms (40 GB/s), the mix its 361 MB in 9.3 ms (39 GB/s), the GDN its 1,070 MB in 27.0 ms (40 GB/s). More speed can only come from
  more tokens per pass (drafts) or from a file with smaller types.
- [x] E2 GDN decode (31 ms, near memory bandwidth at about 1 GB of Q8_0 per token): compare with llama.cpp's bytes per
  token for the same tensors; if equal, there is no lever.
  **Closed 2026-12-25: no lever.** It reads the file's two matrices per layer once (1.07 GB) at 36 GB/s, as fast as the kernel alone on such matrices. Only a file with smaller types for them would be quicker, at a cost in quality.

## Not doing

- Vulkan on the iGPU: shares RAM with the CPU on this machine (CLAUDE.md rule 13).
- OpenBLAS: never (owner directive).
- More bit-identical expert-kernel micro-tweaks beyond A3/A4: the 2026-12-11 bench showed ggml's own loop order
  slower in our code (95 against 160 G/s).

## Owner decisions

- Repacked Q4_K (A5): approved to build ("do that", 2026-12-11); default stays off until the A5 gate is met and the
  owner agrees. Open: second copy or copy-on-write repack (see A5).
- Compact attention (C2): on by default since 2026-12-22 (see C2).
- **2026-12-22: the owner delegated three defaults** (decide from measurements): compact attention, the thinking limit, and the
  chat image model.
- [x] Before a default thinking limit is set: `Qwen4ExpBatchedForwardPass.PrepareDrafts` turns drafting off for any request with
  `MaxThinkingTokens` above 0. In the server's batching mode a default limit would therefore remove the draft speed-up from every
  thinking request. B9 solved this for the single-request engine only. Do the same for the batched one first.
  **Done 2026-12-22:** a block stops at the limit, the batcher then feeds the close without drafting, and drafting goes on for the
  answer. Greedy output equals plain decoding at limits of 1, 2, 9 and 10, alone and with a second request beside it
  (`ThinkingLimit_WithDrafts_ClosesWherePlainDecodingDoes`, 35B Q4_K_M). Found with it and fixed: the batcher did not count the
  first thinking token, so a limit of N let N + 1 through. Not measured: the speed gained.
- [x] Choose the default thinking limit (about 2,048 for Qwen4 only was the starting point; a request's own limit wins).
  **Done 2026-12-22:** no flat cap. A Qwen4 reply with thinking on defaults to 4,096 tokens (`c506fc15`), and the answer-room rule
  keeps 1,024 of them for the answer, so thinking gets 3,072. Measured with thinking unlimited (35B Q4_K_M, one run each, seed 7,
  temperature 1): six short questions took 1,340, 231, 165, 1,349, 355 and 89 tokens in all, thinking included, and all stopped by
  themselves. Not measured: long or hard questions, and `xhigh` (section K).

## G. Several conversations, and saving one to disk (owner request 2026-12-11)

Measured first: two agent conversations taking turns (A1, B1, A2, B2, ..., `gaps/tools/agent2.js`, 11 turns).

| Server | Time | Prompt tokens reused |
|---|---|---|
| Stingray default (single-conversation engine) | 156 s | 0 of 6,106 |
| llama-server defaults (slots, RAM prompt cache, checkpoints) | 86 s | 3,874 of 5,737 |
| Stingray `STINGRAY_MAX_BATCH=2`, before the fixes below | 100 s | 3,356 of 6,106 |
| Stingray `STINGRAY_MAX_BATCH=2 STINGRAY_PREFIX_CACHE_MB=4096`, after | **73 s** | **5,030 of 6,106** |

Times approximate (the owner used the PC during some runs); reuse counts are exact.

- [x] Save and load times at 33k. **Done 2026-12-22**, 31,860 tokens: read 684 s, saved in 5.8 s, 1.58 GB. After a restart it loads by itself and a question is answered in 3.7 s.
- [x] Four requests at once (`STINGRAY_MAX_BATCH=4`), 2026-12-22: four greedy replies of 160 tokens equal the ones made one at a time; 36.2 s against 59.5 s.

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

- [x] (settled 2026-12-19 by B4, in the done half: Auto is on) B3/B4: MTP beat plain on the short prose prompt in both pairs (10.3 vs 9.9); check a code and a tool-call prompt
  before turning Auto on for qwen4exp.
- [ ] llama-server at 33k and the 3-round Q8_K retest: stopped when the owner needed the PC; rerun on a quiet machine.

## I. Image generation next to the chat model (owner, 2026-12-11: "make sure diffusion works with it")

`POST /v1/images/generations` answered 501. `ServerImageGenerator` now runs the checkpoint at `STINGRAY_IMAGE_MODEL`
(`OpenTailStingrayServerOptions.ImageModelPath`) with the CLI's SDXL pipeline and defaults (distilled checkpoints 4 steps,
guidance off; others 20 steps, guidance 7.5), loaded on the first request, one image at a time, PNGs as `b64_json`.
Extensions: `negative_prompt`, `seed`, `steps`, `guidance_scale`. Unset: 501 as before; a missing or non-SDXL checkpoint:
501 with the reason; bad `size`/`n`/`response_format`: 400 before any load. The diffusion assembly loads only when an
image is made. Tests: `OtherEndpointParameterTests` (missing/unsupported model, bad size and count).
- [x] Other families (Z-Image, FLUX) through the same route. **Built** (found done 2026-12-22): `ServerImageGenerator` runs SDXL, Z-Image Turbo and FLUX.1. Edits are SDXL only.
- [x] **Recommended chat image model, decided 2026-12-22: SDXL-Turbo** (29 s a picture against 155 s for FLUX.1-schnell, 2026-12-12; the only family that edits). The code default stays off.
  Its painted look was our fault and is fixed (VAE scale, prompt projection, sampler). A new side by side with FLUX has not been made.

## J. Client compatibility (2026-12-11, AFK)

- [x] Live check of both against Qwen4. **Done 2026-12-22**, one run each: `reasoning_effort` none, low, medium, high and xhigh are accepted; a tool call and its result on `/v1/responses`.

## K. Left over from the features plan

The [features plan](../done/2026-12-12-qwen4-features-plan.md) is done. These are the notes it left open.

- [x] The server's default context is 8,192 tokens, small for documents. Decide a larger default with its memory cost.
  **Decided 2026-12-22 (AFK): 32,768 for Qwen4**, set in its architecture descriptor; the other families keep 8,192. Qwen4 keeps
  state only for tokens it has read (56,836 bytes a token plus 118 MB fixed), so a full conversation takes about 1.8 GB and a
  short one no more than before. 33k is the longest length measured. Reading 32k tokens takes about 15 minutes at 35 tok/s.
  - [x] Live check on the server. **Done 2026-12-22:** `/status` shows 32,768; a prompt of 10,168 tokens was answered correctly in 200 s.
- [x] **Covered since 2026-12-22 by the answer-room rule (`KeepAnswerRoom`), which does not depend on the effort; ticked 2026-12-25 from the code and its unit test, not run live at `xhigh`.** At the highest effort (`xhigh`) with no thinking limit, a 3,000-token budget can run out before the answer. Goes with the
  thinking-limit default above.
- [x] Ask Qwen4 to edit an attached picture without naming the tool. **Done 2026-12-22:** 4 of 4 requests called it, and a plain question did not. The pictures were garbled (fixed the same day),
  and Qwen4 said they had worked; the tool result now tells it that it cannot see them. That wording has not been checked live.
- [x] **Green on 2026-12-25 with the files here (94 s), and a visible skip where they are missing.** `WanSpatialCoherenceDiagnosticTest` (Tests.Diffusion, heavy) was red on 2026-12-17: the checkpoint lacks a tensor. Correct
  checkpoint or a visible skip.
- [x] **Smaller chunks for document collections (2026-12-25): 800 characters where a reranker is set, 1,200 still where none is.** 30 questions with known answers over the
  57 pages of docs/models and docs/guides, bge-m3 and bge-reranker-v2-m3 (Q8_0) on the CPU. "In 5" is how often a piece holding the answer was among the first five, which is
  what the chat model gets.

  | Piece size | Reranked: first | in 5 | in 10 | Seconds a question | Characters in five pieces | No reranker: in 5 | in 10 |
  |---|---|---|---|---|---|---|---|
  | 2,400 | 22 | 29 | 30 | 30.9 | 11,286 | 27 | 28 |
  | 1,200 (was the default) | 20 | 28 | 28 | 17.0 | 5,869 | 24 | 28 |
  | **800** | 21 | 28 | 30 | **11.2** | **3,966** | 19 | 25 |
  | 500 | 22 | 27 | 28 | not timed | 2,470 | 22 | 24 |

  - Reranked with the 20 nearest pieces plus the 20 keyword matches (the default is 50 plus 20, which takes longer at every size). The 500 row is worked out from a run with
    50 nearest (that run: 21, 28 and 30, in 15.0 s a question).
  - The larger pair, Qwen3-Embedding 0.6B and Qwen3-Reranker 0.6B (both Q8_0), on the same questions: 800 characters 18 first, 29 in five, 29 in ten, 15.3 s a question; 1,200 characters 22, 27 and 29, 23.4 s.
    Within chance of the bge pair and slower, so bge-m3 with bge-reranker-v2-m3 stays the one to take, and 800 holds for both.
  - The seconds were taken with other work on the machine at times, so read them as about right. One or two questions more or less is within chance for 30 questions.
  - Collections that exist keep their size; `chunk_chars` still chooses any other.
- Later (owner, 2026-12-25: "not sure I care that much, something for later"): let Qwen4 answer the same 30 questions from the collection, to see whether its final answers are right and
  not only whether the search finds the piece. Not run.
- Ideas, not scheduled: music, sound and video as chat tools; streaming speech recognition with turn detection; PDF, Word and
  spreadsheet documents with page citations.
