# Qwen4-35B-A3B speed: everything tried so far (handover, 2026-12-19)

Written at the owner's request for whoever works on this next, so nothing is tried twice by accident. It summarises two
plans that hold the full numbers: [2026-12-10-qwen4-cpu-performance-plan.md](2026-12-10-qwen4-cpu-performance-plan.md)
(called P1 below) and [2026-12-11-qwen4-remaining-levers-plan.md](2026-12-11-qwen4-remaining-levers-plan.md) (P2, with its
item letters). Add new results to P2 and one line here.

**Later on 2026-12-19** — [P2, B13–B16](2026-12-11-qwen4-remaining-levers-plan.md#b13b16-ryzen-7-5700g-follow-up-2026-12-19) records the local 48-position copies, greedy batching, bounded draft replay past 8,192, score-buffer reuse and new comparisons. The original handover below describes `d946ccd1`.

**2026-12-22** — work resumed. Requests in the batching engine now verify their drafts in one shared block and sampled requests draft too:
[P2, B17–B18](2026-12-11-qwen4-remaining-levers-plan.md). Two parallel requests: 13.1 -> 10.35 s (llama.cpp tuned 8.56 s). This
replaces the rejected two-step prototype described below.

## State at handover (2026-12-19, evening)

- Work is paused. Everything described as working here is committed and on `main`; no experiment is left in the code.
- **Start with item 1 or 2 of "What is left"**: item 1 is cheap and was about to be measured, item 2 is the largest gain.
- The speed numbers for the last day were taken while the owner sometimes used the PC. Re-measure your own baseline first.
- Plain answers without thinking were checked once on ten questions (logic, arithmetic, a false premise, notes with a missing
  fact, JSON extraction, C#, bug finding, SQL, an email, an explanation): all ten correct. That is a sanity check, not a quality
  benchmark.

## The setup

- Model: bartowski Qwen4-35B-A3B Q4_K_M (`qwen4exp`), `C:\_models\qwen4-bartowski\` (a junction to E: since 2026-12-19).
  40 layers (30 gated-delta-net, 10 sparse attention), 256 experts with 8 active plus 1 shared, hyper-connections, and an
  MTP draft head in the file (block 40: not a trunk layer).
- Machine: Ryzen 7 5700G (8 cores, AVX2, no AVX-512, no VNNI), 64 GB RAM, no discrete GPU. Use `-t 12`.
- Code: `src/OpenTail.Stingray.Engine/Qwen4ExpForwardPass.cs` (forward pass), `MtpDecoder.cs` (drafting),
  `ConversationBank.cs` and `InferenceEngine.cs` (reuse), `src/OpenTail.Stingray.Cpu/MultiTokenMatVec.cs` (batched kernels).

## Against llama.cpp (2026-12-19, one round)

Both servers, the same five chat requests (59 to 748 prompt tokens, up to 300 written), temperature 0, thinking off, `-t 12`,
wall time per request. llama.cpp is the local CPU build of commit 3a4d304.

| | Prose | New code | JSON | Edit | Quote | Total |
|---|---|---|---|---|---|---|
| llama.cpp, default | 32.0 s | 38.4 | 34.3 | 52.2 | 19.9 | 176.8 |
| `--spec-type draft-mtp --spec-draft-n-max 1` | 31.2 | 28.3 | 30.5 | 44.1 | 17.9 | 152.0 |
| `--spec-type ngram-simple,draft-mtp --spec-draft-n-max 1` | 26.7 | 23.2 | 24.8 | 24.6 | 20.7 | 120.0 |
| Stingray, defaults | 29.5 | 24.7 | 22.5 | 26.8 | 12.4 | 115.9 |

The same five requests through `tools/qwen4-bench/compare.ps1` an hour or two later took Stingray 129.3 s, so treat differences of
about 10% as noise: one round each is not enough to rank the last two rows.

So about level with llama.cpp at its best, and well ahead of its defaults. The three modes of llama.cpp and ours do not all write the same
text, so single columns can differ for that reason. The PC was in light use during the first llama.cpp row. llama.cpp's writing
speed on the edit was 28.8 tok/s with copies of up to 48 tokens; ours stop at 14.

## Where the time goes

Writing one token reads about 3.15 GB of weights. This machine delivers roughly 30 to 38 GB/s, so plain writing cannot go
much past 10 to 11 tok/s whatever the kernels do. Last per-token profile, in ms: GDN 28.6, routed experts 26.1 (21.6 after
E1), HC mix 12.3, logits 10.7, sparse attention 8.6, shared expert 3.9, PLE 2.6. GDN and logits are at the memory floor.
Experts (floor about 19.5) and HC mix (floor about 9) are slightly above it.

Reading a prompt is different: it is limited by arithmetic in the kernels, not by memory.

## What worked

| Change | Effect | Where |
|---|---|---|
| HC mix on the stored weights, rows split over threads | decode 6.2 -> 8.1 tok/s; also closed an accuracy gap | P1 |
| Layer-major prefill: whole chunks through batched kernels | prompt reading 7.8 -> 15.9, later 47 to 53 tok/s | P1 |
| Recurrence, attention, HC, router and expert work over tokens in parallel; pooled buffers | 620-token prompt 31 -> 47.5 | P1 |
| Exact threshold selection for the sparse attention, in parallel | 33k-token prompt 25.8 -> 45.0 tok/s | P1 |
| Parallel pool scoring in decode at long context | decode at 33k 7.3 -> 8.1 | P2 C1 |
| Quantizing each distinct input once in `MatVecMany` | experts 24 -> 21.6 ms per token | P2 E1 |
| MTP drafting made cheap: batched verify, cache-only head steps, reduced draft vocabulary, two-token row passes | 9.1-9.5 -> 11-13 tok/s | P2 B1 to B8 |
| MTP with sampling and with thinking (with or without a budget) | same gain outside greedy | P2 B5, B6, B9 |
| Copy drafting: continue from where the same text occurred in the context | editing 12.6 -> 22, quoting 13 -> 16.5 tok/s | P2 B10 |
| Blocks of 16 for long copies | editing a further 6 to 17% | P2 B11 |
| Conversation bank: several chats and shared system prompts kept ready | two alternating chats 74 -> 22 s | P2 G |
| The same shared system prompts in the batching engine | a new chat skips them; tested for correctness, not timed | P2 G |

The last five, and MTP paying off at all, are from 2026-12-19. The pattern of the whole effort: once kernels were near the memory limit, the gains came
from producing more tokens per pass and from not reading anything twice.

## What was tried and did not help

Do not repeat these without a new idea; each was measured.

| Tried | Result | Where |
|---|---|---|
| All experts' matrices in one dispatch instead of 24 per layer | no change; decode is not dispatch-bound | P1 |
| Spinning thread pool (`STINGRAY_CPU_POOL=spin`), twice | within noise, slower prompt reading | P1 |
| ggml's Q8_K activation for Q4_K (`STINGRAY_Q4E_Q4K_Q8K=1`) | no speed gain in the model, different numbers; left as a switch | P1, P2 A |
| Q8_0 kernel with 2 rows x 4 tokens sharing loads | inside the run-to-run spread; per-output arithmetic is the limit without VNNI | P1 |
| ggml's loop order (16 x 16 tiles) | slower: 95 against 160 G multiply-adds/s | P1 |
| Splitting small matrices into more token groups | unchanged | P1 |
| Shared expert gate and up in one call, decode and verify | no change | P1, P2 B2b |
| Expert scheduling by size in 16/32/64-token slices | no change at any size | P2 A4 |
| Smaller row blocks for verify blocks | no change | P2 B2b |
| Two MTP drafts per step | slower on every prompt: a 3-token verify costs 176 ms, 2 tokens 136, 4 tokens 196 | P2 B3 |
| Three drafts when the head is confident (probability 0.80 or more, twice) | JSON +3%, new code -3% | P2 B11 |
| 16-token copies after only two full acceptances | 3% slower on quoting; three is the setting | P2 B11 |
| Threads 14 or 16 instead of 12; prefill chunk 1024 instead of 512 | no change worth having | P2 F |
| Reusing the attention mask and score buffers | fewer allocations, no speed change at 4k tokens | P2 C3 |

Ruled out by the owner: OpenBLAS (never), copying expert weights to RAM a second time. Not measured as useful here: Vulkan on
the integrated GPU, which shares the same memory.

## What is left, with the gain I would expect

Expectations are estimates from the profile, not measurements.

1. **Longer copy blocks** (not measured: the runs were stopped at the handover before the first result). llama.cpp drafts up to 48
   copied tokens at once and is faster than us on the edit. To try it: raise `Qwen4ExpForwardPass.MaxBatchVerifyTokens` (16), and
   in `MtpDecoder` let the copy length go 3, 6, 14 as now and then to the new limit only after two more full acceptances in a
   row, since a missed long block is expensive. Check that the quoting prompt still takes 37 passes. Watch memory: every position
   in a block keeps a rollback copy, about 35 MB each, so 48 would need about 1.6 GB; keeping copies at some positions only and
   replaying the few tokens between would avoid that. Cost so far: 142 ms for 2 tokens, 283 for 8, about 450 for 16.
2. **Drafting in the batching engine.** `ContinuousBatchingEngine` has no MTP or copy drafting, so parallel requests decode at
   plain speed. Largest remaining gain for more than one user; also the largest job.
3. **Compact attention for long context** (`STINGRAY_Q4E_QSA_COMPACT=1`, built, off). One run at 33k: prompt 43.5 -> 49.6,
   decode 8.2 -> 8.5 tok/s; perplexity at 8k +0.09%. Needs two or three more long texts before it can be the default.
4. **Prompt reading, small pieces** (P2 D1 to D4, A2, A3): router, shared expert, HC mix, PLE, a small-batch Q4_K tile. The gap
   to llama.cpp at 620 tokens is about 10 to 13%, and these together are most of it.
5. **Repacked Q4_K expert gates** (P2 A5): parked by the owner. About a third of the expert arithmetic in prompt reading.
   Changes the numbers and needs a second copy of those weights or private pages.
6. **The draft head past 8,192 tokens**: it needs the trunk's hidden state of every prompt position, kept only up to
   `STINGRAY_Q4E_MTP_HISTORY_MAX_TOKENS`. Longer prompts decode without the head (copy drafting still works). Replaying the
   head chunk by chunk during the prefill would remove the limit without keeping the history.
7. **Plain decode**: experts and HC mix are about 5 ms per token above the memory floor together, so 5% at most.

Ideas nobody has tried: a smaller quantization of only the tensors that decode reads in full every token (GDN is Q8_0, about 1 GB
per token, and the output matrix Q8_0, 0.5 GB), which trades accuracy for speed and needs a perplexity check; and longer copy
drafts from text outside the conversation, such as the documents of a collection.

## How to measure without fooling yourself

- **Compare builds interleaved** (A, B, A, B), at least two or three rounds. The machine drifts about 10% over a day, and a busy
  PC can move one run by 15% or more. Throw away the first run after the model has been out of memory.
- **The text must not change.** Every default-on change so far is bit-identical: compare a hash of the output between builds.
  Anything that changes numbers goes behind a switch, off, with a perplexity figure beside it (Stingray 4.7136, llama.cpp
  4.7031 on the reference text, P1).
- `STINGRAY_Q4E_PROFILE=1` prints the time per stage. `STINGRAY_TRACE_MTP=1` prints every draft block and a summary: count the
  blocks, since that number does not depend on how busy the machine is.
- `tools/kernel-bench-cs` times kernels alone, on the real weights with `MT_GGUF`. A faster kernel there often changes nothing
  in the model.
- `tools/qwen4-bench/compare.ps1` sends the prompts behind the tables here to a running server, ours or llama-server, and with
  `-Conversations` the two alternating chats.
- Same prompt on both sides when comparing with llama.cpp: check the token counts first. Three false gaps came from different
  input.
- Keep prompts of different kinds: prose, new code, JSON, editing and quoting react differently to drafting.

## Traps already paid for

- The in-file MTP block must not run as a 41st trunk layer (perplexity went to 13.7).
- Recurrent state cannot be rolled back: going back needs a saved copy at exactly that position.
- A saved position taken during a prefill holds less of the draft head's cache than of the trunk's; the head replays from where
  its own cache ends.
- Qwen4's template writes two system messages, the first a one-line reasoning effort, so "the first message" is not the system
  prompt.
- Prompts past the draft head's history limit failed after reading the whole prompt, from the morning MTP became the default until
  the same evening (2026-12-19). Nothing caught it because the server's default context equals the limit. Test past 8,192 tokens.
- Deciding whether to use a draft by looking at the drawn token breaks exact sampling. Use the distribution only.
- A method that pins memory and then runs a parallel loop must not be inlined (`NoInlining`), or results go wrong at random.
- Every new `STINGRAY_*` variable must be registered in three places, or CI fails (see P2, contracts).

## Shared output projection experiment

On the Ryzen 5700G, `sequence-matvec` compared independent calls with `MultiTokenMatVec` on the
Q4_K_M checkpoint's Q8_0 tensors, using distinct synthetic inputs, 12 threads and three interleaved
rounds after warmup. All outputs matched bitwise. Median speedups for 2 / 4 / 8 sequences were
1.76 / 3.20 / 3.58 for GDN input projections, 1.28 / 1.70 / 1.85 for GDN output, and
2.05 / 3.79 / 5.17 for the vocabulary projection. The first two measurements span 30 layers;
the vocabulary projection is one matrix. Reproduce with
`dotnet run -c Release --project tools/kernel-bench-cs -- sequence-matvec <model.gguf>` and
`STINGRAY_CPU_THREADS=12`.

The batching adapter now shares the Q8_0 vocabulary projection across up to four sequences.
The trunk remains sequential. A real-model forward test compared every logit bitwise across three
positions, for two and five sequences. Three measured rounds after warmup gave the following total
times in milliseconds. Order alternated each round.

| Sequences | Independent | Shared head | Median improvement |
|---|---|---|---|
| 2 | 619.9, 616.3, 634.2 | 585.9, 579.6, 584.6 | 5.7% |
| 5 | 1654.2, 1628.4, 1582.0 | 1607.2, 1467.2, 1463.1 | 9.9% |

These are direct adapter forwards at short context, with fixed tokens and no speculative drafting.

### Shared GDN input implementation

The adapter now advances two to four independent states layer by layer, sharing GDN input
projections. Each state's convolution, recurrence, attention and PLE remain separate. The
real-weight test also attaches the MTP head and compares every logit bitwise against the
shared-output-only path over three positions. Three measured rounds after warmup, in ms
for three forwards per sequence, alternated execution order.

| Sequences | Shared output only | Shared GDN and output | Median reduction |
|---|---|---|---|
| 2 | 618.7, 599.0, 590.7 | 538.9, 562.7, 544.8 | 9.0% |
| 4 | 1060.3, 1075.6, 1070.7 | 840.4, 887.7, 926.0 | 17.1% |

### HTTP comparison with llama.cpp

Two simultaneous requests, code and prose, 64 tokens each, temperature 0, reasoning off.
Both servers used the same Q4_K_M file, 12 CPU threads and four slots. Stingray's automatic
MTP and llama.cpp speculation were disabled to exercise shared GDN decode. llama.cpp was
the CPU build at 3a4d304. Prompt counts matched at 52 and 59 tokens. Answers sometimes differed
between engines. Servers ran separately, in head-only / shared / shared / head-only order,
with two measured rounds per Stingray launch and three for llama.cpp.

| Server | Round wall times | Median | Aggregate tokens/s at median |
|---|---|---|---|
| Stingray shared output only | 14.961, 14.271, 14.764, 14.069 s | 14.518 s | 8.82 |
| Stingray shared GDN and output | 13.957, 13.378, 13.779, 13.138 s | 13.579 s | 9.43 |
| llama.cpp | 10.124, 10.021, 9.930 s | 10.021 s | 12.77 |

GDN sharing reduced median HTTP wall time by 6.5% against shared output alone. llama.cpp
completed this workload in 26.2% less time than Stingray with GDN sharing. This is a small
two-request workload and a single llama.cpp launch. Reproduce with
`tools/qwen4-bench/run-gdn-comparison.py --ab` and the paths shown by `--help`.

### Shared MoE across sequences

The same layer-by-layer adapter now uses `ExecuteMoeMulti` for independent sequences,
sharing expert weights and the shared expert projections. The real-weight test matched all
logits bitwise against the sequential MoE path for two and four sequences across three positions.
`STINGRAY_Q4E_SHARE_GDN=1` restores GDN-only sharing. The default now includes MoE sharing.

The same two-request HTTP workload above was repeated in GDN-only / GDN+MoE / GDN+MoE /
GDN-only order, with two rounds per launch. All Stingray response hashes matched across variants.

| Server | Round wall times | Median | Aggregate tokens/s at median |
|---|---|---|---|
| Stingray GDN only | 13.481, 12.899, 13.228, 12.849 s | 13.064 s | 9.80 |
| Stingray GDN + MoE | 12.359, 11.931, 12.289, 11.901 s | 12.110 s | 10.57 |
| llama.cpp | 9.979, 9.400, 9.531 s | 9.531 s | 13.43 |

MoE sharing reduced median wall time by 7.3%. llama.cpp took 21.3% less time on this workload.
Speculation remained disabled on both servers, and llama.cpp had one launch. Reproduce with
`tools/qwen4-bench/run-gdn-comparison.py --moe-ab` and the required paths.

The scheduler currently runs eligible speculative requests separately, so those requests do not
use cross-sequence sharing. Combining speculative verification across requests remains a possible
larger change. Compact attention at long context still needs the additional quality checks listed
above before considering a default change.

### Cross-request speculative verification attempt

A short-lived prototype drafted one greedy MTP token per request, batched the first trunk step,
then batched a second step only for requests whose draft matched. Copy-draft matches fell back to
the existing path. This avoided advancing rejected drafts and matched the previous Stingray
response hashes in the two-request HTTP test. It did not include sampled requests or long copy
blocks. The prototype was removed after the run showed no speed benefit.

With tuned llama.cpp speculation and Stingray automatic MTP enabled, the alternating Stingray
runs used shared-MoE mode for the reference and shared-speculation mode for the experiment.
Each launch had two 64-token rounds. Stingray output hashes matched across all variants.

| Stingray mode | Round wall times | Median |
|---|---|---|
| Existing per-request verification, first launch | 12.517, 12.509 s | 12.513 s |
| Shared speculative prototype, first launch | 13.787, 13.214 s | 13.501 s |
| Shared speculative prototype, second launch | 13.630, 13.073 s | 13.352 s |
| Existing per-request verification, second launch | 12.743, 12.181 s | 12.462 s |

The pooled medians were 12.488 s for the existing path and 13.426 s for the prototype, about
7.5% slower for the prototype. llama.cpp's separate three-round median was 8.528 s. Dmitri
reported using the PC briefly during this test, and the overlap is unknown. Treat these timings
as provisional. No speculative-sharing change is retained. A quiet-machine A/B is needed before
concluding that this approach is slower. The quiet-machine rerun below replaced that provisional
measurement. Reproduction would require rebuilding the removed prototype;
`run-gdn-comparison.py --speculative` reproduces the current non-shared baseline.

**Quiet-PC rerun, 2026-12-19.** The prototype was restored only for an opt-in A/B and the PC was
left alone during the run. Order was existing / shared / shared / existing, two 64-token rounds
per Stingray launch. Both requests' prompt and output counts and answer hashes matched across all
four Stingray variants. The runner confirmed the shared path executed.

| Stingray mode | Round wall times | Median |
|---|---|---|
| Existing, first launch | 12.550, 12.025 s | 12.288 s |
| Shared verification, first launch | 13.511, 13.162 s | 13.337 s |
| Shared verification, second launch | 13.527, 12.992 s | 13.260 s |
| Existing, second launch | 12.578, 12.194 s | 12.386 s |

The pooled median was 12.337 s existing and 13.298 s shared, a 7.8% slowdown. llama.cpp's
tuned speculative CPU server took 8.945 s in three rounds. Since the quiet rerun repeated the
slowdown and exact output parity, the experimental implementation has been removed. This
two-request, 64-token result rejects this implementation and workload. It does not rule out a
different layer-major multi-sequence verifier for longer generations.

### Speculation enabled comparison

The same two-request HTTP driver was run with Stingray automatic drafting enabled and llama.cpp
using `--spec-type ngram-simple,draft-mtp --spec-draft-n-max 1`. The servers ran separately, with
three rounds each. Both produced 128 tokens per round. Some response hashes differed between engines.

| Server | Wall times | Median | Aggregate tokens/s at median |
|---|---|---|---|
| Stingray | 12.545, 12.178, 12.276 s | 12.276 s | 10.43 |
| llama.cpp tuned | 8.404, 8.507, 8.261 s | 8.404 s | 15.23 |

llama.cpp took 31.5% less time for this short workload. This single launch per server has
limited coverage. Use `run-gdn-comparison.py --speculative` to repeat it. Eligible speculative
requests currently run individually in Stingray, so this result does not measure shared GDN/MoE
verification. That remains the main opportunity for concurrent greedy generation.

## Tests that protect this

`MtpDecoderBatchVerifyTests` (drafting rules and exact sampling), `MultiTokenMatVecTests` (kernels equal the single-token ones),
`ConversationBankTests`; with the real model: `Qwen4ExpSpeculativeLosslessTests`, `Qwen4ExpBatchVerifyTests`,
`Qwen4ExpMtpForwardTests`, `Qwen4ExpMtpThinkingEngineTests`, `Qwen4ExpConversationBankTests`, `Qwen4ExpPrefixReuseTests`, and
`Qwen4ExpColdRestartTests` in Tests.Sessions (a session saved in one process and continued in another; needs
`STINGRAY_RUN_HEAVY_TESTS=1`). The real-model ones use the Qwen 3.8
Flash Next checkpoint of the same architecture; the whole Core suite takes about 20 minutes.
