# Completed items split from 2026-12-11-qwen4-remaining-levers-plan.md (2026-12-22)

Finished items moved word for word out of [../4-performance/2026-12-11-qwen4-remaining-levers-plan.md](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## 0. Before starting

- [x] 0.1 Commit lever C1 (parallel decode scoring; measured 7.3 -> 8.1 tok/s at 33k, md5 unchanged), after the
  Qwen4 test classes pass.

- [x] 0.2 Decode re-profile (short.txt, 200 generated, 2026-12-11 late, md5 301da1b5, 9.6 tok/s), ms per token:
  GDN 28.6, routed experts 26.1 (router 2.2), HC mix 12.3, logits 10.7, QSA 8.6, shared 3.9, PLE 2.6. Bytes read
  per token: GDN Q8_0 about 1.07 GB (28 ms at 38 GB/s: at the floor), experts 8 x 18.5 MB x 40 layers = 0.74 GB
  (floor about 19.5 ms), HC 0.34 GB (about 9 ms), output 0.52 GB (10.7 ms, at the floor), QSA about 0.3 GB. About
  3.15 GB per token in all: decode is bandwidth-bound, at about 30 GB/s effective against llama.cpp's about 33. What is
  left is the experts (about 4-6 ms over their floor) and HC mix (about 3 ms): E1 below.

> from: ## A. Routed experts at small batches (prompt reading; gates MTP)

- [x] A1 result (`kernel-bench-cs mt-matvec sweep`, real mmapped blk.0 weights, 12 threads, G multiply-adds/s):
  1-4 tokens per expert are weight-read bound (4-6 ms for all 256 experts whatever the count); from 8 tokens on, Q4_K
  gate 205, Q6_K up 241-272, Q6_K down 235-266. The Q4_K x Q8KS kernel is the slow one: its activation keeps a float
  scale per 32 values (a convert and an FMA per 32 per token) where ggml's Q8_K stays integer to the 256 block; that is
  the Q8KS numerics, so bit-identical tweaks are worth a few percent of the gate only. With the real routing counts
  (layer 0, 222 experts) the three projections take 67 ms per layer per 512 tokens against 53 at an even 16.
  The prefill expert path (`MatVecGroups`) never reads `STINGRAY_Q4E_Q4K_Q8K`, so the earlier "no prefill
  difference" for Q8_K did not cover the experts; an opt-in Q8_K gate path is possible (numerics change).

- [x] A4 tried and dropped: (group, row block, 16/32/64-token slice) items run heaviest first. No change at any slice
  size (gate 24.9-25.4 ms against 25.0-25.6), so scheduling is not where the skew cost goes. Reverted.

- [ ] A1 Bench by tokens per expert (done above): `kernel-bench-cs mt-matvec` with `MT_GGUF` (real mmapped expert weights) at 1, 2,
  4, 8, 16, 32 tokens, Q4_K gate and Q6_K up/down, plus the real routing histogram of one layer. Output: a table of
  G/s per token count. Why: says whether the loss is in the kernel at small batches or around the call.

- [ ] A4 Expert scheduling: order the expert calls largest-first and split a large expert's tokens across threads, so
  the 1-136-token skew does not leave threads idle at the end of a layer. Bit-identical (per-token results do not
  depend on grouping). Why: A1's histogram shows the skew; measure idle time with the sub-timers.

- [x] Q8_K activation on the prefill experts (owner: build opt-in options with a perplexity check, 2026-12-11).
  `STINGRAY_Q4E_Q4K_Q8K=1` now also reaches `MultiTokenMatVec.MatVecGroups` (`q4kQ8k`), so prefill and decode use the
  same Q4_K numerics under the switch. Kernel bench, real weights, 256 experts: gate 254-269 against 199-202 GMAC/s at
  8-32 tokens per expert (16.9 ms at 16 tokens, llama.cpp 16.0). In the model, 620-token prompt, 7 interleaved rounds:
  no measurable gain (on 47.9-52.1, off 49.5-53.0 tok/s): the gate is about a third of expert time. Perplexity
  (`perplexity --batched`, acc-text-lf.txt -c 512): overall 5.7801 against 5.8263, second half 4.7417 against 4.7387.
  Stays off.

- [x] `perplexity --batched` for qwen4exp (`Qwen4ExpForwardPass.PrefillWithPerPositionLogits`, the chunk path's
  per-token logits): with the defaults it gives exactly the token-by-token numbers (5.8263 / 4.7387), 4x faster.

> from: ## B. MTP self-speculative decoding (decode)

- [ ] B1 Profile one MTP step: draft head time, BatchVerify time for 2 and 3 tokens against one plain step, restore
  time, MTP-cache replay. Output: ms per part. Why: decides whether B waits for A (expert cost of the verify block)
  or has its own problem (snapshot ring, head cost).

- [x] B1/B2 (2026-12-11, late): the decoder was not batching at all: `Qwen4ExpForwardPass.SupportsBatchVerify` was
  only the opt-in replay form, so MTP verified each token with a full Forward (8.2 against 9.7 tok/s plain).
  `BatchVerifyChunk` now runs the verify block through the layer-major chunk path, with every token's logits (one
  multi-token pass over the output weights) and copies of the state after each token for rollback (GDN recurrent
  states from `GdnRecurrenceChunk(statesAfter)`, conv states, PLE history and hasher, residual; QSA rows truncated).
  On by default; `STINGRAY_Q4E_CHUNK_VERIFY=0` restores the replay form. Bit-identical: `Qwen4ExpBatchVerifyTests`
  (logits equal sequential Forward, rollback exact) and `Qwen4ExpSpeculativeLosslessTests` pass; text md5 unchanged.
  Measured, short prompt, 200 tokens, --no-thinking, greedy: MTP 1 draft 9.3 tok/s against 9.4 plain (was 8.2), 70%
  accepted, identical text. 2 drafts: 47% accepted, slower (7.0). Per step: draft 29 ms (the head's own logits are
  13 of it), verify of 2 tokens 146 ms against 106 ms for one plain token.
  Profile of the 2-token chunk, ms per token: GDN mixer 21.7 (projections 14.5), routed experts 20.5, HC mix 11.0,
  QSA 6.1, shared expert 3.6. HC mix and the shared expert barely amortise over 2 tokens (decode: 14 and 4 per token).

> under: - [ ] B2b Small-chunk efficiency (target: verify of 2 tokens about 120 ms, MTP near 11 tok/s).

  - [x] HC mix: below 4 tokens the gated collapse splits each token over the rows (as decode) instead of one thread per
    token. Interleaved A/B, MTP runs: HC mix 11.9-12.2 against 12.7-13.4 ms per token, decode 8.4-8.5 against
    8.2-8.4 (machine in use: plain decode was 8.1-8.6 in that window). Text md5 unchanged.

  - [x] (2026-12-19) MTP default draft count: qwen4exp used the generic 3 drafts, which accepted 29% and made the
    adaptive probe drop MTP, so Auto/--spec-type mtp ran plain. Now 1 draft (b4743061): 78% accepted, kept.

  - [x] (2026-12-19) GDN chunk prep for a verify block (n < 4) runs on the calling thread, and its window buffer is a
    pooled chunk slot (was a fresh ~200 KB array per layer). Interleaved A/B, 3 rounds, MTP 1 draft, 200 tokens,
    --no-thinking: gdn prep 815-846 -> 362-484 ms per run, verify 16.8-18.2 -> 15.9-17.1 s, decode 8.7/9.1/9.3 ->
    9.3/9.2/9.8 tok/s. Text md5 unchanged. Per 2-token verify step now (ms): GDN 49, routed experts 44 (gate/up 24,
    down 12), HC mix 25, QSA 14, shared 8.5; a plain token: 35, 30.5, 15, 10, 5.

  - [x] (2026-12-19) Cache-only MTP head steps. The post-verify refresh (rewriting accepted positions with trunk
    hiddens) and the prompt replay (PrefillMtp) ran the whole head, FFN, output mixer and 248k-row logits included,
    for a cache entry that only the attention block writes. New `IForwardPass.MtpAdvanceCache` (default: MtpForward);
    qwen4exp stops after the attention block. `Qwen4ExpMtpForwardTests.CacheOnlyStep_LeavesTheSameHeadCacheAsTheFullStep`
    (mutation-checked). Interleaved A/B, 3 rounds: draft phase 3.3 -> 2.1 s, MTP decode 9.7/9.7/9.8 -> 11.0/10.8/10.8
    tok/s, 78% accepted, text md5 unchanged. Plain decode is 9.1-9.3 in the same session, so MTP now wins on this prompt.

  - [x] (2026-12-19) Two-token row passes in `MultiTokenMatVec.RunBlock` (Q8_0, Q4_K, Q6_K: the existing bit-identical
    2-input dots), so a 2-token verify block decodes each weight block once. `MultiTokenMatVecTests` now covers 2 and 6
    tokens (132 pass). Interleaved A/B, MTP default: prose verify 16.1/16.1 -> 15.1/15.0 s, 10.8/10.8 -> 11.4/11.4 tok/s
    (first pair of each set discarded as warm-up: 9.4 vs 10.9); code 11.9/11.8 -> 12.5/11.4 (noisy). Text unchanged.

  - [x] Shared expert at n = 2 (3.6-4.0 ms per token): three parallel dispatches per layer for 512-row matrices; fuse
    gate and up into one `MatVecGroups` call.
    Tried 2026-12-19 (gate and up in one `MatVecGroups` call, serial activation and combine below 4 tokens): shared
    stage 726/779 -> 701/742 ms per run, decode 11.5/10.8 -> 11.6/11.0 tok/s, within noise. Not kept.

- [ ] B2 BatchVerify on the layer-major chunk path (done above): run the verify block through the same batched projections and
  expert grouping as prefill (today's verify may run tokens one by one inside the block; check the code). Bit-identity:
  the chunk path is already bit-identical to token-by-token, so logits stay equal; `Qwen4ExpSpeculativeLosslessTests`
  must pass.

- [x] B3 (2026-12-19, after the fixes above) 1 draft beats 2 on every prompt, so the default stays 1. Interleaved, 2
  rounds, tok/s 1 draft vs 2: code 12.7/12.6 vs 11.4/11.6 (2 drafts: 73% accepted), JSON 11.9/12.6 vs 11.2/11.7 (74%),
  prose 11.5/11.5 vs 9.4/9.3 (the probe saw 44% and fell back to plain). Text identical throughout.

- [ ] (was B3) Draft depth: 1, 2 and 3 drafts per step, measured on three prompts (code, prose, a tool call), since
  acceptance differs by content.

- [x] B4 (2026-12-19) MTP beats plain on all three prompts, so Auto now uses it for qwen4exp (`STINGRAY_Q4E_MTP_AUTO=0`
  turns it off; registry class expert). Interleaved, 3 rounds, -t 12, 200 tokens, --no-thinking, quiet machine, text
  identical per prompt: prose (short.txt) plain 9.1/9.5/9.5, MTP 11.0/10.9/10.9 (78% accepted); code (an LRU cache class)
  plain 8.7/9.4/9.5, MTP 11.5/11.7/11.9 (94%); JSON (8 records, standing in for a tool call) plain 8.9/9.6/9.0, MTP
  11.9/11.2/11.7 (95%). Auto still needs greedy sampling, reasoning off and no history penalty.

- [ ] (was B4) If MTP beats plain on all three prompts in interleaved A/B: turn `MtpAutoEligible` on for qwen4exp by default
  and keep `STINGRAY_Q4E_MTP_AUTO=0` as the off switch (update its registry class and docs row). If not: record the
  numbers and leave it off.

- [x] B5 (2026-12-19) Sampled MTP: distribution-exact speculative sampling in `MtpDecoder` (drafts drawn from the head's
  filtered distribution q under the request's parameters, accepted with probability min(1, p/q), corrections drawn from
  the residual max(0, p - q); `Sampler.BuildFilteredDistribution` / `ResampleResidual`, as the draft-model decoder uses).
  Emitted tokens follow plain sampling exactly (not the same RNG draws). Not with history penalties or constraints.
  `MtpDecoderBatchVerifyTests.SampledMode_EmitsThePlainSamplingDistribution` (2,000 seeded runs against the analytic
  distribution, mutation-checked: replacing the residual draw by a plain draw fails it). CLI: `--spec-type mtp` now takes
  `--temp > 0` (needs `--repeat-penalty 1.0`); server Auto uses it for qwen4exp only. Measured, -t 12, 200 tokens,
  --no-thinking, temp 0.7, top-p 0.8, top-k 20, interleaved, seeds 1 and 2: prose plain 8.1 / 9.4 vs MTP 8.2 / 10.9
  tok/s (64% / 75% accepted); code plain 8.7 / 9.4 vs MTP 11.3 / 12.0 (88% / 91%).

- [x] B6 (2026-12-19) MTP with thinking on (qwen4exp, no thinking budget): the engine's MTP callback routes reasoning to
  Thinking chunks as the plain loop does (seeded from a prompt-primed `<think>`, markers consumed). A thinking budget
  needs a forced close token, so such requests stay on the plain loop. CLI: Auto and `--spec-type mtp` without
  `--no-thinking` on qwen4exp. `Qwen4ExpMtpThinkingEngineTests` (greedy: Thinking and Text equal to plain decode;
  mutation-checked by disabling the routing). Measured, thinking on, temp 0.6 / top-p 0.95 / top-k 20, 200 tokens,
  seeds 1 and 2: plain 7.8 / 9.1 vs MTP 10.2 / 10.4 tok/s (75% / 70% accepted).
  Live server check (2026-12-19, Server.Host, `/v1/chat/completions` with no sampling fields, so the model file's
  defaults temp 1 / top-k 20 / top-p 0.95 and thinking on): the engine logged MTP 95/104 drafts accepted, the reply had
  `reasoning_content` and a code answer, usage `reasoning_tokens` 62 of 199. Tests.Core after the change: 1933 total, 0
  failed.

- [x] B7 (2026-12-19) Reduced draft vocabulary: the MTP head's draft logits read the first 65,536 rows of the output
  projection instead of 248,320 (`STINGRAY_Q4E_MTP_DRAFT_VOCAB`, default 65536, 0 = off); the verify keeps the full
  vocabulary, so greedy output is unchanged and sampled output keeps its distribution. A window over the last 32 tokens
  through the head (prompt replay included) hands text with many high ids back to the full vocabulary: without it a
  Chinese prompt fell to 50% accepted and the probe dropped MTP. Draft phase about 2.1 -> 1.0 s per 200 tokens.
  Interleaved, greedy, 2 rounds: code 12.5/12.2 -> 13.1/12.9 tok/s (and 12.5/12.4 -> 13.0/13.1 in a second pair), JSON
  12.8/12.6 -> 13.3/13.3, prose 11.5/11.6 -> 11.9/11.7, Chinese 12.2/12.3 -> 12.1/11.8 (85% against 89% accepted).

- [x] B8 (2026-12-19) Long prompts and MTP: the prompt replay into the MTP head (PrefillMtp) ran one cache-only head step per
  prompt token, about 3 ms per token, so at 6,551 prompt tokens MTP decode was 4.3 tok/s against 7.6 plain (150
  generated). Now chunked (`PrefillMtpChunk`: eh_proj for every token and stream, the HC mix and the K/V/indexer-K
  projections as multi-token matvecs; the QSA mixer per token in a new cache-only mode that skips the query, the indexer
  query and the attention, also used by the per-token refresh). `ChunkedPromptReplay_LeavesTheSameHeadCacheAsPerTokenSteps`
  (bit-identical head cache, mutation-checked); `STINGRAY_Q4E_MTP_PREFILL_CHUNK=0` restores the per-token replay. At
  6,551 prompt tokens, 150 generated: MTP 4.3 -> 6.9 -> 7.7 tok/s (chunking, then the cache-only mixer) against 8.4 plain.
  The replay still costs about 0.75 ms per prompt token (compute-bound, about two layers of prefill), so with a long
  prompt and a short answer plain decode stays ahead; break-even at this length is about 200 generated tokens. A
  two-turn server chat with MTP on reused the first turn (`cached_tokens` 30) and answered correctly.

- [x] B9 (2026-12-19) MTP with a thinking budget (qwen4exp; the prompt opens the thinking block, as the chat template
  does): phase 1 decodes at most the budget with the close marker as an extra stop (`MtpDecoder.StopToken`,
  `NextPosition`), then the engine feeds the close marker (trunk forward and the head's cache entry) and phase 2 decodes
  the answer. This covers Anthropic-style requests with `thinking.budget_tokens`, which stayed on the plain loop before.
  `Qwen4ExpMtpThinkingEngineTests.GreedyMtp_WithThinkingBudget_ClosesWhereThePlainLoopDoes` (budget 10: Thinking and
  Text equal to plain decode, answer "391"; mutation-checked by skipping the forced close).

- [x] B10 (2026-12-19) Copy drafting: when the last 4 to 8 tokens also occur earlier in the context (prompt or reply), the
  tokens that followed them there extend the head's draft, up to the verify limit of 8 tokens. Used only when the copied
  text starts with the head's own draft; the length tried grows while copies are accepted and shrinks when they are not.
  Works in sampled mode too (a copied token has a point-mass proposal, so the distribution stays exact) and after the probe
  has switched the head off. `MtpDecoder.EnableCopyDrafts`; `STINGRAY_Q4E_MTP_COPY=0` turns it off.
  Interleaved, 2 rounds, greedy, -t 12, --no-thinking, text identical in every pair, tok/s off -> on: return a C# class with
  one method renamed 12.6/12.7 -> 22.1/22.0 (213 of 213 copied tokens accepted); quote the dated sentences of a note
  12.9/13.2 -> 16.6/16.4 (65 of 90); prose 11.7/11.5 -> 11.8/11.7; new code 12.3/13.2 -> 13.1/13.1.
  Verify cost: 142 ms for a 2-token block, 283 ms for an (almost always) 8-token block.

- [x] B11 (2026-12-19) Verify limit 8 -> 16 tokens for long copies: after three full acceptances in a row at 6 copied tokens,
  a step tries 14. The code edit: 43 -> 27 passes, 19.5/20.1 -> 22.8/21.4 tok/s; the quoting prompt takes exactly the same
  37 passes as before. Private memory peak 1.70 -> 1.97 GB on the long copy (rollback copies per position), unchanged on the
  other. With a trigger of two acceptances the quoting prompt lost about 3% (3 rounds), so three.

- [x] B12 (2026-12-19) Prompts longer than the head's hidden history (8,192 tokens by default) failed with "PrefillMtp ... was not
  recorded" after the whole prompt had been read, since Auto uses the head. Now the decoder runs without the head there, and when a
  reply grows past the limit, with copy drafting still on (`IForwardPass.MtpHistoryLimit`, `MtpDecoder.DecodeWithoutHead`).

### B13–B16. Ryzen 7 5700G follow-up, 2026-12-19

Local work based on `d946ccd1`. Both that commit and the long-prompt fix `b66d10d3` passed upstream CI before
the experiment. These numbers use the 35B bartowski Q4_K_M itself, .NET 10 Release, CPU, 12 threads, temperature
zero, thinking off. Each server starts fresh and gets a 60-token warm-up. One server at a time. The comparison
requests use `[run 1]` each time to keep the input fixed across processes.

**B13. Longer copies.** A successful sequence grows from 3 copied tokens to 6, then 14 after three successes,
then up to 46 after another two. The pending token and the head proposal make a 48-position block. At most
16 recurrent checkpoints are shared across requests. Save every second or third position for wider blocks and
replay at most two accepted tokens without projecting logits when a rollback falls between checkpoints.

| Single request | Original | Longer copies | Verification passes | Answer SHA-256 prefix |
|---|---|---|---|---|
| Edit, 748 in / 300 out | 27.5, 26.4 s | 25.0, 25.0, 25.6 s | 44 → 35 | `cfc07c31` |
| Quote, 235 in / 139 out | 11.7, 11.8 s | 11.6, 11.5, 11.8 s | 37 → 37 | `82cb162a` |

Order after warm-up and comparison runs was B, A, B, A, B. A 31.7 s baseline edit overlapped a build and
was excluded. The edit accepted all 235 copied tokens against 217 originally. Verification alone took
9.87–10.08 s against 11.23–11.45 s. All four full 48-position blocks succeeded. The quote still accepted
65/90 copied tokens. A long interrupted copy can lose time and a wide block can delay streaming of the next token.

**B14. Continuous batching.** The adapter still visits the sequences in turn. It now verifies one block per
eligible request on each scheduler iteration. Each sequence has its own draft cache, vocabulary window and last
hidden row. The scheduler emits accepted tokens through the ordinary text/thinking path and holds one next token
pending. Stop tokens and rejected drafts never enter the output. Plain requests can run in the same batch.
The fast path targets unconstrained greedy generation with one head proposal. Sampling, history penalties,
logit biases, forced thinking budgets, choices, grammar, retained sessions and per-token reservations stay plain.
A cached prefix missing the required head state also stays plain. Existing MTP and batch-verify opt-outs apply.

The concurrent edit and quote took 63.857 and 64.485 s on the original two-slot server, 36.761 and 36.911 s
after adding speculative blocks, and 37.636 s after separating the draft vocabulary windows and bounding replay.
Both responses matched on the full SHA-256, prompt count, completion count and finish reason. No prompt cache
hits. These times cover both requests including prefill. The combined output is 439 tokens. The experiment
measures elapsed time until both finish, not latency to the first streamed token.

**B15. Bounded head replay.** For long prompts the trunk now feeds the draft head chunk by chunk with one
previous hidden row carried across the boundary. Saved conversations and snapshots carry the window offset.
The batch adapter does this on every eligible prefill. The single-request engine uses it when the prompt would
put the head past the history limit. Missing prefix history still falls back safely. A generation that runs out
of recorded history can still finish without the head. For Auto, the new replay paths avoid paying for cold
head replay when the output ceiling is less than one token per 32 uncached input tokens (the B8 break-even
estimate). An explicit MTP request bypasses that heuristic. The output ceiling can overestimate actual length.

With a 12,288-token context, `compare.ps1 -LongPrompt` sent 8,355 tokens and got 300 back, hash `ee0902e7`
on both builds. The streaming build ran first in 198.65 s and accepted 150/187 drafts, 13 of them copies.
The original took 204.18 s and accepted 31/88, all copies. This demonstrates head use past 8,192.
One pair with a 2.7% wall-time difference is insufficient to claim a reliable end-to-end speedup.

**B16. Greedy score reduction.** Reuse one packed score buffer and reduce each row with the same greedy
selector. The full distributions remain available to sampling and soft acceptance. On a warmed 48-token block,
the calling thread allocated 133,838,200 bytes with full rows and 38,472,024 with greedy reduction. That is
about 91 MiB less allocation per block, excluding worker allocations. The largest packed buffer stays resident.
All 48 token IDs and winning scores matched. No separate wall-time gain is attributed to this change.

#### Final comparison and next experiments

The final local build passed 56 focused fast tests and 10 Core tests including the three real 35B
`Qwen4ExpDraftWindowTests`. The full Core suite was not rerun. Both benchmarks used the same prompts.
The llama.cpp CPU build was 3a4d304 with `--spec-type ngram-simple,draft-mtp --spec-draft-n-max 1`.
Use `tools/qwen4-bench/compare.ps1` with one slot or `parallel.ps1` with two slots, 8,192 context per slot.

| Wall seconds | Stingray final | llama.cpp tuned |
|---|---:|---:|
| Code | 23.0 | 23.7 |
| Edit | 25.1 | 24.0 |
| Quote | 11.7 | 19.8 |
| JSON | 21.0 | 23.7 |
| Prose | 24.9 | 24.9 |
| Sequential total | 105.7 | 116.1 |
| Concurrent edit + quote | 37.846 | 42.777 |

Stingray matched all five original answer hashes. Across engines only the sequential edit and quote
matched. The concurrent quote matched, with llama.cpp reporting 140 output tokens against 139 and 13
cached input tokens against zero. The concurrent edits differed. The earlier tuned llama.cpp total
was 114.4 s. Most of the final gap came from quotation. One final pair cannot establish a general lead.

Next, compare shared weight reads across two active sequences against the current per-request blocks
on new code and prose. Measure first-token latency, longest streaming gap and group throughput.
Then compare sampled batching against plain sampling on fixed prompts, checking distributions and
acceptance. For long prompts vary answer lengths across the estimated replay break-even and compare
cold versus resumed requests. Keep compact attention opt-in until several long texts have quality checks.

> from: #### Final comparison and next experiments

### B17–B18. Drafting for sampled requests, and one verify block for several requests (plan, 2026-12-22)

Owner, 2026-12-22: finish everything left on Qwen4, parallel speed included.

- [x] **B17. Sampled requests draft in the batching engine.** `MtpDecoder` runs one sampled verify block per scheduler turn with
  the rule of the single-request path (accept with min(1, p/q), otherwise draw from the residual). Every other exclusion of B14 stays.
  Check: distribution test on the fake pass, mutation-checked; then a timed pair on the real model.
- [x] **B18. One verify block for several requests.** Why: the 2026-12-19 prototype ran two shared one-token steps, so every layer's
  weights were still read twice. The measured cost of a block is about 136 to 142 ms for 2 tokens and 196 ms for 4 (B3), so two
  requests of 2 tokens should cost about 196 ms in one block against about 280 ms in two. That is an expectation, not a result.
  - [x] `PrefillChunkLayerMajor` takes segments (sequence state, first position, token range, rollback copies). HC mixes, input
    and output projections, experts and the output matrix run over all tokens. PLE, the GDN convolution and recurrence, QSA and the
    MTP history run per segment. One segment must behave exactly as today.
  - [x] Rollback copies, block start and block tokens are held per segment, since each request rolls back by itself.
  - [x] `MtpDecoder.DecodeBatched` is split into "draft" and "commit" around the verify, used by the single and the shared path, so
    there is one acceptance rule.
  - [x] The scheduler drafts for each request, verifies all blocks together, then commits each. A request without drafts takes part
    with one token. Cap the total tokens per block at `MaxBatchVerifyTokens`; a long copy block runs alone.
  - [x] Prompts that arrive together (`PrefillPackedMulti`) use the same segments.
  - Contracts: `IBatchedForwardPass` results per sequence stay bit-identical to running it alone; a cancelled or failing request
    must not disturb the others; no state may be left bound to `_seq` or the draft window after an exception.
  - Check: bitwise logits against the separate path for 2 to 4 requests with unequal block lengths and partial rejections; equal
    answer hashes; then `run-gdn-comparison.py --speculative`, old and new builds interleaved, against tuned llama.cpp
    (2026-12-19: 12.3 s against 8.4 s). Kept only if it is faster.

**Result, 2026-12-22.** Two simultaneous requests (52 and 59 prompt tokens, 64 written each), `run-gdn-comparison.py --speculative
--blocks-ab`, Ryzen 7 5700G, 12 threads. Order: separate, blocks, blocks, separate, llama.cpp. All Stingray answers have the same hash.

| Server | Round wall times | Median |
|---|---|---|
| One block per request, first launch (not counted: model still loading from disk) | 24.676, 14.018 s | |
| Shared block, two launches | 10.410, 10.107, 10.568, 10.283 s | 10.35 s |
| One block per request, second launch | 13.392, 12.720 s | 13.06 s |
| llama.cpp, tuned speculation | 8.563, 8.714, 8.521 s | 8.56 s |

So about 21% less time than before on the one clean old-form launch, and about 21% more than llama.cpp (2026-12-19: 46% more).
On by default; `STINGRAY_Q4E_SHARE_GDN=2` gives the form before it. Sampled requests (temperature 0.7, fixed seeds,
`sampled-parallel.py`): 11.49 and 10.61 s with drafting, 11.79 and 11.96 s without, one launch each; with drafting, the texts are the same
alone and in parallel. Blocks of up to 24 tokens are shared; a longer copy runs by itself.

Tests: `Qwen4ExpSharedBlockTests` (greedy with long copies, sampled with rollbacks, and plain requests together: tokens, prefill logits
and the logits after 14 steps are bit-identical to each alone), 23 existing batching, rollback and prefix tests, and
`MtpDecoderBatchVerifyTests` (the sampled distribution test fails when the residual draw is replaced by a fresh one).

Not measured: three or four requests over HTTP, long contexts, first-token latency.

- [x] **B19. Where the rest of the parallel time went (2026-12-22).** A probe of two requests: a step took 211 to 236 ms, of which
  drafting was 18 ms, so sharing the drafting would gain little. PLE took 17.6 ms a step on new text and about 2.7 ms on text already read:
  its table (13.1 GiB, memory-mapped, 16 scattered rows per token) was read from disk one row at a time.
  - All rows of a block are now requested in one `PrefetchVirtualMemory` call (`posix_madvise` on Linux, not run here). Random cold
    rows on this machine: 64 rows 1.3 ms, against 25.9 one at a time and 8.4 from 12 threads; 1,136 rows 13, against 443 and 128 ms.
  - Small blocks split the HC collapse over all tokens' rows, and GDN prep over tokens when the requests together have four or more.
    Three interleaved pairs: HC mix 1,407 against 1,549 ms, GDN prep 275 against 359 ms per run of about 12 s. Same output hash.

| Two requests, 200 tokens each, `--speculative --tokens 200 --rounds 2` | Round wall times | Median |
|---|---|---|
| Stingray before | 27.678, 26.909, 25.947, 25.887 s | 26.43 s |
| llama.cpp tuned, same session | 22.323, 23.025, 22.013, 22.361 s | 22.34 s |
| Stingray after | 27.159, 24.543, 23.669, 23.393 s | 24.11 s |
| llama.cpp tuned, same session | 22.594, 23.023, 22.289, 22.635 s | 22.61 s |

About 18% behind before, about 7% after. Stingray's answer hashes are the same before and after. The before and after builds ran in
separate sessions, and a file search overlapped part of the later one.

> from: ## C. Long-context decode

- [x] C1 Decode pool scoring split across threads above 2,048 pools (`BuildQsaSelection(parallelScores)`).
  33k: 7.3 -> 8.1 tok/s, md5 unchanged. 8k: no change (8.5).

- [x] C2 built (owner: opt-in with a perplexity check): `STINGRAY_Q4E_QSA_COMPACT=1` (experimental), decode and the
  chunk path (keys and values read once per KV group). 33k prompt, one run each: prefill 43.5 -> 49.6 tok/s, decode
  8.2 -> 8.5; text differs. Perplexity at 8k (hay-8k.txt -c 8192 --batched): 4.5428 against 4.5386 (+0.09%). Stays
  off; before any default change, check two or three more long texts.
  **Checked, 2026-12-20 and 2026-12-22** (8,191 scored tokens each, `tools/qwen4-bench/compact-ppl-ab.ps1`), mean NLL off / on:
  Pride and Prejudice 2.137378 / 2.137371, Frankenstein 0.443263 / 0.443293, Moby-Dick 0.788892 / 0.786442. No loss on these
  texts. Times moved both ways at 8k (211 to 270 s, noise). **Owner decision open:** turn it on by default. Not checked: quality past 8k.

- [x] C3 (2026-12-19) The selection mask is a reused buffer (decode) or a pooled one (chunk path), and decode's attention
  score buffer grows with slack: it was an exact fit, so every decoded token allocated heads x tokens floats again.
  Fewer allocations, no speed gain: 4,239-token prompt, 120 tokens, interleaved, plain: before 8.6/8.7, after 8.7/8.6 tok/s;
  prefill 46.2/46.9 against 46.6/46.7. MTP, one pair: 8.0 against 8.5. Text identical in all seven runs. Not measured at 33k.

> from: ## E. Decode internals (each bit-identical)

- [x] E1 part (2026-12-19): `MatVecMany` quantized the decode step's shared expert input once per matrix (8 gates and 8 ups
  read the same vector, so 16 quantizations per layer). It now quantizes each distinct input once and copies the bytes.
  Plain decode, interleaved: experts 24.4/23.8 -> 21.6/21.7 ms per token, prose 9.4/9.5 -> 9.8/9.7 tok/s, code 9.3 -> 9.4
  (and 8.7 -> 9.8, first pair warm-up). Text md5 unchanged; `MatVecMany` shared-input cases added (mutation-checked).

> from: ## F. Settings sweep (minutes)

- [x] F1 Threads, interleaved, 141-token prompt + 64 generated: 12 -> 38.9/43.2 prompt, 9.6/9.8 decode; 14 -> 45.4/44.9,
  9.7/9.8; 16 -> 45.8/44.3, 9.7/9.7. A few percent on prompt reading at 14-16, none on decode, within this machine's
  drift: default unchanged.

- [x] F2 Prefill chunk on the 620-token prompt, 3 interleaved rounds: 512 -> 52.3/52.9/52.4, 1024 -> 53.2/52.8/53.0
  tok/s. Equal: default 512 unchanged. (The 620-token prompt is now about 52.5 tok/s, up from 47.5, from the QSA
  selection fix.)

> from: ## G. Several conversations, and saving one to disk (owner request 2026-12-11)

- [x] qwen4exp could not run under continuous batching from the server: `RuntimeInstance` never wrapped it in
  `Qwen4ExpBatchedForwardPass` (load failed: "does not implement IBatchedForwardPass"). Wrapped now.

- [x] `STINGRAY_PREFIX_CACHE_MB` was dead: it reached only the status page, the engine always used 256 MiB (two
  qwen4exp entries of about 100 MB each). Plumbed through `ExecutionRequest.PrefixCacheMb` and `BatchingPlan`.

- [x] A request that started from a retained prefix never retained its own longer one, so a conversation stayed at its
  first prompt. Allowed for exact deep-copy adapters (qwen4exp); paged adapters unchanged.

- [x] Finished sequences are kept in the prefix cache keyed by exactly the tokens they ran (prompt and reply), so the
  next agent turn resumes after the reply. The lookup takes the longest match. A request whose history hint does not
  match its prompt falls back to the whole prompt for exact adapters (it used to skip the cache).
  Test: `Qwen4ExpPrefixReuseTests.NextTurn_RepeatingTheReply_ResumesAfterIt_AndMatchesColdRun`.

- [x] Save and load a qwen4exp sequence state (`Qwen4ExpSequenceState.Export/Import`, `IPersistableSequenceKvCache` on
  the batched cache): every float exact, sizes checked, bad bytes leave the state reset. Test:
  `Qwen4ExpStatePersistenceTests` (continuation bit-identical after restore, re-export byte-identical).

- [x] Prefix cache size: `PrefixCacheMb` is now unset by default and resolved automatically: min(4 GiB, 8% of RAM)
  for qwen4exp (about 40 conversations' states at 100 MB each on this 64 GB machine), 256 MiB for other models. An
  explicit `STINGRAY_PREFIX_CACHE_MB` still wins. (Decision made under the owner rule "owner decisions become settings
  with my default", 2026-12-11; the owner can change the default.)

- [x] Entries per turn: once a turn's finished state is kept, its prompt-boundary entry moves to the eviction end (kept
  for a retry of the same prompt, dropped first under memory pressure) instead of being deleted.

- [x] (2026-12-19) Several conversations in the default single-request engine, and a shared system prompt on first turns.
  `ConversationBank` keeps saved positions of any number of conversations (the end of the history and the end of the reply of
  each, plus the system part of a prompt and any start it has in common with a conversation already held), least recently
  used first out, within `STINGRAY_PREFIX_CACHE_MB` (default min(4 GiB, 8% of RAM), as the batching engine; 0 turns it off).
  Saved positions of one conversation share their attention rows. Before, this engine held one conversation only, so two
  that took turns re-read everything; only the batching engine held several, and it has no MTP decoding.
  Server, Qwen4-35B-A3B, two conversations with a 553-token system prompt taking turns, 3 turns each, MTP on, warmed up:
  74.2 s before, 22.1 and 22.7 s after; 0 and 2,987 of 3,653 prompt tokens reused. The second conversation's first turn
  12.0 -> 2.8 s, later turns 12.4-12.7 -> 1.5-2.1 s. The six answers are the same. Private memory 1.77 -> 2.4 GB.
  Tests: `ConversationBankTests`; `Qwen4ExpConversationBankTests` (real trunk and head: alternating conversations give
  the same replies as cold runs).
  Two faults of the MTP path fixed with it: it did not keep the end of a reply (the plain path does), so since MTP became
  the default an agent's next turn read that reply again; and after resuming, the head replayed the prompt from the trunk's
  position instead of where its own cache ended (drafting only, never the output).

- [x] (2026-12-19) The same shared starts in the batching engine (`ContinuousBatchingEngine.FindSharedStarts`): a new conversation starts after the system
  part it shares. `Qwen4ExpPrefixReuseTests.AnotherConversation_StartsAfterTheSharedSystemPrompt_AndMatchesColdRun` (real model).

- [x] Cold sessions end to end for qwen4exp, by hand (2026-12-11): server with `EnableSessions` and a
  `SessionStorageDirectory`; turn 1 appends an 8,189-token document (168 s) and the turn is saved automatically (436 MB
  on disk); the server process is stopped and a new one started; turn 2 on the same session restores from disk and runs
  in 9.5 s, processing only its 13 new tokens. Its text equals, word for word, turn 2 of a reference session that ran
  both turns without a restart (7.7 s in process, so about 2 s for the restore, against about 170 s to re-read).
  Driver: `gaps/tools/sess.js`.

- [x] (2026-12-19) An automated cross-process test for qwen4exp (`Qwen4ExpColdRestartTests`, Tests.Sessions, 32 s), like the dense lane's
  `HotSessionGreedyReplayTests.ColdSession_RealModel_CrossProcessRestore_MatchesFullGreedyReplay`.

> from: ## I. Image generation next to the chat model (owner, 2026-12-11: "make sure diffusion works with it")

- [x] Live, 2026-12-12: one server with Qwen4 as the chat model and `STINGRAY_IMAGE_MODEL` = SDXL-Turbo. Qwen4 wrote an
  image prompt (6.5 s, thinking off), the same server drew it at 256x256 in 32.1 s (first request, model load
  included); the picture matches the prompt (cabin, snowy pines, violet dusk). The first try failed: the host's
  dependency manifest did not list the diffusion assembly (the server references it privately); the host now
  references it directly.

> from: ## J. Client compatibility (2026-12-11, AFK)

- [x] `reasoning_effort` values the template does not accept: Qwen4's template raises on anything but xhigh, high,
  low and off, so clients sending "medium" (OpenAI's default), "minimal" or "none" failed every request. The renderer
  probes the accepted set per template and maps other values to the nearest (none/minimal to off, medium to high).
  `ReasoningEffortNormalizationTests`.

- [x] Function tools on `/v1/responses` (OpenAI's Responses API, used by the Agents SDK and newer clients): it refused
  tools. `ResponsesTools` turns input items (messages, function_call, function_call_output) into the chat messages the
  server renders and returns calls as `function_call` items (typed arguments, validated, 422 on an invalid call);
  `tool_choice` auto/none; `reasoning.effort` mapped as above. Streaming sends each finished item's events at the end.
  `ResponsesToolsTests`; the protocol corpus row now refuses a non-function tool.

---

## Appended 2026-12-29 (from 2026-12-11-qwen4-remaining-levers-plan.md)

> from: A. Routed experts at small batches (prompt reading; gates MTP)

- [x] **Done 2026-12-25; what was left outside the kernels is gone.** At 1,309 tokens the experts took 6.2 ms per token: gate and up 3.6, down 1.65, copying inputs together 0.13, copying results back 0.21.
  - Each token's input was copied and rounded once for every expert that reads it: eight experts, gate and up. `MultiTokenMatVec.MatVecPicked` rounds each token once and lets the experts pick theirs from there;
    the results stay where the experts wrote them until they are added up. The same bits.
  - Experts 6.2 → 5.0 ms per token. Three warm pairs of neighbouring runs: 52.7 → 57.0, 52.4 → 55.7, 60.5 → 63.7 tokens/s; the process's own memory 1,015 to 1,039 → 919 to 924 MB; the same answer.
  - Products cut into few pieces (up to 8 per thread) hand them out in turn now (`SimdKernels.KernelPieces`): at 512 tokens the mix's 260-row product takes 16 and 12% less time in two runs, a 2,048-row one 3 and 16%, the same bits.
    That is 1 to 2% of a prompt, too little to see in whole runs, which vary by 8%. Not for the experts: their thousands of pieces took 36% longer that way.
  - A2 (original item) In-model split: the existing sub-timers (`.. ex gate/up`, `.. ex down`, gather, scatter, combine) at 620 and
  8k tokens against the A1 kernel time for the same counts. Why: the 2026-12-11 notes found about 25 ms per layer
  per 512 tokens outside the kernels before the buffer reuse; check what is left.

> from: B. MTP self-speculative decoding (decode)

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

> from: C. Long-context decode

- [x] **C2 decided 2026-12-22 (delegated by the owner): on by default**, `STINGRAY_Q4E_QSA_COMPACT=0` turns it off. Perplexity over
  32,767 tokens of one book at `-t 12`: 2.0903 off, 2.0845 on; 962 s off, 919 s on (one run each, off first; the PC was in light
  use, and builds and tests ran during the "on" run, so the speed is a rough figure in its disfavour). Earlier: no loss at 8k on
  three texts, and one 33k run gave prompt 43.5 -> 49.6 and decode 8.2 -> 8.5 tok/s. Text at long context can differ from before
  in the last bits, so the 8k and 32k md5 baselines above no longer hold. Test: `Qwen4ExpCompactAttentionTests`.
- [x] C2 (original item) Attention over the selected tokens only (about 2,050 of 33k) instead of a softmax over every cached token with
  the unselected ones at minus infinity. Changes the last bits (the vectorised sum sees fewer zeros), so a setting,
  default off: `STINGRAY_Q4E_QSA_COMPACT=1`. Measure decode at 33k and max logit difference against the default; then
  perplexity. Why: removes about 31k wasted exponentials per head, layer and token at 33k.

> from: D. Small prompt-reading pieces (each bit-identical, each its own A/B)

- [x] **Built on 2026-12-11 (`93029d03`), ticked 2026-12-25: 0.20 to 0.22 ms per token now.** D1 Router (0.24-0.49 against 0.09 ms per token): one batched F32 multiply per chunk instead of one matvec per
  token, keeping each row's dot in the same order (check that the batched F32 path computes each output exactly as
  the per-token matvec; if it cannot, drop it).
- [x] **Checked 2026-12-25: it does (`ExecuteMoeMulti` hands the whole chunk to `DenseMulti`); 0.78 ms now, so at most 0.16 to gain.** D2 Shared expert (0.9-1.0 against 0.62): check it uses the multi-token path with the chunk's full token count.
- [x] **Profiled 2026-12-25; no bit-identical lever left.** D3 HC mix (2.9 against ~2): profile which of down, inject, collapse dominates at 620 tokens.
  - 2.70 ms per token at 1,309 tokens (`STINGRAY_Q4E_PROFILE=1` prints the parts now): down and inject 1.18, up 1.00, collapse 0.27, norm 0.24. The two products are most of it.
  - Not kept: eight exponentials at a time in the collapse. 2.8 times as fast on their own, but two thirds of the values change in the last digit, for at most 1% of the prompt's time.

> from: D. Small prompt-reading pieces (each bit-identical, each its own A/B)

  - Kept, same bits: `PackedSgemmF32.GemmQuant` cuts the tokens finer where a product has fewer pieces than threads. The mix's 260-row product takes 1.3 to 1.4 times less time at 512 tokens; the search models' shapes are unchanged.

> from: D. Small prompt-reading pieces (each bit-identical, each its own A/B)

- [x] **0.28 to 0.33 ms per token on 2026-12-25 (at 788 and 3,696 tokens; not timed at 8k).** D4 PLE (1.7 ms per token at 8k): not in llama.cpp's table; check what it does per token. Probably the disk waits removed
  in B19; still to be timed at 8k.

> from: E. Decode internals (each bit-identical)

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

> from: E. Decode internals (each bit-identical)

- [x] E1 Decode experts (26.1 ms against a bandwidth floor near 19.5) and HC mix (12.3 against about 9): both are
  read-bound kernels running below the machine's bandwidth; `kernel-bench-cs moe-decode` measured 33.5 GB/s for the
  expert pass in isolation. Logits are already at the floor (Q8_0, 515 MB, 10.7 ms).
  **Closed 2026-12-25: writing without drafts is at the memory's limit.** With the waiting threads (E3) a token takes 80.2 ms in the timed stages (12 threads, 252 tokens), and reading its
  3.1 GB takes about 80. The experts read their 739 MB in 18.5 ms (40 GB/s), the mix its 361 MB in 9.3 ms (39 GB/s), the GDN its 1,070 MB in 27.0 ms (40 GB/s). More speed can only come from
  more tokens per pass (drafts) or from a file with smaller types.

> from: E. Decode internals (each bit-identical)

- [x] E2 GDN decode (31 ms, near memory bandwidth at about 1 GB of Q8_0 per token): compare with llama.cpp's bytes per
  token for the same tensors; if equal, there is no lever.
  **Closed 2026-12-25: no lever.** It reads the file's two matrices per layer once (1.07 GB) at 36 GB/s, as fast as the kernel alone on such matrices. Only a file with smaller types for them would be quicker, at a cost in quality.

> from: Owner decisions

- [x] Before a default thinking limit is set: `Qwen4ExpBatchedForwardPass.PrepareDrafts` turns drafting off for any request with
  `MaxThinkingTokens` above 0. In the server's batching mode a default limit would therefore remove the draft speed-up from every
  thinking request. B9 solved this for the single-request engine only. Do the same for the batched one first.
  **Done 2026-12-22:** a block stops at the limit, the batcher then feeds the close without drafting, and drafting goes on for the
  answer. Greedy output equals plain decoding at limits of 1, 2, 9 and 10, alone and with a second request beside it
  (`ThinkingLimit_WithDrafts_ClosesWherePlainDecodingDoes`, 35B Q4_K_M). Found with it and fixed: the batcher did not count the
  first thinking token, so a limit of N let N + 1 through. Not measured: the speed gained.

> from: Owner decisions

- [x] Choose the default thinking limit (about 2,048 for Qwen4 only was the starting point; a request's own limit wins).
  **Done 2026-12-22:** no flat cap. A Qwen4 reply with thinking on defaults to 4,096 tokens (`c506fc15`), and the answer-room rule
  keeps 1,024 of them for the answer, so thinking gets 3,072. Measured with thinking unlimited (35B Q4_K_M, one run each, seed 7,
  temperature 1): six short questions took 1,340, 231, 165, 1,349, 355 and 89 tokens in all, thinking included, and all stopped by
  themselves. Not measured: long or hard questions, and `xhigh` (section K).

> from: G. Several conversations, and saving one to disk (owner request 2026-12-11)

- [x] Save and load times at 33k. **Done 2026-12-22**, 31,860 tokens: read 684 s, saved in 5.8 s, 1.58 GB. After a restart it loads by itself and a question is answered in 3.7 s.
- [x] Four requests at once (`STINGRAY_MAX_BATCH=4`), 2026-12-22: four greedy replies of 160 tokens equal the ones made one at a time; 36.2 s against 59.5 s.

> from: H. Final comparison (2026-12-11, quiet machine, one session)

- [x] (settled 2026-12-19 by B4, in the done half: Auto is on) B3/B4: MTP beat plain on the short prose prompt in both pairs (10.3 vs 9.9); check a code and a tool-call prompt
  before turning Auto on for qwen4exp.

> from: I. Image generation next to the chat model (owner, 2026-12-11: "make sure diffusion works with it")

- [x] Other families (Z-Image, FLUX) through the same route. **Built** (found done 2026-12-22): `ServerImageGenerator` runs SDXL, Z-Image Turbo and FLUX.1. Edits are SDXL only.
- [x] **Recommended chat image model, decided 2026-12-22: SDXL-Turbo** (29 s a picture against 155 s for FLUX.1-schnell, 2026-12-12; the only family that edits). The code default stays off.
  Its painted look was our fault and is fixed (VAE scale, prompt projection, sampler). A new side by side with FLUX has not been made.

> from: J. Client compatibility (2026-12-11, AFK)

- [x] Live check of both against Qwen4. **Done 2026-12-22**, one run each: `reasoning_effort` none, low, medium, high and xhigh are accepted; a tool call and its result on `/v1/responses`.

> from: K. Left over from the features plan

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
