# Completed items split from 2026-12-19-qwen4-speed-handover.md (2026-12-22)

Finished items moved word for word out of [../4-performance/2026-12-19-qwen4-speed-handover.md](../4-performance/2026-12-19-qwen4-speed-handover.md). Open items stay there. Each block notes the section it came from.

> from: ## What is left, with the gain I would expect

1. [x] (done 2026-12-19, P2 B13) **Longer copy blocks** (not measured: the runs were stopped at the handover before the first result). llama.cpp drafts up to 48
   copied tokens at once and is faster than us on the edit. To try it: raise `Qwen4ExpForwardPass.MaxBatchVerifyTokens` (16), and
   in `MtpDecoder` let the copy length go 3, 6, 14 as now and then to the new limit only after two more full acceptances in a
   row, since a missed long block is expensive. Check that the quoting prompt still takes 37 passes. Watch memory: every position
   in a block keeps a rollback copy, about 35 MB each, so 48 would need about 1.6 GB; keeping copies at some positions only and
   replaying the few tokens between would avoid that. Cost so far: 142 ms for 2 tokens, 283 for 8, about 450 for 16.

2. [x] (done, P2 B14, B17 and B18) **Drafting in the batching engine.** `ContinuousBatchingEngine` has no MTP or copy drafting, so parallel requests decode at
   plain speed. Largest remaining gain for more than one user; also the largest job.

6. [x] (done 2026-12-19, P2 B15) **The draft head past 8,192 tokens**: it needs the trunk's hidden state of every prompt position, kept only up to
   `STINGRAY_Q4E_MTP_HISTORY_MAX_TOKENS`. Longer prompts decode without the head (copy drafting still works). Replaying the
   head chunk by chunk during the prefill would remove the limit without keeping the history.

> from: ## Traps already paid for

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

---

## Appended 2026-12-29 (from 2026-12-19-qwen4-speed-handover.md)

> from: What is left, with the gain I would expect

3. [x] **Compact attention for long context** (on by default since 2026-12-22, levers plan C2). One run at 33k: prompt 43.5 -> 49.6,
   decode 8.2 -> 8.5 tok/s; perplexity at 8k +0.09%. Needs two or three more long texts before it can be the default.
4. [x] (Done by 2026-12-25 but for A3, which has little left to save: see P2.) **Prompt reading, small pieces** (P2 D1 to D4, A2, A3): router, shared expert, HC mix, PLE, a small-batch Q4_K tile. The gap
   to llama.cpp at 620 tokens is about 10 to 13%, and these together are most of it.

> from: What is left, with the gain I would expect

7. [x] **Plain decode**: experts and HC mix are about 5 ms per token above the memory floor together, so 5% at most. **At the floor since 2026-12-25:** 80.2 ms a token
   against about 80 (P2 E1, E3); with drafts 12.7 to 14.4 tokens a second (P2 B2b).
