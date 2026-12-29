# Using the Qwen4 speed lessons on other models (plan, 2026-12-22)

> Finished items moved to [../done/2026-12-22-qwen4-lessons-for-other-models-plan-completed-items-2026-12.md](../done/2026-12-22-qwen4-lessons-for-other-models-plan-completed-items-2026-12.md) on 2026-12-22. This file keeps the open work.

Status: **Part 3 investigation started on 2026-12-28**, after Dmitri asked
which Qwen4 optimizations could speed up other Qwen checkpoints. Each part
stands alone and ends with keep or drop. The remaining Qwen4 comparison
and the owner decision for Part 4 retain their existing gates.

## Order

| Part | Lesson | Where | Expected | First step |
|---|---|---|---|---|
| 1 | Ask the disk for everything at once | MoE models larger than free RAM | Hard disk only, about 1.7x on the reads (1.1). Dropped for SSDs | Decide whether hard disks are worth it (1.1) |
| 2 | Same, for per-layer embedding tables | Gemma models that have one | Small | Count the disk waits on a new prompt |
| 3 | Cheaper small batches (2 to 24 tokens) | Draft checking in `HybridGdnForwardPass` (Qwen3.6 family) | Unknown | Profile one draft check |
| 4 | One shared block for parallel requests, with sampled drafting | `HybridGdnForwardPass` | Good for parallel use, but the most work | Needs part 3 and an owner go-ahead |
| - | HC-mix and GDN-prep splitting | Qwen4 only | None elsewhere | Not planned |

## Contracts this must satisfy

- **Output stays bit-identical** to the same build with the change off. Parts 1 and 2 only change when pages arrive.
- `MmapPrefault.TryAdvise` is a hint: it may fail or be ignored, and the later read must still be correct without it. It must not be
  called on a disposed model (the hybrid prefetcher had that fault, A32 in [current work](../00-current-work.md)).
- `MmapPrefault.RamGate.FitsInFreeRam` leaves routed experts to demand paging when they do not fit. Part 1 works beside that choice and
  must not load whole expert sets.
- **No private copies of experts**: discarded by the owner on 2026-11-09 for duplicate memory
  ([measurement plan](../done/2026-11-09-moe-expert-residency-measurement-plan.md), 7.3). Part 1 reads the mapped file in place.
- `IBatchedForwardPass` (part 4): `CreateCache`, `PrefillWithCache`, `PrefillPackedMulti`, `BatchForwardMulti`, `SnapKvEnabled`,
  `KvBytesPerToken`, `FixedBytesPerSequence`, `MaxSeqLen`, `PrefillDequantCacheActive`. Each request's result must not depend on its
  neighbours, and the memory figures must include recurrent state and rollback copies, because admission relies on them.
- `MtpDecoder` keeps one acceptance rule for the single and the shared path (`DraftBlock`, `CommitBlock`).

## 1. Ask for a layer's chosen experts together

What the code does today (read 2026-12-22): experts are chosen in `ForwardPass.Moe.cs` by `RouteExperts`, then read through the mapped
file. The readers are `MoeFfn` (folded and per-expert loops), `Gemma4ParallelFfn`, `MoeFfnBatched` and `Gemma4MoeBatched` (both through
`MoeBatchedExperts.Run`), the experts in `HybridGdnForwardPass`, and Qwen4's `ExecuteMoe` and `ExecuteMoeMulti`. The CPU path has no
expert prefetch; `MoEPrefetcher` serves only the GPU slot caches.

What is known: with about 8 GB free, Qwen3-Coder-30B-A3B fell from 14.1 to 5.6 tok/s decode and 56.5 to 6.4 prompt, reading 17 to 20 GiB
a run (2026-11-09).

**Why this may fail.** That run took 29.9 s longer for 18.5 GiB, about 0.6 GiB/s, which is about what a SATA drive can deliver. If the
drive was already at its limit, asking earlier cannot help. The Qwen4 rows were 88 bytes each, scattered, so waiting dominated; an
expert is a contiguous block of hundreds of kilobytes. The 20x figure must not be carried over.

- [ ] 1.2 If it passes: one helper that takes the layer's gate, up and down blocks for the chosen experts, called right after routing.
  Start with `MoeFfn` and `MoeFfnBatched`. Only active when the experts were not prefaulted, so models that fit pay nothing.
- [ ] 1.3 Measure with the protocol of the 2026-11-09 plan: incompressible ballast, about 8 GB free, Qwen3-Coder-30B-A3B, alternating old
  and new, three each, equal text hashes. Record GiB read as well as speed.
- [ ] 1.4 Keep if decode or prompt reading under pressure is at least 10% faster and the no-pressure runs are not slower. Then add the
  other readers listed above.
- [ ] 1.5 Memory: record the lowest free RAM. If speed is a near tie but less memory is needed for the same speed, report it to the
  owner before dropping it (owner, 2026-12-22).

Related and also untested: pinning the mapped expert pages (`VirtualLock`). It needs the owner's go-ahead.

## 2. Per-layer embedding tables (Gemma)

What the code does today: `BuildPerLayerProjectionsBatched` (`ForwardPass.Helpers.cs`) reads one contiguous row per token.
`PrefaultWeights` does not list the table, so on the CPU path a token not seen before can wait on the disk.

- [ ] 2.1 Choose a Gemma checkpoint that really has `per_layer_token_embd` (check with `list-tensors`; none has been confirmed on this
  machine) and note the table's size.
- [ ] 2.2 Time row reads for a prompt of new tokens, cold and then warm. Stop if the difference is under 2% of prompt time.
- [ ] 2.3 Otherwise request all rows of a prompt chunk together, or prefault the table if it is small. Take the simpler one that works.

## 3. Cheaper small batches

What the code does today: `HybridGdnForwardPass` already batches prompt reading (`BatchedProjection`: packed GEMM from 64 tokens,
`MatMulBatched` below) and shares `MoeBatchedExperts` with `ForwardPass`. So reading weights once per batch is **not** missing there. Only
Qwen4 calls `MultiTokenMatVec`. The open question is the cost of 2 to 24 tokens, which is what checking drafts needs.

- [ ] 3.1 On a Qwen3.6 model with a draft head, time a check of 2, 4 and 8 tokens against one plain step, with a stage split. For scale, Qwen4
  takes about 136 to 142 ms for 2 tokens and 196 ms for 4.
- [ ] 3.2 For the largest stage, compare `MatMulBatched` with `MultiTokenMatVec` on real weights in `kernel-bench-cs`. The two may use
  different arithmetic, so check that the outputs are equal first. If they differ, it becomes an owner decision with a perplexity check.
- [ ] 3.3 Keep only if three alternating pairs of real decoding are faster.

### Qwen3.5 results, 2026-12-28

The historical Qwen3.6-27B test checkpoint was absent at the path in the
December 1 run. The inspected Qwen3.5 0.8B, 4B and 9B GGUFs had no MTP
tensors. Part 3.1 needs a local checkpoint with an MTP head and remains open.

**Checkpoint found, 2026-12-28:** `localweights/Qwen3.5-4B-MTP-Q4_K_M-GGUF`,
revision `6f136d42f61b623097bc745f6d1ef2df94aaa525`, supplies a 4B Q4_K_M
checkpoint with an MTP head. The 2.65 GiB download on F: passed the published
SHA-256 check (`68eec9cd600d0a6436cc9a23b21af9cefe8cef97df7b250b1c5a1134ffb3b10a`).
Remote scout allowed a CPU run at 4096 context with a 20 GiB budget and estimated
4.3 GiB peak plus 8 GiB reserve. A 12-token CPU smoke at context 512 with eight
threads ran both MTP and plain greedy decoding. Their displayed continuations
matched, and MTP accepted 5 of 6 drafts. This is a functionality smoke, not a
speed comparison or proof of token-level parity. The next step is to profile
2, 4 and 8 token checks on this 4B checkpoint; it does not replace the planned
Qwen3.6 measurement.

**4B draft-check stage profile, 2026-12-28:** On the checkpoint above, a
short fixed prompt and deterministic token blocks were run on CPU with eight
threads. After one warmup, four measurements per size gave median total times
of 85.20 ms for one sequential token, 101.78 ms for a two-token verification,
128.14 ms for four, and 247.99 ms for eight. The default verification limit is
four; the eight-token run explicitly raised it to eight. Instrumentation split
the four warm measurements as follows (median milliseconds):

| Tokens | GDN | Attention | FFN | Output projection |
| --- | ---: | ---: | ---: | ---: |
| 2 | 30.47 | 10.08 | 48.71 | 12.23 |
| 4 | 41.24 | 20.15 | 53.12 | 12.81 |
| 8 | 79.84 | 35.13 | 106.40 | 25.99 |

These timings exclude model load and preceding prefill, and omit a small
amount of bookkeeping. They are an instrumented stage profile, not an A/B
speed comparison. FFN is the largest measured stage at two and four tokens.
The next investigation is its gate, up and down kernels. The Qwen3.6 profile
remains open. Temporary instrumentation was removed after measurement.

**Two-token gate/up fusion trial, 2026-12-28:** A candidate shared Q4_K
input quantization and the worker dispatch for the gate and up projections
in `DenseFfn2`, retaining the same per-row dot routine. Three alternating
baseline/candidate process pairs on the 4B checkpoint gave two-token
medians of 100.13/102.00, 102.22/101.32 and 100.47/98.02 ms. Each process
median used six warm measurements. The last-token logit hashes matched for
two- and four-token blocks; the latter is a control because it uses the
four-input FFN path. This small, inconsistent difference does not establish
a gain, so the candidate was removed. This experiment did not establish
full per-position parity or measure complete speculative decoding.

**Greedy verification allocation trial, 2026-12-28:** A candidate avoided
allocating a full vocabulary array for each verification position, while
preserving the accepted row for a subsequent change to sampled decoding.
Three alternating baseline/candidate process pairs generated 32 greedy
tokens on the 4B checkpoint. Each figure is the median of three warmed runs,
excluding model load and prefill.

| Pair | Baseline time | Candidate time | Baseline allocation | Candidate allocation |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1994.32 ms | 2032.89 ms | 48,897,688 B | 13,112,872 B |
| 2 | 1952.49 ms | 1977.00 ms | 48,894,120 B | 13,126,088 B |
| 3 | 1960.13 ms | 1983.31 ms | 48,911,256 B | 13,108,216 B |

Every run had the same output token hash and accepted 22 of 27 drafts. This
reduced managed allocation by about 73%, but took 1.2% to 1.9% longer in each
pair. Allocated bytes do not establish a peak-memory saving. The candidate
was removed under this plan's speed criterion. A real-weight regression
checked verification winners, retained rows, rollback, and a greedy-to-sampled
continuation; 2 tests passed. Mutating the winning index made the test fail.
These checks are limited to the 4B checkpoint and this implementation.

**Two-token FFN split and worker-pool trial, 2026-12-28:** Temporary
instrumentation of `DenseFfn2` on the 4B checkpoint measured 62 groups of
32 calls during one-draft greedy decoding. Excluding the first five groups,
the median times per group were gate 13.34 ms, up 13.12 ms, SiLU 0.26 ms,
and down 15.90 ms. The down projection is the largest individual stage;
the two Q4_K gate/up projections together are larger. Instrumentation was
removed after the run.

Qwen4 uses `ForWriting` for short verification blocks. A trial added that
scope to hybrid verification of at most four tokens. Three alternating
baseline/candidate process pairs on the 4B model, with one draft and 32
generated tokens, had warmed median decode times of 2181.04/2139.02,
2081.91/2111.04 and 2140.90/2133.51 ms. All token hashes matched. Median
managed allocation fell from about 47.3 MB to 33.9 MB, but the time results
were mixed and allocation is not peak resident memory. The scope was removed
because a repeatable speed gain was not established.


Using the Qwen3.5-4B Q4_K_M GGUF, compare the existing draft-verification
matrix kernels, the prompt-prefill route and the Qwen4 blocked kernel.
Use the real layer-0 FFN gate (Q4_K, 9216 × 2560) and down (Q6_K,
2560 × 9216) weights and deterministic synthetic activations. Batch sizes
2, 4 and 8 give bit-identical outputs across the three routes. After 32
warmup calls per route, five alternating-order rounds of 12 calls each
gave these median milliseconds per call on the Ryzen 7 5700G.

| Tensor | Tokens | Existing verification | Existing prefill | Qwen4 blocked |
| --- | ---: | ---: | ---: | ---: |
| FFN gate Q4_K | 2 | 0.497 | 2.674 | 0.536 |
| FFN gate Q4_K | 4 | 0.563 | 0.592 | 0.612 |
| FFN gate Q4_K | 8 | 1.143 | 1.089 | 1.108 |
| FFN down Q6_K | 2 | 0.431 | 0.761 | 0.549 |
| FFN down Q6_K | 4 | 0.592 | 0.671 | 0.664 |
| FFN down Q6_K | 8 | 1.132 | 0.994 | 1.011 |

The blocked kernel did not provide a general draft-verification speedup.
For two-token prefill, the existing verification kernels were faster.
A separate exploratory CPU run used the normal 4B prompt-prefill entry
point and raised the quantized prefill floor from one token to three
inside the test process. Two raw two-token prompts took 136.51 to
112.51 ms and 183.80 to 137.40 ms (five paired medians, identical logits).
This changes which matrix kernel handles the two tokens. It does not
measure checkpoint loading, ordinary chat prompts, or MTP acceptance.

The production change routes only two-input Q4_K and Q6_K projections
through the existing matrix-vector tier when that tier is enabled. The
global prefill floor stays at its original setting. In three alternating
pairs of separate baseline and candidate processes, each figure is the
median of three calls after one warmup call. Timings exclude checkpoint
load and the four subsequent decode steps.

| Qwen3.5-4B CPU workload | Baseline median | Candidate median | Change |
| --- | ---: | ---: | ---: |
| Fresh two-token input A | 150.78 ms | 132.06 ms | 12.4% less time |
| Fresh two-token input B | 142.30 ms | 117.41 ms | 17.5% less time |
| Two-token append to a populated cache | 148.33 ms | 119.01 ms | 19.8% less time |
| 32-token control | 1024.59 ms | 1073.72 ms | 4.8% more time observed |

Prefill logits and four subsequent greedy decode steps matched bit for
bit in all four fixtures. The 32-token control takes the same projection
path in both builds and varied across repeats. The measured gain applies
to two-token CPU prefill on this checkpoint.

### Follow-up on Qwen3.5-0.8B, 2026-12-28

The same baseline and candidate executables ran the four fixtures on
Qwen3.5-0.8B Q4_K_M. All logits matched through four greedy decode steps
in every run. Three alternating pairs gave these median prefill times:

| Qwen3.5-0.8B CPU workload | Baseline | Unrestricted candidate |
| --- | ---: | ---: |
| Fresh two-token input A | 80.72 ms | 62.35 ms |
| Fresh two-token input B | 44.88 ms | 54.69 ms |
| Two-token append | 35.13 ms | 26.71 ms |
| 32-token control | 222.15 ms | 212.27 ms |

Input B regressed in all three pairs, despite the other two-token cases
improving. Restrict the faster route to the verified 2560-wide model
shape, which covers the tested 4B checkpoint. Other widths use the
original prefill dispatch. The final guarded build matched all four
logit hashes on both checkpoints.

### Follow-up on Qwen3.5-9B, 2026-12-28

The same two-token Q4_K/Q6_K prefill route was tested on the local dense
Qwen3.5-9B Q4_K_M checkpoint (4096-wide). Three alternating baseline and
candidate process pairs each measured three warm calls after one warmup.
Timings exclude model load and four subsequent greedy decode steps.

| CPU workload | Baseline median | Candidate median | Time reduction |
| --- | ---: | ---: | ---: |
| Fresh two-token input A | 243.60 ms | 189.56 ms | 22.2% |
| Fresh two-token input B | 247.19 ms | 200.47 ms | 18.9% |
| Two-token append | 252.95 ms | 183.38 ms | 27.5% |

All corresponding prefill and four-step continuation hashes matched. A
separate three-pair 32-token control, which takes the same path in both
builds, gave median 1905.58 ms baseline and 1900.70 ms candidate. One
additional process per build measured peak working sets of 6,016,331,776 B
and 6,015,864,832 B respectively. These are short-input CPU measurements on
one checkpoint and do not imply a general generation-speed improvement.

The production dispatch keeps the existing 2560-wide case and adds the
4096-wide case only for dense `qwen35` models when the experimental fast-GEMM
option is off. Other widths, architectures and the opt-in fast-GEMM path
retain their previous dispatch. A local real-weight test compared the old
and new paths for fresh and appended two-token inputs, including four
subsequent greedy steps, with bit-identical logits. Dispatch tests cover the
width, dtype, token count and tier gate. Removing the new width made a test
fail. The scout estimated 5.9 GiB peak plus an 8 GiB reserve at 512-token
context, within the 18 GiB budget used for the run.

After moving the architecture flag to its descriptor and preserving the
fast-GEMM opt-in, three further alternating pairs on fresh input A gave
baseline/candidate medians of 362.37/269.44, 354.48/269.70 and 372.39/329.41
ms, with matching hashes. The machine was slower overall in these runs.
The full Core suite initially passed 2,007 tests and skipped 54, with one
architecture-boundary failure caused by the first guard. After moving the
flag to the descriptor, all 23 affected architecture and dispatch checks
passed, as did the final real-weight 9B test. The full suite was not rerun
after that focused correction.

### Qwen3.5 draft-cache replay, 2026-12-28

Qwen4 avoids producing draft-head logits when it only needs an attention
cache entry. The CPU hybrid pass now does the same for prompt replay and
accepted-draft cache refresh, retaining the same key and value projections,
normalization and position encoding. Full draft steps still run the complete
head. Cache-only calls reject positions that do not match the cache length.

Three alternating baseline/candidate process pairs used the 4B MTP checkpoint,
an 18-token prompt, 32 greedy output tokens, eight CPU threads and up to three
drafts. Each entry is the median of three warmed runs after one warmup. Prompt
cache time excludes trunk prefill and model load. Decode time starts after
the prompt cache is ready.

| Pair | Prompt cache baseline | Prompt cache candidate | Decode baseline | Decode candidate |
| --- | ---: | ---: | ---: | ---: |
| 1 | 288.11 ms | 23.06 ms | 2287.08 ms | 1761.23 ms |
| 2 | 301.25 ms | 22.24 ms | 2331.55 ms | 1658.12 ms |
| 3 | 278.11 ms | 21.26 ms | 1994.02 ms | 1721.18 ms |

The cache step was 92–93% shorter and decode was 14–29% shorter for this
workload. Every run produced the same 32-token hash and accepted 23 of 27
drafts. Peak process working sets ranged from 3.42 GB to 3.43 GB. CPU use
before this repeat was approximately 1–8%. An earlier, more variable set
under machine load also showed the same output and a speedup. These
measurements describe one CPU checkpoint and prompt, not all Qwen models.

Real-weight checks compared subsequent draft logits bit for bit after full
and cache-only replay, including nonzero suffixes and truncation followed by
rewriting. The complete greedy decoder matched full-head replay, including
a rejected draft. Two focused real-weight tests passed, and a deliberately
wrong key projection made the regression fail. Core passed 2,010 tests, with
54 skipped. The available checkpoint is dense; a MoE checkpoint remains
unverified.

### Hybrid draft-cache prefix reuse correctness, 2026-12-29

A non-MTP turn can leave the draft cache empty while saving a trunk prefix.
Restoring that prefix previously advanced the draft cache length to the trunk
length, exposing unwritten or stale entries. A local 4B checkpoint repro showed
different subsequent draft-logit hashes for cold and reused prefixes.

Hybrid rewinds now only shorten the actual draft cache. Prompt replay starts at
the earlier of the reused trunk prefix and the actual draft-cache length.
The same clamp applies to batched verification rollback. A synthetic request
test covers switching from plain decoding to MTP. A real-weight test covers
empty, partial and longer draft caches, bitwise equality of subsequent draft
logits, and batched rollback. Deliberately removing either the replay start
check or the cache-length clamp made its corresponding test fail.

## 4. Shared block for parallel requests

What the code does today: `HybridGdnForwardPass` has a draft head and implements only `IForwardPass`, so it is not driven by the batching
engine. The CPU `ForwardPass` is, but its `PrefillPackedMulti` refuses MoE models. Among the passes that implement `IBatchedForwardPass`
(`ForwardPass`, `CudaForwardPass`, `Qwen4ExpBatchedForwardPass`) only Qwen4 drafts.

On Qwen4 the shared block took about 21% less time for two short requests (13.06 to 10.35 s).

- [ ] 4.1 Owner go-ahead, given the result of part 3. This is a new batched pass for the family, not a small change.
- [ ] 4.2 Write its own plan first: state per sequence, rollback copies, memory accounting, and a row for each case Qwen4 excludes from
  drafting (`PrepareDrafts`).
- [ ] 4.3 Move `StepTogether` in `ContinuousBatchingEngine` behind an interface, since today it is tied to the Qwen4 pass. Sampled
  drafting then comes with `MtpDecoder`.
- [ ] 4.4 Check: tokens and logits bit-identical to each request alone, with unequal lengths and rejected drafts (as
  `Qwen4ExpSharedBlockTests`), then a timed comparison with two requests.

## Method to carry over

- Profile first, then change the largest stage.
- Time with text the model has **not** read before as well as repeated text. A repeated prompt hides disk waits.
- Alternate old and new builds, at least three pairs, and compare output hashes. A single pair misled us once on 2026-12-22.
- Report memory next to speed.
