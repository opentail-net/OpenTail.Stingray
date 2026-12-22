# Using the Qwen4 speed lessons on other models (plan, 2026-12-22)

Status: **not started, parked until the Qwen4 list is finished** ([levers plan](2026-12-11-qwen4-remaining-levers-plan.md)). Owner,
2026-12-22: likes the ideas and asked for a plan to come back to. Nothing below has been measured on another model unless a result is
quoted. Each part stands alone and ends with keep or drop.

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
  ([measurement plan](2026-11-09-moe-expert-residency-measurement-plan.md), 7.3). Part 1 reads the mapped file in place.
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

- [x] 1.1 Read test (2026-12-22): random places in a large model file per drive, reads alternated, median ms.

  | Drive | 64 small rows (88 B): one by one / 12 threads / one request | 24 expert blocks (216 KiB): one by one / 12 threads / one request |
  |---|---|---|
  | Hard disk, WDC WD7500BPKT (D, I to M) | 838.9 / 411.7 / 347.4 | 377.0 / 542.5 / 325.6 |
  | SATA SSD, Samsung 870 QVO (E to H) | 28.7 / 9.3 / 1.2 | 49.0 / 14.2 / 13.2 |
  | NVMe SSD, Samsung 990 PRO (C) | 8.7 / 1.5 / 0.7 | 14.0 / 2.2 / 2.1 |

  The hard disk has only 5 to 8 samples per figure; the SSDs have over 100. Experts are mostly read by many threads already, so "12
  threads" is the fair comparison: 1.08x on SATA and 1.05x on NVMe, **below the 1.3x rule, so dropped for SSDs**. The path that runs one
  expert at a time (when an expert type has no folded kernel) was not separated; its reads may be less parallel.
  On the hard disk it is 1.67x, but 24 cold blocks (8 experts of one layer) still take about a third of a second, so a model that
  does not fit in RAM stays unusable from there. For hard disks the useful step is reading the whole model in order at load, or
  keeping it on an SSD. **1.2 to 1.5 are only worth doing if the owner wants hard-disk use improved.**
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
