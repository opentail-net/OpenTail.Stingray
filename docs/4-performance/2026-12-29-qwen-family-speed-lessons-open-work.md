# Speed lessons for other Qwen-family models: open work (2026-12-29)

Not part of the [Qwen4 open work plan](2026-12-29-qwen4-open-work-plan.md). The reasoning, the measurements and the results are in the [lessons plan](2026-12-22-qwen4-lessons-for-other-models-plan.md). Closed items are in [the done file](../done/2026-12-22-qwen4-lessons-for-other-models-plan-completed-items-2026-12.md).

## Owner decisions

- [ ] **LD1 Part 4 go-ahead (shared block for parallel requests).** Needs the Part 3 result first, and the owner's go-ahead. It is a new batched pass for the family, not a small change. Source: [lessons Part 4](2026-12-22-qwen4-lessons-for-other-models-plan.md).
- [ ] **LD2 Part 1 (hard disks only).** The disk test is done: about 1.7x on the reads on a hard disk; dropped for SSDs. Decide whether hard-disk machines are worth the work. Source: [lessons order table](2026-12-22-qwen4-lessons-for-other-models-plan.md).
- [ ] **LD3 Pinning the mapped expert pages (`VirtualLock`).** Related to Part 1, untested. Needs the owner's go-ahead. Source: [lessons Part 1](2026-12-22-qwen4-lessons-for-other-models-plan.md).

## Open items

Status: Part 3 investigation started 2026-12-28; its results are recorded in the lessons plan through 2026-12-29. Each part ends with keep or drop.

**Part 1: hard disks only (decide LD2 first)**

- [ ] **L1.2** If the test passes: one helper that takes the gate, up and down blocks of the chosen experts, called right after routing. Start with `MoeFfn` and `MoeFfnBatched`; active only when the experts were not prefaulted.
- [ ] **L1.3** Measure with the 2026-11-09 protocol: incompressible ballast, about 8 GB free, Qwen3-Coder-30B-A3B, alternating old and new, three each, equal text hashes. Record GiB read as well as speed.
- [ ] **L1.4** Keep if decode or prompt reading under pressure is at least 10% faster and the no-pressure runs are not slower. Then add the other readers.
- [ ] **L1.5** Record the lowest free RAM. If speed is a near tie and less memory is needed, report it to the owner before dropping it (owner, 2026-12-22).

**Part 2: per-layer embedding tables (Gemma)**

- [ ] **L2.1** Choose a Gemma checkpoint that really has `per_layer_token_embd` (check with `list-tensors`; none is confirmed on this machine) and note the table's size.
- [ ] **L2.2** Time row reads for a prompt of new tokens, cold and then warm. Stop if the difference is under 2% of prompt time.
- [ ] **L2.3** Otherwise request all rows of a prompt chunk together, or prefault the table if it is small. Take the simpler one that works.

**Part 3: cheaper small batches (2 to 24 tokens), Qwen3.6 family**

- [ ] **L3.1** Time a check of 2, 4 and 8 tokens against one plain step, with a stage split. For scale, Qwen4 takes about 136 to 142 ms for 2 tokens and 196 ms for 4.
- [ ] **L3.2** For the largest stage, compare `MatMulBatched` with `MultiTokenMatVec` on real weights in `kernel-bench-cs`. Check the outputs are equal first; if they differ, it becomes an owner decision with a perplexity check.
- [ ] **L3.3** Keep only if three alternating pairs of real decoding are faster.

**Part 4: shared block for parallel requests (gated on LD1 and Part 3)**

- [ ] **L4.1** Owner go-ahead (LD1).
- [ ] **L4.2** Write its own plan first: state per sequence, rollback copies, memory accounting, and a row for each case Qwen4 excludes from drafting (`PrepareDrafts`).
- [ ] **L4.3** Move `StepTogether` in `ContinuousBatchingEngine` behind an interface, since today it is tied to the Qwen4 pass. Sampled drafting then comes with `MtpDecoder`.
- [ ] **L4.4** Check tokens and logits are bit-identical to each request alone, with unequal lengths and rejected drafts (as `Qwen4ExpSharedBlockTests`), then a timed comparison with two requests.

Source for all of Part 1 to 4: [lessons plan](2026-12-22-qwen4-lessons-for-other-models-plan.md).
