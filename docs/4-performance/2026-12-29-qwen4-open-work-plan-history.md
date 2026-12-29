# Qwen4 open work: the open items as they stood on 2026-12-29 (history)

Verbatim copies of the open checkboxes and open notes moved out of the six source plans on 2026-12-29. The live list is [the open work plan](2026-12-29-qwen4-open-work-plan.md). Closed items are in `docs/done/`.

## From 4-performance/2026-12-10-qwen4-cpu-performance-plan.md

> from: Items

- [ ] Prefill, remaining gap to llama.cpp (59.7 tok/s at -t 12). Prefill-only profile on bartowski (58.5 ms/token):
  routed MoE 21.3, GDN mixer 14.6, HC mix 11.8, QSA 7.0, shared 2.2. Next: 8-token Q4_K kernel
  (`DotQ4K_Q8KS_8In`, check its bit-identity test first), Q6_K experts (bartowski has some) in MultiTokenMatVec,
  and tiling the token loop inside row blocks for the routed experts.
  Status 2026-12-29: still open. Latest figures: 620 tokens 52.4 to 53.3 tok/s against llama.cpp's 59.45 (P2 H, 2026-12-11); 788 tokens 55.8 to 57.2 (P2, 2026-12-25; llama.cpp not run). P2 A and D cover the small pieces. The Q6_K product was tried in a bench with no clear gain (P2 A). The 8-token Q4_K kernel is not recorded in P2.

> from: Items

- [ ] Decode, remaining gap (llama.cpp 10.4 tok/s at -t 12). Decode-heavy profile (39-token prompt, 200 generated,
  about 105 ms per token): routed experts 29.5 (about 1 G Q4_K weights per token, compute-bound in the Q4_K x Q8KS
  dot: 8 float FMAs per 256-value block against ggml's one), GDN 31 (about 1 GB of Q8_0 per token, near
  bandwidth), HC mix 17.5, logits 10.7, QSA 10, shared 4.
  Status 2026-12-29: see the decode item in the section-by-section list below.

> from: Items

    - [ ] Its perplexity on the fixed model (after b81ce026) is not measured yet.

> from: Leads worked, 2026-12-11 (all bit-identical, text md5 unchanged)

- [ ] Next leads: Q4_K expert kernel (1.4x llama.cpp unrepacked; gates are a third of expert work), HC (3.3 vs
  ~2), the remaining expert skew cost, decode.
  Status 2026-12-29: HC is closed (P2 D3, 2026-12-25: no bit-identical lever left). Decode is at the memory floor (P2 E1, 2026-12-25). The expert skew cost: P2 A (2026-12-25) says what was left outside the kernels is gone. Still open here: the Q4_K expert kernel, which P2 A3 (not tried, low priority) and A5 (parked by the owner) cover.

> from: Leads worked, 2026-12-11 (all bit-identical, text md5 unchanged)

- [ ] **Decode (owner, 2026-12-11: "the one thing that really matters").** Start here next time. 9.5-9.9 tok/s at
  15ab41e7 (39-token prompt, 200 generated, -t 12, quiet machine; text md5 301da1b5) against llama.cpp 10.4 (measured
  earlier, slower machine state; re-measure both interleaved). Profile, ms per token: GDN mixer 29.3, routed
  experts 24.7 (router 2.2), HC mix 12.3, logits 10.8, QSA 8.7 (proj 4.5, out 2.0, attend 1.7), shared 4.0, PLE 2.7.
  Decode reads about 1 GB per token at about 40 GB/s; the experts (about 25 GB/s) and the HC mix are the stages
  clearly below memory speed. GDN and logits are near it.
  Status 2026-12-29: the memory floor was measured on 2026-12-25 (P2 E1, closed). Reading the 3.1 GB a token needs takes about 80 ms, and the timed stages take 80.2 ms. Plain decode is about 9.9 tok/s against llama.cpp's 10.8 (P2 E3 and H; tg128). The bit-identical levers are used up. What is left is drafts (P2 B2b; Auto on since 2026-12-19) or a smaller quantization of the GDN and output weights, which changes numbers. That is an owner decision; the 2026-12-19 handover lists it as untried.

> from: Qwen4 capability coverage (owner request 2026-12-11: "go through all the gaps")

- [ ] Perf, later: the gap widens with context (prefill 0.57x llama.cpp at 8K, 0.51x at 33K; decode 0.79x, 0.69x).
  QSA attention and the indexer are the context-dependent parts; profile at 33K before changing anything.
  Status 2026-12-29: the profile at 33K was done on 2026-12-11 (the long-context section below). The prefill ratios above are superseded: at 33,100 tokens prompt reading went from 25.8 to 45.0 tok/s, against llama-server's 38.9 the same day. Still open: decode at 33K, 8.0 against 9.0 (P2 H, 2026-12-11), just outside P2 C's 10% line. C2 (compact attention) has been on by default since 2026-12-22.

> from: Qwen4 capability coverage (owner request 2026-12-11: "go through all the gaps")

  - [ ] `usage.prompt_tokens` counts an image as one token (48 against llama.cpp's 117, which counts its 70 image
    tokens). Accounting only.

> from: Tool use against llama-server (owner request 2026-12-11: "plenty more to check, carry on")

- [ ] Reasoning text sometimes differs from llama-server's after the first sentence (numeric drift, same prompt
  token counts); the calls agree.

> from: Long context: the sparse-attention selection (2026-12-11, evening)

- [ ] Expert layers (routed MoE 6.5-7.5 ms per prompt token against llama.cpp's ~3.7): next.
  Status 2026-12-29: 5.0 ms per prompt token at 1,309 tokens after P2 A (2026-12-25), and 6.4 and 5.7 at 788 and 3,696 tokens (P2, 2026-12-25). The test in P2 A (below 5 ms at 620 tokens, or A1 to A5 all measured) is not met: A3 is not tried and A5 is parked.

## From 4-performance/2026-12-11-qwen4-remaining-levers-plan.md

> from: A. Routed experts at small batches (prompt reading; gates MTP)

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

> from: C. Long-context decode

- Done when: decode at 33k within 10% of llama.cpp (9.0), or C2/C3 measured and recorded.

> from: D. Small prompt-reading pieces (each bit-identical, each its own A/B)

  - Built, off by default: `STINGRAY_CPU_PREFILL_FLOAT=1` works for Qwen4 too. The large products of a prompt (HC mix, GDN and attention projections, shared expert, PLE) leave their inputs in float; the routed experts
    and everything while writing stay as they were, and so do chunks that several conversations share. Neighbouring runs, three rounds: 219 tokens 0 to 2% faster, 926 tokens 1 to 9%, 3,710 tokens 4 and 25% (two pairs; the PC's own
    speed varied by 15% between rounds). Since the products share their work better (`TakeTurns`, later the same day), 1,309 tokens: 62.2, 56.8 and 62.4 → 66.8, 68.4 and 68.1 tokens/s in float, against 57.0 to 64.1 in int8. Perplexity on 2,048 tokens of wikitext 4.8447 against 4.8621, which is level. It changes numbers, so the default is the owner's decision; the gain is small.

> from: Owner decisions

- Repacked Q4_K (A5): approved to build ("do that", 2026-12-11); default stays off until the A5 gate is met and the
  owner agrees. Open: second copy or copy-on-write repack (see A5).

> from: H. Final comparison (2026-12-11, quiet machine, one session)

- [ ] llama-server at 33k and the 3-round Q8_K retest: stopped when the owner needed the PC; rerun on a quiet machine.

> from: K. Left over from the features plan

- Later (owner, 2026-12-25: "not sure I care that much, something for later"): let Qwen4 answer the same 30 questions from the collection, to see whether its final answers are right and
  not only whether the search finds the piece. Not run.

> from: K. Left over from the features plan

- Ideas, not scheduled: music, sound and video as chat tools; streaming speech recognition with turn detection; PDF, Word and
  spreadsheet documents with page citations.

## From 4-performance/2026-12-19-qwen4-speed-handover.md

> from: What is left, with the gain I would expect

5. [ ] **Repacked Q4_K expert gates** (P2 A5): parked by the owner. About a third of the expert arithmetic in prompt reading.
   Changes the numbers and needs a second copy of those weights or private pages.

> from: What is left, with the gain I would expect

Ideas nobody has tried: a smaller quantization of only the tensors that decode reads in full every token (GDN is Q8_0, about 1 GB
per token, and the output matrix Q8_0, 0.5 GB), which trades accuracy for speed and needs a perplexity check; and longer copy
drafts from text outside the conversation, such as the documents of a collection.

## From 4-performance/2026-12-22-qwen4-lessons-for-other-models-plan.md

> from: 1. Ask for a layer's chosen experts together

- [ ] 1.2 If it passes: one helper that takes the layer's gate, up and down blocks for the chosen experts, called right after routing.
  Start with `MoeFfn` and `MoeFfnBatched`. Only active when the experts were not prefaulted, so models that fit pay nothing.

> from: 1. Ask for a layer's chosen experts together

- [ ] 1.3 Measure with the protocol of the 2026-11-09 plan: incompressible ballast, about 8 GB free, Qwen3-Coder-30B-A3B, alternating old
  and new, three each, equal text hashes. Record GiB read as well as speed.

> from: 1. Ask for a layer's chosen experts together

- [ ] 1.4 Keep if decode or prompt reading under pressure is at least 10% faster and the no-pressure runs are not slower. Then add the
  other readers listed above.

> from: 1. Ask for a layer's chosen experts together

- [ ] 1.5 Memory: record the lowest free RAM. If speed is a near tie but less memory is needed for the same speed, report it to the
  owner before dropping it (owner, 2026-12-22).

> from: 1. Ask for a layer's chosen experts together

Related and also untested: pinning the mapped expert pages (`VirtualLock`). It needs the owner's go-ahead.

> from: 2. Per-layer embedding tables (Gemma)

- [ ] 2.1 Choose a Gemma checkpoint that really has `per_layer_token_embd` (check with `list-tensors`; none has been confirmed on this
  machine) and note the table's size.

> from: 2. Per-layer embedding tables (Gemma)

- [ ] 2.2 Time row reads for a prompt of new tokens, cold and then warm. Stop if the difference is under 2% of prompt time.

> from: 2. Per-layer embedding tables (Gemma)

- [ ] 2.3 Otherwise request all rows of a prompt chunk together, or prefault the table if it is small. Take the simpler one that works.

> from: 3. Cheaper small batches

- [ ] 3.1 On a Qwen3.6 model with a draft head, time a check of 2, 4 and 8 tokens against one plain step, with a stage split. For scale, Qwen4
  takes about 136 to 142 ms for 2 tokens and 196 ms for 4.

> from: 3. Cheaper small batches

- [ ] 3.2 For the largest stage, compare `MatMulBatched` with `MultiTokenMatVec` on real weights in `kernel-bench-cs`. The two may use
  different arithmetic, so check that the outputs are equal first. If they differ, it becomes an owner decision with a perplexity check.

> from: 3. Cheaper small batches

- [ ] 3.3 Keep only if three alternating pairs of real decoding are faster.

> from: 4. Shared block for parallel requests

- [ ] 4.1 Owner go-ahead, given the result of part 3. This is a new batched pass for the family, not a small change.

> from: 4. Shared block for parallel requests

- [ ] 4.2 Write its own plan first: state per sequence, rollback copies, memory accounting, and a row for each case Qwen4 excludes from
  drafting (`PrepareDrafts`).

> from: 4. Shared block for parallel requests

- [ ] 4.3 Move `StepTogether` in `ContinuousBatchingEngine` behind an interface, since today it is tied to the Qwen4 pass. Sampled
  drafting then comes with `MtpDecoder`.

> from: 4. Shared block for parallel requests

- [ ] 4.4 Check: tokens and logits bit-identical to each request alone, with unequal lengths and rejected drafts (as
  `Qwen4ExpSharedBlockTests`), then a timed comparison with two requests.

## From 3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md

> from: Steps

- [ ] 7b. Not checked: text speed against the build before this change; a picture after a document cache loaded from disk.

## From 3-product-and-runtime/2026-12-22-qwen4-voice-plan.md

> from: 1. Heard sooner

- [ ] Try a shorter first piece (end at a comma or a set number of words) and check by ear that it still sounds natural. Built 2026-12-22, **not yet
  listened to**: the first piece, and only that one, may end at a comma, semicolon or colon once it has five words. On `/v1/realtime` the quiet that
  Kokoro leaves before the first word (0.3 s) is cut, and the quiet at that join, which had made the pause 0.8 s where the whole sentence has 0.34 s.
  Browser run with SmolLM2 1.7B, one run: first sound 3.9 s after a question with a long first sentence (5.8 s before) and 3.2 s with a short one
  (3.4 s); playback did not run dry between pieces. With Qwen4 this is open.

> from: 1. Heard sooner

- [ ] Hear Phonon while it is still making the sentence: streaming is built per [the Phonon plan](../3-product-and-runtime/2026-12-28-phonon-streaming-plan.md). The owner's ear check of that build is pending. On 2026-12-29 the owner liked Phonon ("100% awesome") but did not confirm it was the streaming build.

> from: 3. A steady voice

- [ ] Check every engine offered here for a stable speaker between sentences, by ear and with a speaker-similarity score. **Scored 2026-12-23**
  (CAM++ speaker vectors, four different sentences each, mean likeness between sentences; other engines score at most 0.63 against these):
  the two offered here pass, Piper 0.90 and Kokoro 0.89. Of the others, Chatterbox 0.85, MeloTTS 0.83 and Orpheus 0.81 are steady too; Bark 0.53,
  QwenTTS 0.53 and OmniVoice 0.50 are not when no speaker is given. Not yet judged by ear.

> from: 5. A voice chat

- [ ] 5.5 Measure from the end of speech to the first sound, five questions, and write it here. Done when it holds a five-turn conversation by ear.
  Measured 2026-12-22, **not yet listened to**: Qwen4, Parakeet v3 and Kokoro real, 12 threads, PC quiet, recorded questions sent in real time over
  `/v1/realtime`, the same five-question conversation twice (seconds after the server noticed the end of speech, which is 0.5 s of silence):

  | Question | Transcript | First sound, run 1 / 2 | Speech | Gaps in playback, run 1 / 2 |
  |---|---|---|---|---|
  | 1 | 2.3 / 0.8 | 9.6 (first use) / 4.3 | 49 s | 0.05 / 0.02 |
  | 2 | 0.8 / 0.7 | 4.4 / 4.4 | 45 s | none |
  | 3 | 0.8 / 0.8 | 5.3 / 5.3 | 43 s | 1.3 / 1.0 |
  | 4 | 0.7 / 0.8 | 3.7 / 3.7 | 54 s | 0.5 / 0.4 |
  | 5 | 0.8 / 0.8 | 5.8 / 5.2 | 13 s | none |

  Follow-up questions were answered from what was said before, and the last answer summed the conversation up. 3.3 s of gaps in 408 s of speech, so
  Kokoro with its default threads keeps ahead of playback beside Qwen4. The answers are long for speech (43 to 54 s, near the 256-token limit).
