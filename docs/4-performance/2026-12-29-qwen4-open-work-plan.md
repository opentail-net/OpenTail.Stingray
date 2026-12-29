# Qwen4 open work (plan, 2026-12-29)

One list of everything still open for Qwen4-35B-A3B (`qwen4exp`): CPU speed, accuracy, images, voice, and the speed lessons for other Qwen-family models. It replaces the open items of the six plans below. Each item names its source, so the detail and the evidence stay where they were.

- Closed items: the `docs/done/` files listed under "Source map".
- Open items as they stood today, verbatim: [the history file](2026-12-29-qwen4-open-work-plan-history.md).
- Model card: [models/qwen4.md](../models/qwen4.md). Status matrix: [STATUS.md](../STATUS.md).

Numbers are from the source named in each item. The machine drifts about 10% over a day, so re-measure both sides interleaved before you use a figure as a baseline.

## Owner decisions

- [ ] **D1 Repacked Q4_K (A5).** Approved to build on 2026-12-11 ("do that"), default off. Open: a second copy of the routed gate tensors (about a third of the 21 GB file), or a copy-on-write repack (no net growth, but the repacked pages become private memory the OS cannot drop). The owner discarded copy-based expert residency on 2026-11-09 for duplicate memory, so the choice is the owner's before A5 starts. A default change needs prompt speed better in interleaved A/B, perplexity within 0.01 of the Q8KS default, and the owner's agreement. Sources: [P2 A5](2026-12-11-qwen4-remaining-levers-plan.md), [handover item 5](2026-12-19-qwen4-speed-handover.md).
- [ ] **D2 Smaller quantization of the GDN and output weights.** The bit-identical decode levers are used up (P2 E1, closed 2026-12-25). GDN is Q8_0, about 1 GB per token; the output matrix is Q8_0, 0.5 GB. A smaller type trades accuracy for speed, so it needs a perplexity check and the owner's call. Sources: [handover ideas](2026-12-19-qwen4-speed-handover.md), [P1 decode](2026-12-10-qwen4-cpu-performance-plan.md).
- [ ] **D3 CPU prefill in float (`STINGRAY_CPU_PREFILL_FLOAT=1`).** Built, off by default. It changes numbers. P2 D3 records 66.8 to 68.4 tok/s at 1,309 tokens in float, perplexity 4.8447 against 4.8621 (level), and calls the gain small. The default is the owner's decision. Source: [P2 D3](2026-12-11-qwen4-remaining-levers-plan.md).
- [ ] **D4 Part 4 go-ahead (shared block for parallel requests).** Needs the Part 3 result first, and the owner's go-ahead. It is a new batched pass for the family, not a small change. Source: [lessons Part 4](2026-12-22-qwen4-lessons-for-other-models-plan.md).
- [ ] **D5 Part 1 (hard disks only).** The disk test is done: about 1.7x on the reads on a hard disk; dropped for SSDs. Decide whether hard-disk machines are worth the work. Source: [lessons order table](2026-12-22-qwen4-lessons-for-other-models-plan.md).
- [ ] **D6 Pinning the mapped expert pages (`VirtualLock`).** Related to Part 1, untested. Needs the owner's go-ahead. Source: [lessons Part 1](2026-12-22-qwen4-lessons-for-other-models-plan.md).
- [ ] **D7 Fresh comparison with llama.cpp.** The one Qwen4 item left in the [current work](../00-current-work.md) that waits for the owner. It includes the llama-server run at 33k and the 3-round Q8_K retest (S7), to be run on a quiet machine. Sources: [P2 H](2026-12-11-qwen4-remaining-levers-plan.md), [current work](../00-current-work.md).
- [ ] **D8 Which Phonon build the owner heard.** On 2026-12-29 the owner liked Phonon ("100% awesome") but did not say whether it was the streaming build. Needed before V4 can close. Source: [Phonon plan](../3-product-and-runtime/2026-12-28-phonon-streaming-plan.md).

## Speed (CPU)

- [x] **S1 Prefill gap to llama.cpp.** 620 tokens 52.4 to 53.3 tok/s against llama.cpp's 59.45 (P2 H, 2026-12-11). 788 tokens 55.8 to 57.2 (P2, 2026-12-25; llama.cpp not run). P1 lists the next steps: an 8-token Q4_K kernel (`DotQ4K_Q8KS_8In`, check its bit-identity test first; P2 does not record it as tried), and tiling the token loop inside row blocks for the routed experts. Q6_K experts were tried in a bench with no clear gain, so the code stays (P2 A). P1 gives no done line for this item; set one before working it. Source: [P1 prefill](2026-12-10-qwen4-cpu-performance-plan.md).
  Done when: verify the 8-token kernel against single-token output, check the routed row-block/token traversal, and record an interleaved 620-token CPU comparison with llama.cpp. Close the speed gap when Stingray reaches at least 90% of llama.cpp prefill speed. Any kernel change must preserve Stingray greedy output. Record any remaining gap if the checks do not meet that line.
  2026-12-29 verification: `DotQ4K_Q8KS_8In` is already used by `MultiTokenMatVec.RunBlock` within row blocks. The kernel bit-identity test passed (1 test), and `MultiTokenMatVecTests` passed 142 tests. The installed llama.cpp builds rejected `qwen4exp`; a fresh CPU build of upstream `7bbd213` loaded it. On the same raw 620-token synthetic prompt, 12 threads, CPU and greedy sampling, three interleaved pairs gave Stingray 53.4/53.1/53.1 tok/s and llama.cpp 54.69/54.12/54.27 tok/s (97.6–98.1%). No kernel changes were made. A separate 32-token run diverged between engines, consistent with the open C2 numerical drift. S1 closes the measured speed gap for this prompt. Cross-engine text parity remains open under C2.
- [ ] **S2 Routed experts in prompt reading.** 5.0 ms per prompt token at 1,309 tokens after P2 A (2026-12-25); 6.4 and 5.7 at 788 and 3,696 tokens. llama.cpp is about 3.7 ms per token at 512 tokens (unrepacked test). Done when, per P2 A: below 5 ms per prompt token at 620 tokens, or A1 to A5 all measured and recorded. Not met yet: A3 was tried and dropped (S3) and A5 is parked (D1). The Q4_K expert kernel lead from P1 (1.4x llama.cpp unrepacked) sits here too. Source: [P2 A](2026-12-11-qwen4-remaining-levers-plan.md), [P1 experts](2026-12-10-qwen4-cpu-performance-plan.md).
  2026-12-29 check: three CPU runs at 620 prompt tokens, 12 threads, measured routed experts at 5.11/5.05/5.21 ms per token. Gate/up was 3.04/3.01/3.10 and down 1.83/1.80/1.88 ms per token. The profiler includes one generated token. The below-5-ms gate remains unmet.
- [x] **S3 A3: bit-identical small-batch tile.** Two weight rows times 4 tokens per pass (`DotQ4K_Q8KS_2Row` exists for one token, `_4In` for one row). Each output must equal `DotQ4K_Q8KS` for its row and token. Keep only if A1's bench and an interleaved 620-token A/B both improve. Low priority since 2026-12-25: the four-input Q4_K product was rewritten on 2026-12-22 (31 to 42 GMAC/s on one core), and the rounded inputs are shared by all experts now. Tested and dropped on 2026-12-29. The two-row/four-input AVX2 kernel matched the existing kernel bit for bit on 512 real Q4_K rows and four inputs. On all 256 gate experts from block 0, five alternating single-thread pairs gave 0.797/0.941/0.866/0.903/0.947x speedup against two existing four-input calls. The microbenchmark gate failed, so the experiment was removed and the model A/B was not run. Source: [P2 A](2026-12-11-qwen4-remaining-levers-plan.md).
- [ ] **S4 Decode (the owner's "the one thing that really matters", 2026-12-11).** At the memory floor since 2026-12-25 (P2 E1, closed): reading the 3.1 GB a token needs takes about 80 ms. Plain decode is about 9.9 tok/s against llama.cpp's 10.8 (P2 E3 and H, tg128). With drafts, 12.7 to 14.4 tok/s (P2 B2b; Auto on since 2026-12-19). What is left is D2, or more tokens per pass. Source: [P1 decode](2026-12-10-qwen4-cpu-performance-plan.md), [P2 E1](2026-12-11-qwen4-remaining-levers-plan.md).
- [ ] **S5 Perplexity of the Q4_K Q8_K setting.** `STINGRAY_Q4E_Q4K_Q8K=1` is off by default and gave no speed difference (decode 8.0 to 8.1 against 8.2). Its perplexity on the fixed model (after b81ce026) is not measured. Source: [P1 decode](2026-12-10-qwen4-cpu-performance-plan.md).
- [ ] **S6 Decode at 33k.** 8.0 tok/s against llama.cpp's 9.0 (P2 H, 2026-12-11), just outside P2 C's "within 10%" line. Compact attention (C2) has been on by default since 2026-12-22 (one run 8.2 to 8.5). Prompt reading at 33k is already ahead of llama-server (45.0 against 38.9, the same day; P1), so that part is closed. Source: [P1 long context](2026-12-10-qwen4-cpu-performance-plan.md), [P2 C](2026-12-11-qwen4-remaining-levers-plan.md).
- [ ] **S7 Fresh llama-server run at 33k, and the 3-round Q8_K retest.** Stopped when the owner needed the PC; rerun on a quiet machine. Part of D7. Source: [P2 H](2026-12-11-qwen4-remaining-levers-plan.md).

## Correctness and accounting

- [ ] **C1 Image token count in `usage.prompt_tokens`.** It counted an image as one token: 48 against llama.cpp's 117, which counts its 70 image tokens (2026-12-11). The single-request path now expands image tokens (`InferenceEngine.cs:1158`), so this may be fixed: measure before closing. Accounting only. Source: [P1 coverage](2026-12-10-qwen4-cpu-performance-plan.md).
- [ ] **C2 Reasoning text drift.** Sometimes differs from llama-server's after the first sentence (numeric drift; same prompt token counts). The tool calls agree. Source: [P1 tool use](2026-12-10-qwen4-cpu-performance-plan.md).
- [ ] **C3 Responses API tools, live check.** Tested against a fake engine only; the live check is pending (STATUS, Qwen4 row). Source: [STATUS](../STATUS.md).

## Speed lessons for other Qwen-family models

Status: Part 3 investigation started 2026-12-28; its results are recorded in the lessons plan through 2026-12-29. Each part ends with keep or drop.

**Part 1: hard disks only (decide D5 first)**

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

**Part 4: shared block for parallel requests (gated on D4 and Part 3)**

- [ ] **L4.1** Owner go-ahead (D4).
- [ ] **L4.2** Write its own plan first: state per sequence, rollback copies, memory accounting, and a row for each case Qwen4 excludes from drafting (`PrepareDrafts`).
- [ ] **L4.3** Move `StepTogether` in `ContinuousBatchingEngine` behind an interface, since today it is tied to the Qwen4 pass. Sampled drafting then comes with `MtpDecoder`.
- [ ] **L4.4** Check tokens and logits are bit-identical to each request alone, with unequal lengths and rejected drafts (as `Qwen4ExpSharedBlockTests`), then a timed comparison with two requests.

Source for all of Part 1 to 4: [lessons plan](2026-12-22-qwen4-lessons-for-other-models-plan.md).

## Images with batching

- [ ] **I1 Step 7b.** Text speed against the build before the batching change, and a picture after a document cache loaded from disk. Source: [images plan](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md).

## Voice (Qwen4 with a voice)

- [ ] **V1 Shorter first piece, by ear.** Built 2026-12-22, not listened to: the first piece, and only that one, may end at a comma, semicolon or colon once it has five words. Browser run with SmolLM2 1.7B: first sound 3.9 s after a question with a long first sentence (5.8 s before) and 3.2 s with a short one (3.4 s before). With Qwen4 this is open. Source: [voice plan, section 1](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md).
- [ ] **V2 Stable speaker between sentences, by ear.** Scored 2026-12-23 with CAM++ speaker vectors: Piper 0.90 and Kokoro 0.89 (the two offered here) pass; Chatterbox 0.85, MeloTTS 0.83 and Orpheus 0.81 are steady too; Bark 0.53, QwenTTS 0.53 and OmniVoice 0.50 are not, when no speaker is given. Not yet judged by ear. Source: [voice plan, section 3](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md).
- [ ] **V3 Five-question conversation, by ear (voice 5.5).** Measured 2026-12-22 over `/v1/realtime`, two runs: first sound 3.7 to 5.8 s after each question once warm (9.6 s on first use); 3.3 s of gaps in 408 s of speech. Not listened to. Done when it holds a five-turn conversation by ear. Source: [voice plan, section 5](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md).
- [ ] **V4 Phonon speaks while the sentence is still being made.** Streaming is built per the Phonon plan. The owner's ear check of that build is pending (D8). The Phonon plan keeps its own open items (0, 5, 6, 7: the five-question check, gaps while Qwen4 writes, five turns with talk-over, and the guide and status). Source: [Phonon plan](../3-product-and-runtime/2026-12-28-phonon-streaming-plan.md).

## Runtime around Qwen4 (outside review, checked 2026-12-29)

Each claim behind these items was checked against the code and docs: [the review notes](2026-12-29-qwen4-open-work-plan-review-notes.md). The review's suggested order is there too; the owner picks the order.

Ordered by effort, quickest first; the further down, the longer the work. IDs are stable. The outside review's own order is in [the review notes](2026-12-29-qwen4-open-work-plan-review-notes.md).

- [ ] **R4 Tool-loop defaults.** `ToolMaxSteps = 8` and `ToolResultMaxChars = 16000` (`OpenTailStingrayServerOptions.cs:357, 369`). Confirm or change them now, and revisit once R1 to R3 change how the loop runs. Effort: small (a decision, then a constant or doc change).
- [ ] **R8 Video token accounting.** `usage.prompt_tokens` counts a Qwen video as one token (`src/OpenTail.Stingray.Engine/InferenceEngine.cs:1149-1158`), while prefill runs every frame. Count the frame tokens, and check the number against the frame layout (`VideoPromptLayout`). Effort: small (count the frame tokens in one place, add a test).
- [ ] **R1 Concurrent tool calls.** The server tool loop runs the calls of one model turn one after another (`src/OpenTail.Stingray.Server/Endpoints/ServerToolLoop.cs:121-124`). Run independent calls concurrently and keep results in call order. The loop's tests use a fake tool source; add a case where two calls overlap. Effort: medium (run independent calls concurrently, keep result order, add tests).
- [ ] **R2 Mixed tool calls.** When a turn asks for both server and client tools, the loop hands everything back to the client (`ServerToolLoop.cs:115-117`). Decide: orchestrate both kinds in one loop, or keep this and document it. Effort: medium (a design decision, then loop code).
- [ ] **R3 Live Orca test.** The loop has been tested only against a fake tool source ([qwen4.md](../models/qwen4.md), tool section). Run it end to end against a live OpenTail Orca server. Effort: medium (set-up work: a live Orca server is needed).
- [ ] **R7 Video in batching mode.** Video needs `STINGRAY_MAX_BATCH=1` ([qwen4.md](../models/qwen4.md), video note). Images already work with batching. Open: video with batching, or a documented limit that the server enforces. Effort: small for an enforced, documented limit; large for batching video itself.
- [ ] **R10 Session rollback and forks.** Qwen4 keeps a snapshot per turn, and recurrent state rolls back only to saved positions. Not checked: whether forks from older checkpoints are refused, and the multi-model branching and error paths. Test the error paths; decide whether forks from older checkpoints are needed. Effort: medium for the error-path tests; large for forks from older checkpoints.
- [ ] **R11 Thinking with a JSON schema.** Refused on chat (`src/OpenTail.Stingray.Server/Endpoints/OpenAiEndpoints.cs:174-180`) and turned off on Responses (`ResponsesEndpoints.cs:130-132`), because the schema holds the output from its first token. Measured 2026-12-17: thinking on gave no output. Open: allow a think block before the constrained answer. Design not started. Effort: large (changes how constrained decoding starts).
- [ ] **R12 Collections at scale.** A collection is read whole into memory and searched by a linear scan (`Collections/CollectionStore.cs`, `CollectionFile.Nearest`). Decide the target library size, and add an index if it is larger. Reranker architecture support: not checked. Effort: medium to large (an index; the target library size decides).
- [ ] **R9 MTP with image, video or audio input.** MTP and DSpark are turned off when a request has any of them (`InferenceEngine.cs:1296`). The [images plan](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md) (step 2) gives the reason: the draft head has no hidden rows for picture tokens. Open: a design that keeps drafts for multimodal requests with identical output, measured. Effort: large (a design, then measured identical output with drafts).
- [ ] **R5 Qwen4 from SafeTensors.** The Qwen4 loader requires a GGUF (`src/OpenTail.Stingray.Engine/Architectures/Qwen4ExpArchitecture.cs:25`). Add a SafeTensors path, then check its output against the GGUF path. Not started; no checkpoint chosen. Effort: large (a new loader and a parity reference).
- [ ] **R6 Long context at 64k to 128k.** One run at 112,622 tokens: about 67.5 minutes of prefill (27.8 tokens a second on average; 36 at 64k), 5.03 GB of state, reload in 37.0 s, planted fact answered ([features plan, 7.4](../done/2026-12-12-qwen4-features-plan.md)). Open: (a) prefill speed at long context; (b) repeat the save and reload on default settings, since the first autoload was refused until the 2026-12-18 change; (c) more than one needle before 128k is called reliable. 256k stays declined (owner, 2026-12-17). 1M is not practical on this 64 GB PC. Effort: very large (prefill speed work; each 128k save and reload takes over an hour).
- [ ] **R13 Vulkan for Qwen4.** No Qwen4 code in the Vulkan project. Not scheduled (see "Not doing"). If reopened, measure on a discrete GPU, since the iGPU does not settle it (CLAUDE.md rule 13). Effort: very large (a new backend, judged on a discrete GPU).

## Not scheduled

- [ ] **N1** Let Qwen4 answer the same 30 collection questions from the collection, to see whether its final answers are right, not only whether the search finds the piece. Owner, 2026-12-25: "not sure I care that much, something for later". Not run. Source: [P2 K](2026-12-11-qwen4-remaining-levers-plan.md).
- [ ] **N2** Longer copy drafts from text outside the conversation, such as the documents of a collection. Untested idea. Source: [handover](2026-12-19-qwen4-speed-handover.md).
- [ ] **N3** Music, sound and video as chat tools; streaming speech recognition with turn detection; PDF, Word and spreadsheet documents with page citations. Ideas only. Source: [P2 K](2026-12-11-qwen4-remaining-levers-plan.md).

## Not doing (carried from P2)

- Vulkan on the iGPU: it shares RAM with the CPU on this machine (CLAUDE.md rule 13).
- OpenBLAS: never (owner directive).
- More bit-identical expert-kernel micro-tweaks beyond A3 and A4: the 2026-12-11 bench showed ggml's own loop order slower in our code (95 against 160 GMAC/s).

## Source map

| Plan | Open items (live) | Closed items | Evidence and history |
|---|---|---|---|
| [CPU performance](2026-12-10-qwen4-cpu-performance-plan.md) | S1, S2, S4, S5, S6, C1, C2 | [done](../done/2026-12-10-qwen4-cpu-performance-plan-completed-items-2026-12.md) | stays |
| [Remaining levers](2026-12-11-qwen4-remaining-levers-plan.md) | S2, S3, S7, D1, D3, N1, N3 | [done](../done/2026-12-11-qwen4-remaining-levers-plan-completed-items-2026-12.md) | stays |
| [Speed handover](2026-12-19-qwen4-speed-handover.md) | D1, D2, N2 | [done](../done/2026-12-19-qwen4-speed-handover-completed-items-2026-12.md) | stays |
| [Speed lessons for other models](2026-12-22-qwen4-lessons-for-other-models-plan.md) | D4, D5, D6, L1.2 to L4.4 | [done](../done/2026-12-22-qwen4-lessons-for-other-models-plan-completed-items-2026-12.md) | stays |
| [Images with batching](../3-product-and-runtime/2026-12-22-qwen4-images-with-batching-plan.md) | I1 | [done](../done/2026-12-22-qwen4-images-with-batching-plan-completed-items-2026-12.md) | stays |
| [Voice](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md) | V1, V2, V3 | [done](../done/2026-12-22-qwen4-voice-plan-completed-items-2026-12.md) | stays |

Open items from the six plans are in [the history file](2026-12-29-qwen4-open-work-plan-history.md), verbatim, so nothing is lost.
