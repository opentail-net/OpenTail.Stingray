# Completed items split from 2026-12-10-qwen4-cpu-performance-plan.md (2026-12-22)

Finished items moved word for word out of [../4-performance/2026-12-10-qwen4-cpu-performance-plan.md](../4-performance/2026-12-10-qwen4-cpu-performance-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Items

- [x] Prefill skips the output projection for every token except the last. 5.8 -> 6.2 tok/s prefill; output identical.

- [x] Opt-in stage profiler (`STINGRAY_Q4E_PROFILE=1`).

- [x] HC mix: the low-rank down/up projections ran single-threaded F32 dot loops over weights dequantised to F32
  (about 16 MB read per mix). The rows are now split across threads, keeping each row's dot and each output's
  summation order, so the result stays bit-identical (unit test `GatedResidual_Mix_Parallel_IsBitIdenticalToSerialReference`).
  Measured, two warm runs each: prefill 6.2 -> 7.1/7.2 tok/s, decode 6.2 -> 7.3/7.3 tok/s, HC mix 60.7 -> 38.3 ms per
  token, output md5 unchanged.

- [x] HC mix numerics: `RoundActivations` rounded to the Q8 grid for every HC tensor, including the BF16 ones.
  The stored-weight path fixed this.

- [x] HC mix on the stored Q8_0/BF16 weights (`Qwen4ExpGatedResidual.MixStored`), with the activation rounded as
  ggml does per weight type: Q8_0 blocks for Q8_0, BF16 for BF16. `STINGRAY_Q4E_HC_F32=1` restores the F32 path
  for A/B runs. Warm run: prefill 7.8 tok/s, decode 8.1 tok/s, HC mix 38.3 -> 22.7 ms per token.
  This also closed the accuracy gap. On the same 255 targets, with 0 token mismatches, llama.cpp scores 4.7630,
  Stingray before this change 4.8705 and Stingray now **4.7517** (mean per-token NLL difference -0.0024, median 0).
  The old path rounded the activations of the BF16 `hc_ffn_*` / `output_hc_*` matmuls to the Q8 grid. Greedy text
  changes slightly: one word in the thinking, and the plan list diverges at line 8.
  New baseline md5 `876fcc5353b78e4df50adcbb206c8a42`.

- [x] Layer-major prefill (`Qwen4ExpForwardPass.PrefillLayerMajor`, chunks of 128, `STINGRAY_Q4E_PREFILL_CHUNK`).
  The HC mixes, the mixer input and output projections, and the routed and shared experts run for the whole chunk
  through `MultiTokenMatVec`. That kernel uses the same per-row dot kernels as `SimdKernels.MatVec`, so the result
  is bit-identical to token-by-token prefill (36+ bit-identity unit tests). The GDN recurrence, QSA attention and PLE
  stay per token. Routed experts run in parallel across experts; an A/B over three runs gave routed-MoE time
  3.3-5.8 s parallel against 6.0-7.5 s serial. `STINGRAY_Q4E_PREFILL_TOKEN=1` restores token-by-token prefill.
  The batching adapter (server path) uses it through `PrefillSequence`.
  - K: copy, -t 8: prefill 7.8 -> 15.9 tok/s, text md5 unchanged.
  - With the 4-token dot kernels (`DotQ8_0_Q8_0_4In`, `DotQ4K_Q8KS_4In`, both pinned bit-identical to the single dot),
    bartowski at -t 12: prefill 15.2 -> 17.7 / 20.7 / 19.3 tok/s, text unchanged. Another session's `dotnet test`
    (4 testhost processes) was running during these runs, so the figures are noisy.
  - Kernel coding (MultiTokenMatVec and its tests) was delegated to a Haiku coder, and its diff was reviewed.
    The forward-pass restructure was written in the main session, because it needed the bit-exactness context.

- [x] Tried, no gain, removed: decode MoE with all experts' gate/up in one dispatch and the downs in another (24 -> 2
  or 3 dispatches per layer). Bit-identical, but decode stayed at 7.5-8.0 tok/s on bartowski. `STINGRAY_CPU_POOL=spin`:
  8.2 against about 7.9, within noise. Decode is not limited by dispatch overhead.

- [x] MultiTokenMatVec: Q6_K and the 8-token Q4_K dot (d4c07bf3). Prefill 21.0 / 20.5 tok/s, text unchanged.

- [x] QSA attention heads in parallel; score rows moved off the stack, which also fixes a stack overflow at long
  context (4c13d607). QSA attention 5.5 -> 2.4 ms per token; decode 8.0 -> 8.6-8.8 tok/s; text unchanged.

> under: - [ ] Decode, remaining gap (llama.cpp 10.4 tok/s at -t 12). Decode-heavy profile (39-token prompt, 200 generated,

  - [x] HC mix: GatedCollapse split across threads, bit-identical (default text unchanged).

- [x] Decode experts in one parallel pass (`MultiTokenMatVec.MatVecMany`, 32-row blocks; 18cc6f1a). Isolated
  (`tools/kernel-bench-cs moe-decode`): 22 -> 33.5 GB/s. In the model: expert stage 27.5-29.7 -> 23.0-25.8 ms per
  token, decode +3%. Spin pool tried again: slower prefill, no decode gain.

- [x] Decode HC mix: down and inject rows fused into one matvec (77bfd25e): HC 15.8 -> 14.4 ms per token.

- [x] Decode GDN: qkv and gate fused into one matvec (b7eb17af): GDN 33.5 -> 31.4 ms; decode 9.2-9.5 tok/s.

- [x] Prefill HC mix: per-token stages run as one parallel pass over the chunk (4052c40d): HC 11.8 -> 6.9 ms per
  token; prefill-only total 58.5 -> 43 ms per token (prefill 23.6 / 22.8 tok/s).

- [x] Q4_K activation default decided from data: keep Q8_KS. With `STINGRAY_Q4E_Q4K_Q8K=1` on the fixed model,
  perplexity is 4.7245 against 4.7136 for Q8_KS (llama.cpp 4.7031); prefill shows no clear difference over 3
  interleaved rounds; decode is slightly slower (8.8-9.1 against 9.1-9.4).

- [x] Prefill sub-stage profile (". lm mixer proj/core/out", ". moe router/experts"): routed experts 15.0, mixer
  per-token core 8.6, HC mix 6.9, batched projections 6.3, output projections 2.7, shared 2.3, router 1.25 ms/token.

- [x] GDN recurrence per chunk: heads in parallel, tokens in order per head (`GdnKernels.GdnRecurrenceChunk`,
  sharing `GdnHeadStep` with the per-token kernel), one dispatch per layer per chunk instead of one per token.
  Bit-identical (unit test on outputs and final state; real text unchanged, and token prefill = layer-major prefill).
  GDN prefill stage 13.8 -> 11.6 ms per token.

- [x] Tried, no gain, not kept: shared-expert gate and up in one `MatVecMany` pass (shared stage 4.4-4.55 ms per token
  both ways, decode unchanged).

> under: - [ ] Remaining gap after this round (bartowski, -t 12): prefill 22-28 against 60 tok/s, decode 9.2-9.6 against 10.4.

  - [x] Tried, no gain, not kept: a bit-identical Q8_0 2-row x 4-token kernel (shared weight and activation loads).
    `mt-matvec`, 5 interleaved runs: 12288x2048 203.8 -> 209.1, 2048x4096 149.4 -> 143.2 G multiply-adds per second,
    inside the run-to-run spread (173-234). On this Zen 3 part (no VNNI) the per-output vector work (sign, two
    multiply-add-adjacent, convert, FMA) is the limit, and sharing loads does not reduce it. A real gain needs less
    work per multiply-add (llama.cpp's repacked kernels), which a bit-identical port cannot get.
    Decision needed later (owner): whether prefill may use a faster kernel that is not bit-identical to decode. Decode: the experts (~23 ms, ~25 GB/s) and the HC

- [x] Prefill chunk default 128 -> 512. On a 620-token prompt: 128 gives 24.2 / 26.2 tok/s, 512 gives 27.8-28.2, 1024
  gives 29.1 / 29.3, with identical text. Larger chunks give each routed expert more tokens per pass.

- [x] **Accuracy bug on the bartowski file, fixed (b81ce026).** Stingray ran the in-file MTP block (blk.40,
  block_count 41, nextn_predict_layers 1) as a 41st trunk layer. Perplexity was 13.69 against llama.cpp's 4.7031.
  After the fix (trunk = block_count - nextn_predict_layers, as llama.cpp's n_layer()) it is 4.7136, with 0 token
  mismatches and a median per-token difference of 0. Earlier bartowski Stingray timings therefore ran one layer
  too many. After the fix, -t 12: prefill 23.3 / 22.1, decode 8.7 / 8.5 tok/s.

- [x] Prefill round 3, 2026-12-11: serial per-token work moved into parallel passes, all bit-identical. 620-token
  prompt, -t 12, quiet machine: 31.0 / 30.7 -> 41.7 / 41.5 tok/s; 141-token prompt 25.5 -> 31.7-32.8 tok/s. Text md5
  unchanged on all three prompts (2ac83115, a69d6308, 301da1b5). Prefill-only profile 32.8 -> 24.9 ms per token.
  - GDN chunk prep (conv, SiLU, L2 norms, tiling) over tokens in parallel, each token's conv read from its own input
    window (`GdnKernels.Conv1dStepFromWindow`): 1.52 -> 0.23 ms per token. New sub-stages ". gdn prep" and
    ". gdn recurrence" in the profiler.
  - QSA attention for the whole chunk in one pass over (token, head) pairs (`QsaAttendChunk`, shared per-head code
    `QsaAttendHead` with decode; selection as a bool mask instead of a HashSet; value sum vectorised as multiply then
    add, no FMA): attend 2.95 -> 1.1 ms per token. `STINGRAY_Q4E_QSA_CHUNK=0` restores per-token attention.
  - `MultiTokenMatVec.MatVec` quantizes the tokens' activations in parallel (was serial on the calling thread, millions
    of values per call at 512 tokens), and runs non-blocked types (F32 `ssm_beta_alpha`) per token concurrently.
  - Batched HC mix: down and inject fused into one 260-row matvec, as decode; SiLU over tokens in parallel. HC mix
    5.8 -> 3.0 ms per token.
  - Router, MoE output accumulation, shared-expert SiLU and gating, and HC combine over tokens in parallel; combine's
    stream update vectorised (multiply then add). Router 0.76 -> 0.49, shared 1.44 -> 1.03, combine 0.37 -> 0.13 ms.
  - Prefill experts scheduled as row blocks of all experts in one pass (`MultiTokenMatVec.MatVecGroups`, busiest
    experts first) instead of one expert per worker. Gain within noise (40.5 against 40.2 tok/s with
    `STINGRAY_Q4E_MOE_GROUPS=0`); kept because it removes the tail where one busy expert holds the pass.
  - Kernel speeds at 12 threads (`mt-matvec 64`, now with Q6_K cases): Q8_0 200-232, Q4_K 130-144 (16 tokens 121),
    Q6_K 198-206 (16 tokens 147-172) G multiply-adds per second. Earlier lower figures were taken with another
    session's tests running.
  - llama.cpp on AVX2 repacks only Q4_K (also Q4_0, IQ4_NL, MXFP4); its Q6_K and Q8_0 use the plain row dot and
    tinyBLAS (checked in ggml-cpu/repack.cpp `ggml_repack_get_optimal_repack_type`). A Q4_K repack would only touch
    the expert gates, about a third of the expert multiply-adds.

- [x] Jinja `sort` (2026-12-11): it compared every value as text (10 before 9) and its argument form
  (`sort(attribute='position')`, which the Qwen4 template uses to put tool results back in call order) was a no-op.
  Now a stable Jinja sort with reverse, case_sensitive and attribute (`JinjaSortFilterTests`).

> from: ### Leads worked, 2026-12-11 (all bit-identical, text md5 unchanged)

- [x] Expert overhead: prefill MoE buffers (gathered, gate, up, down, scatter target, shared expert) reused across
  layers instead of fresh 10-30 MB arrays, and `MultiTokenMatVec` keeps one grow-only activation scratch per calling
  thread instead of a native allocation per call. Gather 0.85 -> 0.14 ms per token. With the real mmapped expert
  weights and real routing counts the kernel calls alone account for most of the rest (bench: Q6_K up 23.5, down
  20.6, Q4_K gate 29.3 ms per layer per 512 tokens; `MT_GGUF` in `mt-matvec`).

- [x] GDN recurrence: the head step's per-row `TensorPrimitives` calls (512 calls of 128 elements per head and token)
  replaced by two fused passes tiled over 32 columns, each element multiply then add as before
  (`GdnRecurrenceChunkTests.Chunk_MatchesThePreviousTensorPrimitivesStep_BitForBit` keeps the old step as reference).
  1.50 -> 0.78 ms per prefill token (llama.cpp 0.55). Shared with the decode step of every GDN model.

- [x] QSA chunk attention per (token, KV head): the 8 query heads sharing a KV head read each key and value once
  (`QsaAttendKvGroup`; same Dot calls, softmax and accumulation per head). 1.15 -> 0.71 ms per token (93029d03).

- [x] F32 router: `SimdKernels.MatVecF32Multi` runs 16-token blocks against each row chunk of MatVecF32's own
  partition (bit-identical, `MatVecF32MultiTests`). 0.57 -> 0.33 ms per token (93029d03).

- [x] `MultiTokenMatVec.MatVec` also splits tokens when a matrix has few row blocks (HC down_inject 260 rows = 17
  blocks; shared expert, QSA k/v, indexer). HC 3.6 -> 3.3, shared 1.06 -> 0.98 ms per token.

- [x] Mixer-side chunk buffers pooled (`ChunkBuf` slots: input projections, GDN q/k/v/out/conv, QSA attention,
  deferred output, mixer output), as done for the MoE: 620-token prompt 43.6-44.5 -> 46.2-46.8 tok/s interleaved
  against 15ab41e7. Mixer core 3.9 -> 3.3, projections 5.0 -> 4.5 ms per token.

- [x] PLE in layer-major prefill: n-gram gathers per token in order, then `ple_key` (17 MB) and `ple_value` (4 MB)
  for the whole chunk (MultiTokenMatVec, as MatVec per token), then gate/conv/residual per token. Before, the 21 MB
  were read once per token. PLE 0.55 -> 0.25 ms per token. Both changes together, interleaved A/B against 15ab41e7:
  620-token prompt 44.3-44.8 -> 47.4-47.7 tok/s, 141-token 36.7-37.3 -> 40.3-40.9; text md5 unchanged. Qwen4Exp*
  tests 111 total, 0 failed, 6 skipped.

> from: ## Qwen4 capability coverage (owner request 2026-12-11: "go through all the gaps")

- [x] Chat template against llama.cpp: `stingray show-template --request <file>` renders a llama-server
  /apply-template body (messages, tools, chat_template_kwargs). On the bartowski file, 8 requests render
  byte-identical to llama.cpp's /apply-template: plain, system + enable_thinking false, reasoning_effort low and
  xhigh, tools, a tool-call history with out-of-order results, preserve_thinking false, developer role with text
  parts, multi-turn with reasoning.

- [x] Server (`/v1/chat/completions`), found and fixed:
  - `chat_template_kwargs` and top-level `reasoning_effort` reach the template (Qwen4: xhigh, high, low, off). Without
    an explicit enable_thinking, the effort sets it ("off" or "none" is off), so the template's conflict check passes.
  - Tool results keep `tool_call_id` (the template matched none, so results stayed in arrival order).
  - Tool-call `arguments` strings are parsed to objects when the template needs objects (the Qwen4 template raises on
    a string, so any request with tool-call history failed). Detected by a probe render at load
    (`ChatTemplateRenderer.RequiresObjectArguments`), as llama.cpp detects template capabilities.
  - A template that renders `reasoning_content` itself (probe: `ReadsReasoningContent`) gets the client's reasoning
    as that field, not pasted into the content as a `<think>` block it would wrap again.
  - `/v1/messages` (Anthropic) got the same three fixes: tool_use input as an object when the template needs one, the
    tool_use id on the call and on the result (tool_call_id), thinking blocks as reasoning_content.
  - Tests: `Qwen4TemplateRequestTests` (7), fast server suite 724 total, 0 failed, 2 skipped.

- [x] End to end on the bartowski file, temperature 0, Stingray server against llama-server: tool call
  (get_weather {"city":"Paris"}), reasoning_effort low ("391", reasoning "17*23 = 391."), no-thinking ("Paris")
  give identical messages and identical prompt token counts. The tool-result follow-up has the same prompt token
  count (356) but a different greedy answer. Stingray gives byte-identical output for that request with the results
  in or out of order, so its prompt is the sorted one; the difference from llama.cpp is taken to be numeric drift over a longer
  answer. Not yet checked: llama.cpp's answer with the results pre-sorted (would confirm the same prompt).

- [x] Sampling: the GGUF's `general.sampling.*` (bartowski: temp 1, top_k 20, top_p 0.95, the card's thinking
  preset) now apply to every sampler the user did not set, as llama.cpp does (`ModelSamplingDefaults`). CLI: flags
  not on the command line; server: `Sampling` values still at built-in defaults (`Sampling.UseModelDefaults`, default
  true). The card's non-thinking preset (temp 0.7, top_p 0.8, presence penalty 1.5) is not in the file; clients set it.

- [x] Jinja whitespace: `{{ x }} {% endfor %}` dropped the space before the block tag, because a whitespace-only
  text between two tags was taken for a line start. lstrip_blocks now decides on the source text (start of line or
  of the template), as Python Jinja does (`JinjaLstripBlocksTests`). The 8 Qwen4 renders still match llama.cpp
  byte for byte; template tests 101, Cli 785, Server.Fast 724, all 0 failed.

- [x] Long context, needle test (a fact planted mid-document, asked at the end; --no-thinking, temperature 0):
  - 8,201 tokens: both engines answer "The vault access code is **48213**, and the vault is behind the **blue door**."
    (identical text). Stingray prefill 29.7, decode 7.7 tok/s, peak working set about 21 GB; llama.cpp 52.4 / 9.8.
  - 33,101 tokens (same token count in both): both find it; wording differs ("According to the document" against
    "According to the text"). Stingray prefill 19.7, decode 6.2 tok/s, peak private memory 3.3 GB; llama.cpp 38.9 / 9.0.
  - llama.cpp also sorts tool results by call id (its answer for in-order and out-of-order results is identical), so
    the earlier tool-follow-up difference was numeric drift, not a prompt difference.

- [x] Video: server, ffmpeg on PATH, a 3-second clip of a red square moving right: "A red square moves from the left
  to the right of the screen." (llama-server: "A red square moves from the left side of the screen to the right
  side."). llama.cpp's prompt is 268 tokens; its frame sampling may differ from Stingray's (4 fps, 224 px).

- [x] MTP: the in-file head (blk.40 nextn) was never attached outside tests, so `--spec-type mtp` failed on the
  bartowski file. Now attached at load (`Qwen4ExpArchitecture.AttachInFileMtpHead`; `Qwen4ExpMtpHead.Load` takes the
  hyperparameters for the merged down/inject layout). 200 tokens, greedy: text identical to plain decoding, 68% of
  drafts accepted, but 7.9-8.0 against 9.3-9.4 tok/s plain. So SpecType.Auto leaves it off for qwen4exp
  (`IForwardPass.MtpAutoEligible`; `STINGRAY_Q4E_MTP_AUTO=1` turns Auto on), and it runs with `--spec-type mtp`.

> from: ## Tool use against llama-server (owner request 2026-12-11: "plenty more to check, carry on")

- [x] Argument types: `ToolCallArgumentCoercion` (Core/Grammar) converts XML parameter text to the schema's type
  (integer, number, boolean in any letter case, null, array, object, recursively); text that does not read as the
  type is left for the validator to report. Applied before validation in both endpoints, streaming and not.

- [x] `tool_choice`: named choice forces the marker and pins the name (`ForcedToolCallConstraint` continuations,
  `IToolCallAdapter.NamedCallContinuations`), only the named tool counts as declared. `"none"` bans the open marker
  (`BannedTokenConstraint`). On a prompt that opens a reasoning block, forcing waits for `</think>` (and a call the
  model opens from inside the reasoning counts). Anthropic `any`/`tool` map onto the same mechanism.

- [x] Prompt reuse across turns: `Qwen4ExpForwardPass` now implements the engine's snapshot hook (`SupportsSnapshot`,
  `CaptureSnapshot`, `SnapshotLength`, `TruncateTo(SnapshotLength)` restores). The engine already snapshots at the
  canonical-history boundary; Qwen4 just never answered. Synthetic test: restore and replay gives bit-identical
  logits. CLI text md5 unchanged (a69d6308, 2ac83115).

- [x] Streamed arguments: `StreamToolArguments` server option (`STINGRAY_STREAM_TOOL_ARGUMENTS=1`), default off.
  `XmlToolCallArgumentStreamer` (Core/Grammar) sends the call's name and id once `<function=NAME>` is read, then
  argument JSON as it becomes certain (string values as written; typed values when their `</parameter>` settles);
  the whole call is still parsed, coerced and validated at the close and the rest is sent then. OpenAI fragments
  and Anthropic `input_json_delta`. Off by default because an invalid call then shows as a started call followed
  by the `invalid_tool_call` event (owner decision D3 sent the error alone); the name is checked before anything
  goes out. Live, Qwen4, 2026-12-11: a 1,036-character `write_file` arrived in 302 OpenAI deltas over 54 s and
  parsed; Anthropic 257 `input_json_delta` events, block closed, `stop_reason` `tool_use`.

- [x] Reused prompt tokens in usage: OpenAI `prompt_tokens_details.cached_tokens` (plain and streamed with
  `include_usage`), Anthropic `cache_read_input_tokens` with `input_tokens` now counting only the processed
  tokens, as Anthropic's API does. Live: the second turn of the `write_file` exchange reported 217 cached of 607,
  matching `/metrics`.

- [x] The previous reply is reused too. Before, only the conversation up to the previous user turn was (217 of
  607 above), so each turn processed the model's last reply again. Now a second snapshot
  (`IForwardPass.ContinuationSnapshotLength` / `CaptureContinuationSnapshot`, implemented by `Qwen4ExpForwardPass`)
  is taken at the end of each reply on the canonical path. The engine restores it when the next prompt repeats the
  reply's exact tokens, otherwise it uses the boundary snapshot as before. Live, 2026-12-11: the `write_file`
  second turn reused 585 of 601 (was 217). The 6-turn agent loop, same trajectory, took 37.7 s (was 38.9 s;
  llama-server 36.5 s over 5 turns); each turn now processes 14 to 86 new tokens, in line with llama-server. Not
  done for the MTP and DSpark decode paths, which keep their own end-of-decode snapshot.

> from: ## Long context: the sparse-attention selection (2026-12-11, evening)

- [x] Exact threshold selection: the cut score from one sort of a copy; the old selection sort
  (`SelectTopKPoolsBySelectionSort`) still runs when ties straddle the cut or a score is NaN, since its tie choice
  depends on its swap order. Theory test against the old one: continuous, tied, mostly-zero and NaN scores.

- [x] Scoring and selection deferred to `QsaAttendChunk` and run for every token of the chunk in parallel
  (`BuildQsaSelection`); each reads only the pools that existed at its token. Pool buffers moved off the stack
  (2 MB at the model's 1M context).

- [x] Decode at long context: the per-token scoring still runs on one thread in decode (one token, 8,192 pools at
  33k). Splitting the pool range across threads is bit-identical. Done as lever C1 (`BuildQsaSelection(parallelScores:
  true)` from 2,048 pools; levers plan 0.1, 7.3 -> 8.1 tok/s at 33k); box closed 2026-12-19 after checking the code.

---

## Appended 2026-12-29

> from: ## Items (superseded: these numbers predate P2 "Where we stand" and its 2026-12-25 reading; box ticked on the move)

- [x] Remaining gap after this round (bartowski, -t 12): prefill 22-28 against 60 tok/s, decode 9.2-9.6 against 10.4.
  Prefill is compute-bound in the per-row dot kernels.
  mix (~14 ms, ~24 GB/s) are the only stages clearly below memory speed.

> from: ## Items (done: the decode profile is in the section-by-section list of the plan; P2 E1 and E2 closed the lever question on 2026-12-25)

- [x] GDN mixer and routed MoE decode: profile the parts (projection matvecs against the recurrence and scalar
  loops) before changing anything.

---

## Appended 2026-12-29 (from 2026-12-10-qwen4-cpu-performance-plan.md)

> from: Items

  - [x] Owner decision made into a setting (rule 2026-12-10): `STINGRAY_Q4E_Q4K_Q8K=1` gives Q4_K matvecs with
    ggml's Q8_K activation (`Q4KQ8KKernels`, an instruction-for-instruction port of ggml_vec_dot_q4_K_q8_K).
    Speed shows no difference from the default Q8_KS (decode 8.0-8.1 against 8.2), so the default stays Q8_KS.
    So the routed experts are not limited by the per-32 float FMAs, and the cause of their ~29 ms is still open.

> from: Qwen4 capability coverage (owner request 2026-12-11: "go through all the gaps")

- [x] Images: Qwen4 is multimodal (Qwen/Qwen4-35B-A3B is tagged image-text-to-text). Projector downloaded:
  `C:\_models\qwen4-bartowski\mmproj-Qwen4-35B-A3B-f16.gguf` (bartowski/Qwen4-35B-A3B-GGUF at beca70cf, 899 MB,
  `qwen3vl_merger`). Server with `STINGRAY_MMPROJ`, synthetic 320x224 image (red square left, blue right):
  "The red square is on the left and the blue square is on the right." (llama-server: "The square on the left is red,
  and the one on the right is blue."); a description prompt gives text identical to llama-server's.
