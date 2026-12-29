# Qwen4-35B-A3B CPU performance plan (2026-12-10)

> Finished items moved to [../done/2026-12-10-qwen4-cpu-performance-plan-completed-items-2026-12.md](../done/2026-12-10-qwen4-cpu-performance-plan-completed-items-2026-12.md) on 2026-12-22, and the superseded and done items below it on 2026-12-29. This file keeps the open work.

Goal: Qwen4-35B-A3B (`qwen4exp`, Q4_K_M) on CPU at or past llama.cpp speed, without changing its output.
Owner direction (2026-12-10): performance is the next hill; run the tests in chunks. Qwen 3.8 Flash Next is on the far backlog.

## How it is measured

- Machine: Ryzen 7 5700G (8 cores, 16 threads), 64 GB RAM, no discrete GPU. Model on K:
  (`K:\_other_models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, 30.6 GiB; deleted 2026-12-22, use `E:\_models\llm\qwen\qwen4-bartowski`).
- Stingray: `stingray -m <gguf> -f prompt.txt -n 128 --temp 0 --repeat-penalty 1.0 -g 0 -t 8 --single-turn`.
  The prompt is a 141-token "write a long essay" request. The figures come from the CLI's `Prefill: ... | Decode: ...` line.
- llama.cpp de96f03 (`example\llama.cpp\build\bin`, CPU build): `llama-bench -m <gguf> -p 142 -n 128 -t 8 -r 3 -ngl 0`.
- One engine process at a time, at least 45 GB free RAM. The first run after the model has been evicted is cold
  (page faults from K:), so it is discarded.
- Output check: the run's whole stdout (thinking text included) must be byte-identical to the baseline
  (md5 `4b8479d3a3aad64f45a170629154bfca`). The perplexity check against llama.cpp is in "Accuracy" below.
- Stage profile: `STINGRAY_Q4E_PROFILE=1` prints per-stage times at process exit (opt-in, off by default).

## Accuracy (same day)

- Token ids match llama.cpp after the `qwen4` pre-tokenizer fix (a0d136db).
- On `acc-text-lf.txt` (-c 512), over the same 255 scored targets, llama.cpp gives 4.7630 and Stingray gives 4.8705.

## Baseline (warm, 2026-12-10, before any change)

| Engine | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|
| llama.cpp de96f03 | 45.98 +/- 2.25 | 6.67 +/- 2.41 |
| Stingray 1c0d32de | 5.8 | 6.2 |

Stage profile, warm, two runs (269 tokens each, 160 ms per token):

| Stage | ms/token | Share |
|---|---|---|
| HC mix (hyper-connection low-rank mixes, 80 per token) | 60.7 | 38% |
| Routed MoE (8 of 256 experts) | 37.4 | 23% |
| GDN mixer (30 layers) | 35.1 | 22% |
| QSA mixer (10 layers) | 14.1 | 9% |
| Output logits (per token that needs them) | 6.1 | 4% |
| Shared expert | 4.5 | 3% |
| PLE (warm; 16 rows per token from the 10.7 GiB IQ4_NL table) | 0.8 | 0.5% |

The cold run showed PLE at 164 ms per token. That cost is page faults on the n-gram table, not compute.

### Correction (same day): llama.cpp decode was under-measured

The 6.67 +/- 2.41 tok/s decode figure above came from the K: copy while its pages were not all resident (note the
spread). On the bartowski Q4_K_M (`C:\_models\qwen4-bartowski\Qwen4-35B-A3B-Q4_K_M.gguf`, 34.7 GiB, 41 blocks
including the nextn layer), warm, the owner's standard is llama.cpp at `-t 12`:

| Engine | Threads | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|---|
| llama.cpp de96f03 | 12 | 59.71 +/- 0.24 | 10.40 +/- 0.32 |
| Stingray (layer-major prefill build) | 12 | 15.1 / 15.2 | 7.9 / 7.5 |
| Stingray (layer-major prefill build) | 8 | 14.2 / 14.3 | 7.9 / 8.0 |

So llama.cpp decodes about 30% faster and prefills about 4x faster. The statements below that Stingray decode is
ahead of llama.cpp are withdrawn.

## Items

- [ ] Prefill, remaining gap to llama.cpp (59.7 tok/s at -t 12). Prefill-only profile on bartowski (58.5 ms/token):
  routed MoE 21.3, GDN mixer 14.6, HC mix 11.8, QSA 7.0, shared 2.2. Next: 8-token Q4_K kernel
  (`DotQ4K_Q8KS_8In`, check its bit-identity test first), Q6_K experts (bartowski has some) in MultiTokenMatVec,
  and tiling the token loop inside row blocks for the routed experts.
  Status 2026-12-29: still open. Latest figures: 620 tokens 52.4 to 53.3 tok/s against llama.cpp's 59.45 (P2 H, 2026-12-11); 788 tokens 55.8 to 57.2 (P2, 2026-12-25; llama.cpp not run). P2 A and D cover the small pieces. The Q6_K product was tried in a bench with no clear gain (P2 A). The 8-token Q4_K kernel is not recorded in P2.
- [ ] Decode, remaining gap (llama.cpp 10.4 tok/s at -t 12). Decode-heavy profile (39-token prompt, 200 generated,
  about 105 ms per token): routed experts 29.5 (about 1 G Q4_K weights per token, compute-bound in the Q4_K x Q8KS
  dot: 8 float FMAs per 256-value block against ggml's one), GDN 31 (about 1 GB of Q8_0 per token, near
  bandwidth), HC mix 17.5, logits 10.7, QSA 10, shared 4.
  Status 2026-12-29: see the decode item in the section-by-section list below.
  - [x] Owner decision made into a setting (rule 2026-12-10): `STINGRAY_Q4E_Q4K_Q8K=1` gives Q4_K matvecs with
    ggml's Q8_K activation (`Q4KQ8KKernels`, an instruction-for-instruction port of ggml_vec_dot_q4_K_q8_K).
    Speed shows no difference from the default Q8_KS (decode 8.0-8.1 against 8.2), so the default stays Q8_KS.
    So the routed experts are not limited by the per-32 float FMAs, and the cause of their ~29 ms is still open.
    - [ ] Its perplexity on the fixed model (after b81ce026) is not measured yet.
- Finding (2026-12-10, not a task): prefill kernels are compute-bound. `tools/kernel-bench-cs mt-matvec` at 12 threads, in G multiply-adds per
  second: Q8_0 at 128 tokens 151-195; Q4_K x Q8KS at 128 tokens 79-105, and only 56 at 4 tokens (the routed-expert
  case: about 4 tokens per expert per chunk); Q4_K x Q8_K at 4 tokens 69, at 128 tokens 102-130. llama.cpp uses
  repacked GEMM kernels.

## Section-by-section comparison with llama.cpp (2026-12-11)

Method: llama.cpp's own per-op timings for Qwen4's real graph. `build-ops` (a separate build dir in the local
llama.cpp checkout, same MSVC toolchain, tests on) built `test-export-graph-ops` (exports the unique ops of a
512-token prefill graph and a decode graph from the bartowski file) and `test-backend-ops perf --test-file`
(times each op; `TEST_ARG_HARDWARE_CONCURRENCY=24` gives 12 threads). Not repacked (test buffers are plain), so
llama.cpp's real Q4_K is somewhat faster than shown. ms per prompt token at 512 tokens, ours from
`STINGRAY_Q4E_PROFILE=1` on the 620-token prompt:

| Section | llama.cpp | Stingray | Note |
|---|---|---|---|
| Routed experts | ~3.7 | 8.9 | the lead, see below |
| GDN qkvz + QSA q/k/v projections (Q8_0) | ~4.5 | 4.5 | dense Q8_0 is equal (214 vs 232 G multiply-adds/s) |
| HC mix | ~2 | 3.0 | |
| GDN recurrence | 0.55 | 1.5 | same algorithm (4 passes over each head's 128x128 state per token, heads in parallel) |
| QSA attention + indexer | ~0.3 | 1.1 | llama.cpp: f16 KV flash attention |
| Shared expert | 0.62 | 1.03 | |
| Router (F32 256x2048) | 0.09 | 0.49 | ours is one parallel matvec per token |

- Experts, isolated (`kernel-bench-cs mt-matvec`, one `MatVecGroups` call over 256 experts x 16 tokens, the shape
  llama.cpp timed): Q6_K up 14.5 vs 14.8 ms, Q6_K down 15.1 vs 15.5 ms (equal), Q4_K gate 22-25 vs 16.0 ms (1.4x).
  With a real routing distribution (layer 0: 222 experts, 1 to 136 tokens): gate 29.2, up 20.8, down 18.7 ms. In the
  model the same work takes about 64 (gate+up) + 31 (down) ms per layer per 512 tokens, so about 25 ms per layer is
  lost around the call, not in the kernels. New sub-timers ".. ex alloc+gather/gate/up/silu/down/scatter/combine".
  Not the tail chunk: one 620-token chunk instead of 512+108 gains about 5%.
- Tried in the bench, slower: ggml's loop order (single-token dot in 16x16 row/token tiles), 95 against 160 G/s.
- Absolute speeds drift with machine state: on the afternoon of 2026-12-11 both 4877a0c7 and the current build gave
  36.8-37.7 tok/s on the 620-token prompt (41.5-41.7 that morning). Compare builds only interleaved.
- `STINGRAY_Q4E_MTP=0` skips attaching the in-file MTP head (no speed effect measured: 141-token prompt 29.3-31.5
  without, 30.1 with).

### Leads worked, 2026-12-11 (all bit-identical, text md5 unchanged)

- Result, quiet machine, interleaved: 620-token prompt 40.7-41.4 -> 41.9-42.4 tok/s; 141-token prompt 33.7 -> 35.4.
  Tests: Qwen4Exp* + MultiTokenMatVec + Q4KQ8K 202 total, 0 failed, 6 skipped; GDN kernel tests 41, 0 failed.
- Result: 620-token prompt 44.4-44.8 tok/s (from 41.9-42.4), 141-token 36.5 (from 35.4); text md5 unchanged.
  Profile (ms per token): experts 8.4, mixer projections 5.0, mixer core 3.9, HC 3.3, shared 1.0, PLE 0.6.
- [ ] Next leads: Q4_K expert kernel (1.4x llama.cpp unrepacked; gates are a third of expert work), HC (3.3 vs
  ~2), the remaining expert skew cost, decode.
  Status 2026-12-29: HC is closed (P2 D3, 2026-12-25: no bit-identical lever left). Decode is at the memory floor (P2 E1, 2026-12-25). The expert skew cost: P2 A (2026-12-25) says what was left outside the kernels is gone. Still open here: the Q4_K expert kernel, which P2 A3 (not tried, low priority) and A5 (parked by the owner) cover.
  - HC prefill split (temporary timers, 80 mixes, ms per token): down+inject matmul 1.19 (llama.cpp 0.86), up 0.95
    (0.93), gated collapse 0.43, grouped norm 0.25. Tried, no gain, reverted: splitting small matrices into twice as
    many token groups (down unchanged at 733-769 ms).
- [ ] **Decode (owner, 2026-12-11: "the one thing that really matters").** Start here next time. 9.5-9.9 tok/s at
  15ab41e7 (39-token prompt, 200 generated, -t 12, quiet machine; text md5 301da1b5) against llama.cpp 10.4 (measured
  earlier, slower machine state; re-measure both interleaved). Profile, ms per token: GDN mixer 29.3, routed
  experts 24.7 (router 2.2), HC mix 12.3, logits 10.8, QSA 8.7 (proj 4.5, out 2.0, attend 1.7), shared 4.0, PLE 2.7.
  Decode reads about 1 GB per token at about 40 GB/s; the experts (about 25 GB/s) and the HC mix are the stages
  clearly below memory speed. GDN and logits are near it.
  Status 2026-12-29: the memory floor was measured on 2026-12-25 (P2 E1, closed). Reading the 3.1 GB a token needs takes about 80 ms, and the timed stages take 80.2 ms. Plain decode is about 9.9 tok/s against llama.cpp's 10.8 (P2 E3 and H; tg128). The bit-identical levers are used up. What is left is drafts (P2 B2b; Auto on since 2026-12-19) or a smaller quantization of the GDN and output weights, which changes numbers. That is an owner decision; the 2026-12-19 handover lists it as untried.

## Qwen4 capability coverage (owner request 2026-12-11: "go through all the gaps")

Owner asked whether Stingray covers everything Qwen4 can do; speed work paused for this.

- [ ] Perf, later: the gap widens with context (prefill 0.57x llama.cpp at 8K, 0.51x at 33K; decode 0.79x, 0.69x).
  QSA attention and the indexer are the context-dependent parts; profile at 33K before changing anything.
  Status 2026-12-29: the profile at 33K was done on 2026-12-11 (the long-context section below). The prefill ratios above are superseded: at 33,100 tokens prompt reading went from 25.8 to 45.0 tok/s, against llama-server's 38.9 the same day. Still open: decode at 33K, 8.0 against 9.0 (P2 H, 2026-12-11), just outside P2 C's 10% line. C2 (compact attention) has been on by default since 2026-12-22.
- [x] Images: Qwen4 is multimodal (Qwen/Qwen4-35B-A3B is tagged image-text-to-text). Projector downloaded:
  `C:\_models\qwen4-bartowski\mmproj-Qwen4-35B-A3B-f16.gguf` (bartowski/Qwen4-35B-A3B-GGUF at beca70cf, 899 MB,
  `qwen3vl_merger`). Server with `STINGRAY_MMPROJ`, synthetic 320x224 image (red square left, blue right):
  "The red square is on the left and the blue square is on the right." (llama-server: "The square on the left is red,
  and the one on the right is blue."); a description prompt gives text identical to llama-server's.
  - [ ] `usage.prompt_tokens` counts an image as one token (48 against llama.cpp's 117, which counts its 70 image
    tokens). Accounting only.

## Tool use against llama-server (owner request 2026-12-11: "plenty more to check, carry on")

Same bartowski file, temperature 0, both servers side by side; requests in the scratchpad (`gaps/tools/*.json`).

| Case | llama-server | Stingray before | Stingray now |
|---|---|---|---|
| Two calls in one turn (Paris and Tokyo), plain and streamed | both calls | both calls | both calls |
| Code argument with quotes, backslashes and newlines | correct | identical | identical |
| Nested array/object arguments | typed JSON | JSON strings (`"attendees":"[...]"`) | typed, identical to llama-server |
| Integer and boolean arguments | typed | strings; `True` refused as invalid | typed (`"days":3`, `"private":true`) |
| `tool_choice: "required"` on "Hello" | ignored (300 tokens of chat) | forced call | forced call |
| `"required"` with thinking on | not run | call inside the reasoning, no tool_calls | thinks, then calls |
| `tool_choice` naming `get_time` for a weather question | `get_time` | `get_weather` (ignored) | `get_time`, thinking on or off |
| `tool_choice: "none"` | raw `<tool_call>` markup as content | still called the tool | plain answer, no call |
| Anthropic `tool_choice` `any` / `tool` | not run | refused with 400 | forced call / named tool |
| 6-turn coding agent loop (fix a failing test) | fixed, 36.5 s | re-prefilled every turn | fixed, 38.9 s, 2,803 prompt tokens reused |

- [ ] Reasoning text sometimes differs from llama-server's after the first sentence (numeric drift, same prompt
  token counts); the calls agree.

## Long context: the sparse-attention selection (2026-12-11, evening)

Profile at 33k on the current build (`STINGRAY_Q4E_PROFILE=1`): the QSA mixer took 22 of 39 ms per prompt token,
about 11 of them in the indexer scoring and top-k selection, which ran serially per token inside the layer-major
chunk. `Qwen4ExpQsa.SelectTopKPools` was a partial selection sort: 512 passes over every pool (8,192 at 33k).

- Result, CLI, quiet machine, md5 unchanged: 8,200-token prompt 43.6 -> 50.8 tok/s (llama-server 52.4), decode at
  8.2k 8.2 -> 8.4; 33,100-token prompt 25.8 -> 45.0 tok/s (llama-server 38.9), decode at 33k 6.3 -> 7.3 (llama
  9.0). QSA mixer at 33k 22.1 -> 7.1 ms per token.
- [ ] Expert layers (routed MoE 6.5-7.5 ms per prompt token against llama.cpp's ~3.7): next.
  Status 2026-12-29: 5.0 ms per prompt token at 1,309 tokens after P2 A (2026-12-25), and 6.4 and 5.7 at 788 and 3,696 tokens (P2, 2026-12-25). The test in P2 A (below 5 ms at 620 tokens, or A1 to A5 all measured) is not met: A3 is not tried and A5 is parked.
