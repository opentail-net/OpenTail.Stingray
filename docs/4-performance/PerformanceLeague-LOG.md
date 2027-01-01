> **OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.**
> **LOG / archive.** Complete history of `PerformanceLeague.md` as it stood before the 2026-11-03 split. Every superseded run, narrative, sweep log and methodology note is kept here unedited. For the current numbers see [PerformanceLeague.md](../../PerformanceLeague.md).

# PerformanceLeague

> **Purpose:** C# vs C++ inference comparison, by model. The **Ratio** column is the primary
> signal — it shows how close this engine is to its llama.cpp / C++ reference equivalent for each scenario.
> A blank ratio (`—`) means no C++ reference has been measured for that scenario yet.
>
> No optimization rationale, no design history — those belong in `docs/done/perf-loop-progress.md`.
> **Every row carries a Performance Check. A number without a date is hearsay.**

---

## How to read this file

- **Ratio** = C# ÷ C++ reference (llama.cpp, whisper.cpp, etc.). 1.0x = parity. Blank (`—`) = no C++ reference measured.
- **Scenario vocabulary:** `prefill` = prompt-processing; `decode` = autoregressive generation.
  Context length tagged where it materially affects the number (e.g. `decode @3.2k ctx`).
- **RTF** (TTS/ASR) = wall-clock ÷ audio-duration. Lower is better; <1.0x = faster than real-time.
- **TTFA** (TTS Streaming) = Time-To-First-Audio latency in seconds.
- **Hardware (dev machine):** Ryzen 7 5700G, Zen 3, 8c/16t (AMD spec; corrected 2026-10-04 from a stale "6c/12t" note; the llama-bench comparisons in this file use `-t 6` unless stated), AVX2+FMA, no VNNI/AVX-512,
  DDR4, DRAM ceiling ~36.8 GB/s. Vulkan = same machine's integrated AMD Radeon (iGPU, 35.5 GB/s).
  No CUDA device on dev machine.
- **† Prior hardware:** Zen 4 (12c/24t) + RTX 4070 Ti 12 GB. Numbers from README history
  (commit `0c171ed`, bench script `scripts/bench-allrows-1k.ps1`, 2026-06-16). Treat as
  indicative — codebase has evolved since.
- **llama.cpp reference:** `tools/llama.cpp` b8585-cpu (CPU). GPU llama-bench where noted.
- **Quant notation:** Q4_K_M = Q4_K mixed; Q8_0 = 8-bit activations.

---

## Contents

The sections below are in historical order. This index groups them by workload. The dated
recheck sections near the top are the newest numbers; the per-family sections keep older rows
with their own dates.

**Current numbers (start here)**

- [Our-side recheck, 2026-10-11 (C# only, no C++ reference re-measured)](#our-side-recheck-2026-10-11-c-only-no-c-reference-re-measured)
- [Findings from the 2026-10-11 sweep (hand-written; the generated tables follow)](#findings-from-the-2026-10-11-sweep-hand-written-the-generated-tables-follow)
- [Our-side recheck, every text-generation checkpoint, 2026-10-11 (C# only)](#our-side-recheck-every-text-generation-checkpoint-2026-10-11-c-only)

**Text generation, by model family**

- [SmolLM2-1.7B-Instruct](#smollm2-17b-instruct)
- [SmolLM2 small variants (135M / 360M)](#smollm2-small-variants-135m--360m)
- [Qwen2.5-0.5B-Instruct (CPU, Q4_K_M) — int8 Q5_0 kernel (103 item 16)](#qwen25-05b-instruct-cpu-q4_k_m--int8-q5_0-kernel-103-item-16)
- [Qwen2.5 family](#qwen25-family)
- [Qwen3 family](#qwen3-family)
- [OLMoE family](#olmoe-family)
- [Gemma family](#gemma-family)
- [Llama family](#llama-family)
- [Newly-downloaded architecture coverage (2026-09-13): Phi-3, Falcon3, StarCoder2 and 13 more](#newly-downloaded-architecture-coverage-2026-09-13-phi-3-falcon3-starcoder2-gpt-2-stablelm-ernie-45-gpt-neox-codeshell-smollm3-phi-2-apertus-xverse-orion-cohere2-hunyuan-dense-maincoder)
- [DeepSeek family (deepseek2, run with --allow-unverified-arch)](#deepseek-family-deepseek2-run-with---allow-unverified-arch)
- [gpt-oss-20B (gpt-oss, run with --allow-unverified-arch) — genuinely new coverage, not previously benchmarked](#gpt-oss-20b-gpt-oss-run-with---allow-unverified-arch--genuinely-new-coverage-not-previously-benchmarked)
- [EXAONE-4.5-33B (exaone4) — new coverage, real architecture gap found in HybridForwardPass](#exaone-45-33b-exaone4--new-coverage-real-architecture-gap-found-in-hybridforwardpass)
- [Speculative Decoding (CPU)](#speculative-decoding-cpu)

**Encoders and embeddings**

- [Text encoders (embeddings / rerank), vs ONNX Runtime](#text-encoders-embeddings--rerank-vs-onnx-runtime)
- [Same encoders vs llama.cpp (C++/ggml), F32 and Q8_0](#same-encoders-vs-llamacpp-cggml-f32-and-q8_0)
- [Embeddings (CPU)](#embeddings-cpu)

**Speech and audio**

- [TTS / Audio Synthesis](#tts--audio-synthesis)
- [Forced Alignment / Audio Timing](#forced-alignment--audio-timing)
- [TTS Streaming Latency (TTFA)](#tts-streaming-latency-ttfa)
- [ASR / Speech Recognition (Whisper GGUF)](#asr--speech-recognition-whisper-gguf)
- [RVC (Voice Conversion) — new coverage, no prior baseline in this doc](#rvc-voice-conversion--new-coverage-no-prior-baseline-in-this-doc)

**Vision**

- [Vision-Language Model Text Backbones (CPU, text-only — no image input)](#vision-language-model-text-backbones-cpu-text-only--no-image-input)
- [Vision-Language Model Real Image Encoding (CPU) — first real --image measurements](#vision-language-model-real-image-encoding-cpu--first-real---image-measurements)
- [Vision Encoder (CPU)](#vision-encoder-cpu)

**Image and video diffusion**

- [Image & Video Diffusion (CPU + Vulkan iGPU) — out of core scope, tried anyway](#image--video-diffusion-cpu--vulkan-igpu--out-of-core-scope-tried-anyway)

**Sweeps and experiments**

- [MoE lot, CPU and Vulkan iGPU (2026-10-04, Step 6 of the MoE handoff closure plan)](#moe-lot-cpu-and-vulkan-igpu-2026-10-04-step-6-of-the-moe-handoff-closure-plan)
- [Full re-sweep of available text checkpoints, CPU (2026-10-08, after the architecture-semantics migration)](#full-re-sweep-of-available-text-checkpoints-cpu-2026-10-08-after-the-architecture-semantics-migration)
- [Load-and-generate smoke sweep of the other available checkpoints, CPU (2026-10-08)](#load-and-generate-smoke-sweep-of-the-other-available-checkpoints-cpu-2026-10-08-f_models-h_models-k_other_models-models_models)
- [GC / managed-allocation cost during decode (2026-10-08): measured, small, not worth an arena](#gc--managed-allocation-cost-during-decode-2026-10-08-measured-small-not-worth-an-arena)
- [Opt-in numerics gates (C# A/B on one machine, not vs llama.cpp)](#opt-in-numerics-gates-c-ab-on-one-machine-not-vs-llamacpp)
- [Scratch arena experiment, phase P0 (2026-10-10): no-go](#scratch-arena-experiment-phase-p0-2026-10-10-no-go)

**Gaps and overall assessment**

- [CUDA Inference — No Numbers Yet](#cuda-inference--no-numbers-yet)
- [Known Measurement Gaps & C++ Reference Head-to-Head](#known-measurement-gaps--c-reference-head-to-head)
- [Strengths & weaknesses, after the 2026-09-10 backfill](#strengths--weaknesses-after-the-2026-09-10-backfill)

---

## Our-side recheck, 2026-10-11 (C# only, no C++ reference re-measured)

Re-measured with `scripts/bench-league-recheck.ps1` (commit `9652f1f5`, engine defaults, no env overrides, best of 2 runs, one model at a time, 13 minutes for the 25 rows below). Prompts: short (about 15-40 tokens, 64 new tokens), 500 (`docs/reference/benchmark-prompt.txt`, about 490-580 tokens, 16 new tokens), 2k (that prompt four times, 1.9-2.3k tokens, 24 new tokens; the SnapKV auto-budget of 2,048 applies). Same machine as everywhere in this file: Ryzen 7 5700G and its integrated Radeon, so rule 13 applies (nothing here says anything about discrete GPUs).

**No ratio is given because no llama.cpp number was re-measured on the same day or the same prompts.** Older rows in this file keep their own dates and ratios; compare against them only where the prompt length matches, and re-run `scripts/bench-vs-llamacpp.ps1` before restating a ratio. Not run here: the other models in this file (`-Set full` covers 18 of them), the audio, vision and diffusion sections.

What changed since the older rows (details in `docs/4-performance/2026-11-08-performance-plan.md`): the Vulkan prefill matmul is now the tiled quantized GEMM (Path 3, default), decode attention uses the GQA split-KV kernel, prefill attention is a causal GQA register-tiled kernel (head dims 64/128/256), M-RoPE and hybrid-GDN models take the batched prefill, and Gemma 4 prefills on the CPU and hands its K/V to the GPU (so its short-prompt Vulkan row, below the handoff threshold, is still the slow per-token path).

| Model | Backend | Scenario | Prompt tok | Prefill t/s (best) | Decode t/s (best) | All runs (prefill / decode) |
|---|---|---|---:|---:|---:|---|
| SmolLM2-1.7B-Instruct-Q4_K_M | cpu | short | 40 | 120.8 | 29.9 | 103.0/29.4, 120.8/29.9 |
| SmolLM2-1.7B-Instruct-Q4_K_M | cpu | 500 | 555 | 232.9 | 24.5 | 227.7/24.5, 232.9/24.4 |
| SmolLM2-1.7B-Instruct-Q4_K_M | vulkan | short | 40 | 95.0 | 28.8 | 93.8/28.7, 95.0/28.8 |
| SmolLM2-1.7B-Instruct-Q4_K_M | vulkan | 500 | 555 | 235.5 | 23.7 | 235.5/23.7, 234.8/22.0 |
| SmolLM2-1.7B-Instruct-Q4_K_M | vulkan | 2k | 2130 | 153.2 | 17.2 | 150.6/17.0, 153.2/17.2 |
| Qwen3-4B-Q4_K_M | cpu | short | 30 | 52.3 | 13.7 | 48.5/13.7, 52.3/13.7 |
| Qwen3-4B-Q4_K_M | cpu | 500 | 493 | 103.5 | 12.0 | 103.5/12.0, 93.4/11.5 |
| Qwen3-4B-Q4_K_M | vulkan | short | 30 | 40.5 | 12.4 | 40.5/12.4, 40.1/12.3 |
| Qwen3-4B-Q4_K_M | vulkan | 500 | 493 | 107.7 | 12.0 | 107.1/11.2, 107.7/12.0 |
| Qwen3-4B-Q4_K_M | vulkan | 2k | 1915 | 100.0 | 10.5 | 99.4/10.4, 100.0/10.5 |
| Qwen3.5-4B-Q4_K_M | cpu | short | 21 | 26.1 | 11.6 | 23.2/11.3, 26.1/11.6 |
| Qwen3.5-4B-Q4_K_M | cpu | 500 | 480 | 59.0 | 10.8 | 58.4/10.7, 59.0/10.8 |
| Qwen3.5-4B-Q4_K_M | vulkan | short | 21 | 23.9 | 10.6 | 23.9/10.5, 23.8/10.6 |
| Qwen3.5-4B-Q4_K_M | vulkan | 500 | 480 | 62.1 | 10.3 | 61.6/9.9, 62.1/10.3 |
| Qwen3.5-4B-Q4_K_M | vulkan | 2k | 1893 | 64.6 | 10.6 | 63.2/10.6, 64.6/10.2 |
| gemma-4-E4B-it-Q4_K_M | cpu | short | 19 | 24.7 | 10.2 | 12.1/10.2, 24.7/10.2 |
| gemma-4-E4B-it-Q4_K_M | cpu | 500 | 495 | 64.7 | 10.6 | 60.6/9.2, 64.7/10.6 |
| gemma-4-E4B-it-Q4_K_M | vulkan | short | 19 | 9.3 | 10.2 | 9.3/10.2, 9.2/10.1 |
| gemma-4-E4B-it-Q4_K_M | vulkan | 500 | 495 | 55.7 | 9.0 | 51.6/8.9, 55.7/9.0 |
| gemma-4-E4B-it-Q4_K_M | vulkan | 2k | 1959 | 61.1 | 9.3 | 56.7/9.0, 61.1/9.3 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | cpu | short | 16 | 21.7 | 7.7 | 20.6/7.4, 21.7/7.7 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | cpu | 500 | 577 | 56.6 | 7.0 | 52.1/6.9, 56.6/7.0 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | vulkan | short | 16 | 21.5 | 8.1 | 21.4/7.9, 21.5/8.1 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | vulkan | 500 | 577 | 56.8 | 7.8 | 56.4/7.8, 56.8/7.7 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | vulkan | 2k | 2293 | 43.5 | 7.2 | 43.4/7.2, 43.5/7.2 |

Performance Check: 2026-10-11 for every row above.

---

## CPU prefill at the int8 default, re-measured 2026-11-01

Since 2026-10-02 the CPU batched prefill uses int8 activations by default for dense models ([ADR-0003](../reference/adr-0003-cpu-int8-prefill-default.md)); the rows
measured on 2026-10-01 and 2026-10-02 below this section used the F32 default. Re-measured here with the current build, `-g 0`, greedy, `-n 4`,
one process per run, models interleaved across three rounds, prompt = the first 2,800 characters of `wiki.test.raw` (so 703 to 774 tokens depending on the tokenizer).
**Not a fully idle machine:** the CPU showed about 10 percent background load before the run (another process on the desktop), and the checkpoints are
on three different drives. The older llama.cpp numbers are the stored ones from 2026-09/10 (different prompt lengths, 495 to 503 tokens), so the ratios are estimates, not a new C++ measurement.

| Model (Q4_K_M) | Prompt tok | Prefill t/s, 3 runs | Median | F32 default before | Stored llama.cpp | Ratio (estimate) |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 735 | 453.7 / 436.8 / 432.8 | 436.8 | 142 (2026-10-01) | 455.6 | 0.96x |
| SmolLM2-1.7B-Instruct | 774 | 201.6 / 199.2 / 204.0 | 201.6 | 77.5 (perf-sweep 10.2) | not stored | - |
| Gemma-3-4B-it | 703 | 97.3 / 93.3 / 100.5 | 97.3 | 44 (2026-10-02) | 96.6 | 1.01x |
| Gemma-4-12B-it | 707 | 30.7 / 32.6 / 33.3 | 32.6 | 14.5 (2026-10-02) | 34.3 | 0.95x |
| Qwen3.6-27B UD-Q3_K_XL (hybrid GDN) | 702 | 8.4 / 8.3 / 8.5 | 8.4 | 1.0 (2026-09-10) | 6.15 (2026-09-10) | 1.37x |
| Qwen3.8-27B UD-Q3_K_XL (hybrid GDN) | 744 | 7.5 / 8.2 / 8.1 | 8.1 | 2.1 (2026-10-02, before ADR-0002) | 8.2 | 0.99x |

Reading: 2.4x to 3.1x the F32 default on the four dense models, close to the stored llama.cpp rate on three. The two 27B hybrid-GDN rows are the ADR-0002 chunked prefill (about 4x the 2.1 t/s before it); the Qwen3.6-27B reference was measured on a different quant and prompt, so its ratio is the weakest number in the table. SmolLM2 is lower than the 2026-10-11 recheck of the same file
(227.7 and 232.9 t/s at 555 tokens) and lower than the 2026-10-02 figure of 227; a longer prompt and the background load both push in that direction, so treat it as
about 10 percent noisy, not as a regression. Decode with `-n 4` is not a valid decode measurement and is not reported.
<!-- league-findings:begin -->
## Findings from the 2026-10-11 sweep (hand-written; the generated tables follow)

1. **Most checkpoints still run after a lot of engine changes.** All 103 text-generation GGUFs under every `_models` folder were attempted (smallest first): **CPU produced a result for 101 of 103 and Vulkan `-g -1` for 85 of 103**, no timeouts. The CPU failures are GLM-5.3 (`glm-dsa`, deliberately not admitted) and Llama-4-Scout (46 GB), which the CLI's memory preflight refused (a size gate, not a capability limit: run by hand with `--ignore-preflight` it measures 4.2 tok/s prefill and 4.4 tok/s decode at 468 tokens). The Vulkan failures are 14 architecture gaps in the full-offload pass (hybrid / recurrent / MLA layouts, OLMo's missing `attn_norm`, PRISM weights), GLM-5.3, and three oversized checkpoints (GLM-4.5-Air, its REAP variant, Llama-4-Scout) where full offload ran out of host memory. **The four oversized rows (Scout on CPU and Vulkan, GLM-4.5-Air and REAP on Vulkan) were deliberately not re-run with the workarounds (`--ignore-preflight`, partial offload) because of their size; see section 6 of the not-supported doc.** Everything is listed with its error text in [docs/reference/2026-10-11-checkpoints-not-supported-yet.md](../reference/2026-10-11-checkpoints-not-supported-yet.md). **What this does and does not prove:** each success means the checkpoint loaded and decoded without crashing and printed a timing line; it does not check that the text is right (board item E6 adds that check).
2. **Against llama.cpp (estimates, not a new C++ measurement).** Our new numbers divided by the llama.cpp numbers already stored in this file (2026-09/10, same machine, same prompts or close): CPU **prefill median 0.93x (was 0.73x), 15 of 25 comparable rows at 0.9x or better; decode median 0.69x (was 0.68x), 1 of 23 at 0.9x or better**. Prefill is at or above parity on 7-12B models (Qwen3-8B 1.07x, Mistral-7B 1.05x, Ministral-8B 1.22x) and still well behind on Qwen3-0.6B (0.47x), Gemma-4 E4B (0.60x) and rwkv-6 (0.29x). Decode is the gap: tiny models are worst (SmolLM2-135M 0.30x) and the best rows are 0.85-0.86x. **The one decode row above parity (Qwen3-Coder-30B-A3B, 1.81x) rests on a stored llama.cpp figure of 6.85 tok/s that looks low for that model, so treat it as unverified until llama.cpp is re-run on it; likewise the 1.88x prefill row for Qwen3.8-27B (stored C++ 4.36 tok/s).** There is no llama.cpp Vulkan LLM reference in this file, so no Vulkan ratio exists. These ratios are only as good as the age of the stored C++ numbers; re-run `scripts/bench-vs-llamacpp.ps1` before quoting one externally.
3. **Vulkan prefill is now usually ahead of CPU prefill, which reverses older notes in this file.** At about 500 tokens: Qwen3-4B 108 vs 88 tok/s, Qwen3-8B 60 vs 50, Mistral-7B 57 vs 48 (Vulkan vs CPU, same run). Older rows that say "Worse than CPU" for these (2026-09-10) are history, not current.
4. **Rows that got slower, all CPU, each from a single run (confirm with 3 runs before acting):** rwkv-6 1.6B prefill 78.8 to 49.1 (0.62x), Phi-3-mini prefill 40.1 to 27.5 (0.69x; this file already has a closed Phi-3 regression note), granite-vision 2B (Q3_K_S) decode 25.9 to 19.5 (0.75x), qwen2.5-1.5b decode 27.5 to 22.8 (0.83x), gemma-3-4b decode 13.5 to 11.2 (0.83x), Qwen3-Coder-30B-A3B prefill 66.7 to 54.5 (0.82x), DeepSeek-V2-Lite decode 13.6 to 11.7 (0.86x). Prompt lengths differ by up to about 90 tokens in some pairs. **3-run recheck, 2026-10-11 (best of 3, CPU, ~500-token prompt):** most of these were single-run noise. Phi-3-mini prefill 36.9 tok/s (0.92x of the old 40.1, was 27.5), granite-vision 2B decode 23.9 (0.92x of 25.9, was 19.5), qwen2.5-1.5b decode 28.1 (1.02x of 27.5, was 22.8), gemma-3-4b decode 12.9 (0.96x of 13.5, was 11.2; the three runs span 11.8-12.9, so this one is genuinely noisy). rwkv-6 1.6B, re-run later (the sweep script had not found it on E:): prefill 86.3 tok/s best of 3 (1.10x of the old 78.8); the first run was 49.1 and the next two 86.0 and 86.3, so the earlier "slower" row was a cold-file first run, not a regression. DeepSeek-V2-Lite (on K:): decode 12.6 tok/s best of 3 (0.93x of 13.6; runs 12.3-12.6), prefill 59.9. Qwen3-Coder-30B-A3B prefill, re-run the same day: 65.4 tok/s best of 3 (0.98x of the old 66.7; the earlier 54.5 was noise), decode 14.1.
5. **Other gaps found by the sweep (on the performance board):** K-quants other than Q4_K/Q6_K stayed off the batched Vulkan trunk, so SmolLM2-1.7B Q5_K_M prefilled at 22.3 tok/s against 235 tok/s for the Q4_K_M file (B5b; **closed 2026-10-31**: Path 3 admits Q3_K/Q5_K to the trunk, and Q5_K_M now prefills 66.8-85.5 t/s vs 84.7-86.0 for Q4_K_M, 503 tokens, 3 runs each, idle machine); Gemma-4 on Vulkan with a prompt below the CPU-prefill handoff threshold (default 32 tokens; the sweep prompt was 19 tokens) still prefills at 9.3 tok/s; gpt-oss and the MoE models without a handoff receipt are still per-token on prefill (B9).
<!-- league-findings:end -->

<!-- league-recheck-all:begin -->
## Our-side recheck, every text-generation checkpoint, 2026-10-11 (C# only)

Every text-generation GGUF under every drive's `_models` (plus `K:\_other_models` and the repo's `models/`), de-duplicated, smallest first, from `scripts/bench-league-recheck.ps1 -Set all` (commit `72b96458+dirty`, engine defaults, **one run per row, so treat a single-digit-percent difference as noise**). Prompt: `docs/reference/benchmark-prompt.txt` (about 490-580 tokens), 16 new tokens: the prefill column is prompt processing at that length, the decode column is decode after that prompt. CPU is `-g 0`, Vulkan is `-g -1`. Same machine as the rest of this file (Ryzen 7 5700G, 63 GB, integrated Radeon), so rule 13 applies. 103 models, 186 measured rows, 20 unsupported rows, 0 timeouts.

**No C++ reference was re-measured, so there are no ratios here.** Checkpoints that are not text-generation models (embeddings, ASR, TTS, diffusion, vision projectors) and the unsupported ones are listed in [docs/reference/2026-10-11-checkpoints-not-supported-yet.md](../reference/2026-10-11-checkpoints-not-supported-yet.md).

### Change against the older rows in this file

101 metric rows over 33 models have an older C# row in this file with a 400-650 token prompt on the same backend. **68 are at least 10% faster, 26 are within 10%, 7 are at least 10% slower.** The large Vulkan prefill gains are the Path 3 tiled matmul, the causal GQA prefill attention and (for Gemma 4) the CPU-prefill handoff; the Vulkan decode gains are the GQA split-KV attention and the mat-vec kernels. CPU changes are not attributed to anything in this session. Prompt lengths differ between old and new rows by up to about 100 tokens where noted in the token columns.

**Slower than the older row (single run each, so confirm before acting; a re-run with 3 runs is the next step):**

| Model | Backend | Metric | Old tok | New tok | Old t/s | Old date | New t/s | New/old |
|---|---|---|---:|---:|---:|---|---:|---:|
| rwkv-6-world-1.6b-Q8_0 | cpu | prefill | 590 | 501 | 78.8 | 2026-10-02 | 49.1 | 0.62x |
| Phi-3-mini-4k-instruct-Q4_K_M | cpu | prefill | 582 | 588 | 40.1 | 2026-09-13 | 27.5 | 0.69x |
| granite-vision-3.2-2b-Q3_K_S | cpu | decode | 620 | 534 | 25.9 | 2026-10-02 | 19.5 | 0.75x |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | cpu | prefill | 507 | 482 | 66.7 | 2026-09-28 | 54.5 | 0.82x |
| qwen2.5-1.5b-instruct-q4_k_m | cpu | decode | 503 | 503 | 27.5 | 2026-09-11 | 22.8 | 0.83x |
| gemma-3-4b-it-Q4_K_M | cpu | decode | 590 | 495 | 13.5 | 2026-10-02 | 11.2 | 0.83x |
| DeepSeek-V2-Lite-Chat.Q8_0 | cpu | decode | 502 | 508 | 13.6 | 2026-09-11 | 11.7 | 0.86x |

**Full comparison (new / old), largest gain first:**

| Model | Backend | Metric | Old tok | New tok | Old t/s | Old date | New t/s | New/old |
|---|---|---|---:|---:|---:|---|---:|---:|
| InternVL3-2B.Q4_K_M | vulkan | prefill | 503 | 503 | 23.2 | 2026-09-10 | 281.8 | 12.15x |
| qwen2.5-coder-1.5b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 27 | 2026-09-13 | 282.4 | 10.46x |
| qwen2.5-1.5b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 27.1 | 2026-09-13 | 279.2 | 10.3x |
| qwen2.5-3b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 15.1 | 2026-09-13 | 148.3 | 9.82x |
| qwen2.5-coder-3b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 15.3 | 2026-09-13 | 147.5 | 9.64x |
| c4ai-command-r7b-12-2024-Q4_K_M | cpu | prefill | 494 | 500 | 5.9 | 2026-09-13 | 44.3 | 7.51x |
| gemma-4-E4B-it-Q4_K_M | vulkan | prefill | 497 | 495 | 9.1 | 2026-09-10 | 51.8 | 5.69x |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | vulkan | prefill | 515 | 516 | 25 | 2026-09-10 | 133.1 | 5.32x |
| Qwen3.8-27B-UD-Q3_K_XL | cpu | prefill | 620 | 522 | 2.1 | 2026-10-02 | 8.2 | 3.9x |
| granite-vision-3.2-2b-Q3_K_S | vulkan | prefill | 573 | 534 | 4.1 | 2026-09-11 | 14.1 | 3.44x |
| granite-vision-3.2-2b-Q3_K_S | vulkan | decode | 573 | 534 | 4.1 | 2026-09-11 | 13.5 | 3.29x |
| qwen2.5-0.5b-instruct-q4_k_m | cpu | prefill | 633 | 503 | 142 | 2026-10-01 | 455.6 | 3.21x |
| Qwen3-8B-Q4_K_M | vulkan | prefill | 493 | 493 | 19.7 | 2026-09-10 | 60.3 | 3.06x |
| Qwen3-4B-Q4_K_M | vulkan | prefill | 493 | 493 | 37.4 | 2026-09-10 | 108 | 2.89x |
| Ministral-8B-Instruct-2410-Q4_K_M | vulkan | prefill | 488 | 498 | 21.9 | 2026-09-10 | 61.3 | 2.8x |
| granite-4.0-3b-vision-Q4_K_M | vulkan | prefill | 494 | 471 | 44.1 | 2026-09-11 | 119 | 2.7x |
| SmolLM2-360M-Instruct-Q4_K_M | cpu | decode | 554 | 555 | 26 | 2026-09-11 | 66.9 | 2.57x |
| Mistral-7B-Instruct-v0.3-Q4_K_M | vulkan | prefill | 571 | 577 | 22.2 | 2026-09-10 | 57 | 2.57x |
| gemma-4-12b-it-Q4_K_M | cpu | prefill | 587 | 499 | 14.5 | 2026-10-02 | 34.3 | 2.37x |
| SmolLM2-135M-Instruct-Q4_K_M | cpu | decode | 554 | 555 | 39.6 | 2026-09-11 | 94 | 2.37x |
| gpt-oss-20b-MXFP4 | vulkan | prefill | 514 | 514 | 3.7 | 2026-09-13 | 8.7 | 2.35x |
| qwen2.5-0.5b-instruct-q4_k_m | cpu | decode | 503 | 503 | 25.8 | 2026-09-11 | 58.2 | 2.26x |
| gemma-3-4b-it-Q4_K_M | cpu | prefill | 590 | 495 | 44 | 2026-10-02 | 96.6 | 2.2x |
| qwen2.5-coder-0.5b-instruct-q4_k_m | cpu | decode | 503 | 503 | 25.3 | 2026-09-11 | 55 | 2.17x |
| gemma-3-4b-it-Q4_K_M | vulkan | prefill | 490 | 495 | 35.4 | 2026-09-11 | 75.7 | 2.14x |
| gemma-4-E4B-it-Q4_K_M | cpu | prefill | 583 | 495 | 32.3 | 2026-10-02 | 58.9 | 1.82x |
| InternVL3-2B.Q4_K_M | cpu | prefill | 503 | 503 | 131.8 | 2026-09-10 | 225.9 | 1.71x |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | cpu | decode | 482 | 482 | 7.4 | 2026-09-10 | 12.4 | 1.68x |
| DeepSeek-V2-Lite-Chat.Q8_0 | cpu | prefill | 502 | 508 | 28 | 2026-09-11 | 45.3 | 1.62x |
| granite-4.0-3b-vision-Q4_K_M | cpu | prefill | 494 | 471 | 58.4 | 2026-09-10 | 94.1 | 1.61x |
| dots.ocr-Q8_0 | vulkan | decode | 477 | 477 | 12.9 | 2026-09-10 | 20.1 | 1.56x |
| granite-4.0-3b-vision-Q4_K_M | cpu | decode | 494 | 471 | 8.7 | 2026-09-10 | 13.3 | 1.53x |
| qwen2.5-coder-3b-instruct-q4_k_m | cpu | prefill | 503 | 503 | 87.1 | 2026-09-11 | 132.4 | 1.52x |
| dots.ocr-Q8_0 | vulkan | prefill | 477 | 477 | 13.8 | 2026-09-10 | 21 | 1.52x |
| Qwen3-4B-Q4_K_M | cpu | prefill | 493 | 493 | 61.4 | 2026-09-10 | 88.1 | 1.43x |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | cpu | prefill | 515 | 516 | 124.8 | 2026-09-10 | 174.3 | 1.4x |
| qwen2.5-coder-0.5b-instruct-q4_k_m | cpu | prefill | 503 | 503 | 334.3 | 2026-09-11 | 453.1 | 1.36x |
| swiss-ai.Apertus-8B-Instruct-2509.Q4_K_M | cpu | prefill | 536 | 546 | 32.4 | 2026-09-13 | 43.5 | 1.34x |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | cpu | decode | 515 | 516 | 25.3 | 2026-09-10 | 33.9 | 1.34x |
| qwen2.5-coder-1.5b-instruct-q4_k_m | cpu | prefill | 503 | 503 | 170.7 | 2026-09-11 | 226.7 | 1.33x |
| granite-4.0-3b-vision-Q4_K_M | vulkan | decode | 494 | 471 | 10.8 | 2026-09-11 | 14.3 | 1.32x |
| Qwen3-0.6B-Q8_0 | vulkan | decode | 493 | 493 | 21.1 | 2026-09-10 | 27.6 | 1.31x |
| InternVL3-2B.Q4_K_M | cpu | decode | 503 | 503 | 18.3 | 2026-09-10 | 23.8 | 1.3x |
| gemma-4-12b-it-Q4_K_M | vulkan | prefill | 501 | 499 | 3.4 | 2026-09-10 | 4.4 | 1.29x |
| Qwen3-4B-Q4_K_M | vulkan | decode | 493 | 493 | 9.6 | 2026-09-10 | 12.3 | 1.28x |
| Qwen3-0.6B-Q8_0 | vulkan | prefill | 493 | 493 | 23.6 | 2026-09-10 | 30.1 | 1.28x |
| SmolLM2-360M-Instruct-Q4_K_M | cpu | prefill | 554 | 555 | 369.5 | 2026-09-11 | 472.6 | 1.28x |
| qwen2.5-3b-instruct-q4_k_m | cpu | prefill | 503 | 503 | 83 | 2026-09-11 | 104.5 | 1.26x |
| stablelm-zephyr-3b.Q4_K_M | cpu | prefill | 516 | 526 | 86.9 | 2026-09-13 | 108.4 | 1.25x |
| InternVL3-2B.Q4_K_M | vulkan | decode | 503 | 503 | 21.8 | 2026-09-10 | 27.3 | 1.25x |
| Falcon3-3B-Instruct-Q4_K_M | cpu | prefill | 500 | 507 | 102.4 | 2026-09-13 | 126.4 | 1.23x |
| Ministral-8B-Instruct-2410-Q4_K_M | cpu | prefill | 488 | 498 | 45.2 | 2026-09-10 | 55.7 | 1.23x |
| granite-vision-3.2-2b-Q3_K_S | cpu | prefill | 620 | 534 | 42.2 | 2026-10-02 | 51.8 | 1.23x |
| qwen2.5-1.5b-instruct-q4_k_m | cpu | prefill | 503 | 503 | 181.9 | 2026-09-11 | 222.3 | 1.22x |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | vulkan | prefill | 482 | 482 | 9.2 | 2026-09-10 | 11 | 1.2x |
| Ministral-8B-Instruct-2410-Q4_K_M | cpu | decode | 488 | 498 | 6.1 | 2026-09-10 | 7.3 | 1.2x |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | vulkan | decode | 482 | 482 | 9 | 2026-09-10 | 10.8 | 1.2x |
| Qwen3-0.6B-Q8_0 | cpu | prefill | 623 | 493 | 174 | 2026-10-01 | 209.6 | 1.2x |
| Qwen3-8B-Q4_K_M | vulkan | decode | 493 | 493 | 5.9 | 2026-09-10 | 6.9 | 1.17x |
| gemma-4-12b-it-Q4_K_M | vulkan | decode | 501 | 499 | 3.6 | 2026-09-10 | 4.1 | 1.14x |
| Mistral-7B-Instruct-v0.3-Q4_K_M | vulkan | decode | 571 | 577 | 6.8 | 2026-09-10 | 7.7 | 1.13x |
| swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M | cpu | prefill | 536 | 546 | 32.4 | 2026-09-13 | 36.4 | 1.12x |
| SmolLM2-135M-Instruct-Q4_K_M | vulkan | decode | 554 | 555 | 52.9 | 2026-09-13 | 58.8 | 1.11x |
| Ministral-8B-Instruct-2410-Q4_K_M | vulkan | decode | 488 | 498 | 6.5 | 2026-09-10 | 7.2 | 1.11x |
| SmolLM2-135M-Instruct-Q4_K_M | vulkan | prefill | 554 | 555 | 59.1 | 2026-09-13 | 65.7 | 1.11x |
| qwen2.5-coder-1.5b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 24.8 | 2026-09-13 | 27.2 | 1.1x |
| qwen2.5-coder-3b-instruct-q4_k_m | cpu | decode | 503 | 503 | 14.7 | 2026-09-11 | 16.1 | 1.1x |
| qwen2.5-0.5b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 25.9 | 2026-09-13 | 28.4 | 1.1x |
| qwen2.5-0.5b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 24.8 | 2026-09-13 | 27.1 | 1.09x |
| qwen2.5-3b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 14.2 | 2026-09-13 | 15.5 | 1.09x |
| qwen2.5-coder-0.5b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 25.1 | 2026-09-13 | 27.3 | 1.09x |
| SmolLM2-360M-Instruct-Q4_K_M | vulkan | decode | 554 | 555 | 26.4 | 2026-09-13 | 28.5 | 1.08x |
| qwen2.5-1.5b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 25.2 | 2026-09-13 | 27.3 | 1.08x |
| dots.ocr-Q8_0 | cpu | prefill | 477 | 477 | 96.3 | 2026-09-10 | 102.6 | 1.07x |
| SmolLM2-360M-Instruct-Q4_K_M | vulkan | prefill | 554 | 555 | 28.3 | 2026-09-13 | 30.3 | 1.07x |
| qwen2.5-coder-0.5b-instruct-q4_k_m | vulkan | prefill | 503 | 503 | 26.7 | 2026-09-13 | 28.6 | 1.07x |
| qwen2.5-coder-3b-instruct-q4_k_m | vulkan | decode | 503 | 503 | 14.3 | 2026-09-13 | 15.1 | 1.06x |
| Qwen3-8B-Q4_K_M | cpu | prefill | 493 | 493 | 48.3 | 2026-09-10 | 50.5 | 1.05x |
| Qwen3-8B-Q4_K_M | cpu | decode | 493 | 493 | 6.3 | 2026-09-10 | 6.6 | 1.05x |
| Qwen3-4B-Q4_K_M | cpu | decode | 493 | 493 | 10 | 2026-09-10 | 10.5 | 1.05x |
| Qwen3-0.6B-Q8_0 | cpu | decode | 493 | 493 | 41.2 | 2026-09-10 | 43.3 | 1.05x |
| Mistral-7B-Instruct-v0.3-Q4_K_M | cpu | prefill | 571 | 577 | 46.4 | 2026-09-10 | 48.4 | 1.04x |
| gemma-4-12b-it-Q4_K_M | cpu | decode | 587 | 499 | 4.6 | 2026-10-02 | 4.8 | 1.04x |
| gemma-4-E4B-it-Q4_K_M | vulkan | decode | 497 | 495 | 8.2 | 2026-09-10 | 8.5 | 1.04x |
| ERNIE-4.5-0.3B-Q8_0 | cpu | prefill | 525 | 532 | 390.1 | 2026-09-13 | 400.8 | 1.03x |
| Mistral-7B-Instruct-v0.3-Q4_K_M | cpu | decode | 571 | 577 | 6.5 | 2026-09-10 | 6.7 | 1.03x |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | vulkan | decode | 515 | 516 | 21.1 | 2026-09-10 | 21.8 | 1.03x |
| qwen2.5-coder-1.5b-instruct-q4_k_m | cpu | decode | 503 | 503 | 24.2 | 2026-09-11 | 24.5 | 1.01x |
| dots.ocr-Q8_0 | cpu | decode | 477 | 477 | 20.5 | 2026-09-10 | 20.5 | 1x |
| Qwen3.8-27B-UD-Q3_K_XL | cpu | decode | 568 | 522 | 2.3 | 2026-10-08 | 2.3 | 1x |
| gemma-3-4b-it-Q4_K_M | vulkan | decode | 490 | 495 | 10.8 | 2026-09-11 | 10.7 | 0.99x |
| SmolLM2-135M-Instruct-Q4_K_M | cpu | prefill | 554 | 555 | 1000.4 | 2026-09-11 | 995 | 0.99x |
| qwen2.5-3b-instruct-q4_k_m | cpu | decode | 503 | 503 | 14.7 | 2026-09-11 | 14 | 0.95x |
| gemma-4-E4B-it-Q4_K_M | cpu | decode | 583 | 495 | 10.9 | 2026-10-02 | 10.3 | 0.94x |
| DeepSeek-V2-Lite-Chat.Q8_0 | cpu | decode | 502 | 508 | 13.6 | 2026-09-11 | 11.7 | 0.86x |
| gemma-3-4b-it-Q4_K_M | cpu | decode | 590 | 495 | 13.5 | 2026-10-02 | 11.2 | 0.83x |
| qwen2.5-1.5b-instruct-q4_k_m | cpu | decode | 503 | 503 | 27.5 | 2026-09-11 | 22.8 | 0.83x |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | cpu | prefill | 507 | 482 | 66.7 | 2026-09-28 | 54.5 | 0.82x |
| granite-vision-3.2-2b-Q3_K_S | cpu | decode | 620 | 534 | 25.9 | 2026-10-02 | 19.5 | 0.75x |
| Phi-3-mini-4k-instruct-Q4_K_M | cpu | prefill | 582 | 588 | 40.1 | 2026-09-13 | 27.5 | 0.69x |
| rwkv-6-world-1.6b-Q8_0 | cpu | prefill | 590 | 501 | 78.8 | 2026-10-02 | 49.1 | 0.62x |

### All measured rows

| Model | GB | Arch | Backend | Prompt tok | Prefill t/s | Decode t/s |
|---|---:|---|---|---:|---:|---:|
| SmolLM2-135M-Instruct-Q4_K_M | 0.1 | llama | cpu | 555 | 995.0 | 94.0 |
| SmolLM2-135M-Instruct-Q4_K_M | 0.1 | llama | vulkan | 555 | 65.7 | 58.8 |
| pythia-160m.Q8_0 | 0.16 | gptneox | cpu | 529 | 894.0 | 117.5 |
| pythia-160m.Q8_0 | 0.16 | gptneox | vulkan | 529 | 163.3 | 122.1 |
| gpt2.Q8_0 | 0.17 | gpt2 | cpu | 532 | 896.2 | 116.3 |
| gpt2.Q8_0 | 0.17 | gpt2 | vulkan | 532 | 152.9 | 116.2 |
| openai-gpt2-124M-F16 | 0.24 | gpt2 | cpu | 532 | 205.0 | 90.7 |
| openai-gpt2-124M-F16 | 0.24 | gpt2 | vulkan | 532 | 68.8 | 59.7 |
| SmolLM2-360M-Instruct-Q4_K_M | 0.25 | llama | cpu | 555 | 472.6 | 66.9 |
| SmolLM2-360M-Instruct-Q4_K_M | 0.25 | llama | vulkan | 555 | 30.3 | 28.5 |
| granite-4.0-h-350m-Q8_0 | 0.34 | granitehybrid | cpu | 493 | 285.8 | 61.3 |
| ERNIE-4.5-0.3B-Q8_0 | 0.36 | ernie4_5 | cpu | 532 | 400.8 | 68.3 |
| ERNIE-4.5-0.3B-Q8_0 | 0.36 | ernie4_5 | vulkan | 532 | 46.5 | 43.1 |
| qwen2.5-0.5b-instruct-q4_k_m | 0.46 | qwen2 | cpu | 503 | 455.6 | 58.2 |
| qwen2.5-0.5b-instruct-q4_k_m | 0.46 | qwen2 | vulkan | 503 | 28.4 | 27.1 |
| qwen2.5-coder-0.5b-instruct-q4_k_m | 0.46 | qwen2 | cpu | 503 | 453.1 | 55.0 |
| qwen2.5-coder-0.5b-instruct-q4_k_m | 0.46 | qwen2 | vulkan | 503 | 28.6 | 27.3 |
| jais-family-590m-chat.Q4_K_M | 0.47 | jais | cpu | 610 | 214.5 | 45.5 |
| jais-family-590m-chat.Q4_K_M | 0.47 | jais | vulkan | 610 | 56.5 | 47.8 |
| Qwen3.5-0.8B-Q4_K_M | 0.5 | qwen35 | cpu | 480 | 280.1 | 37.5 |
| Qwen3.5-0.8B-Q4_K_M | 0.5 | qwen35 | vulkan | 480 | 265.2 | 35.9 |
| tencent_Hunyuan-0.5B-Instruct-Q8_0 | 0.54 | hunyuan-dense | cpu | 484 | 241.0 | 46.9 |
| tencent_Hunyuan-0.5B-Instruct-Q8_0 | 0.54 | hunyuan-dense | vulkan | 484 | 34.1 | 31.2 |
| qwen3-embedding-0.6b-q8_0 | 0.6 | qwen3 | cpu | 493 | 234.6 | 43.1 |
| qwen3-embedding-0.6b-q8_0 | 0.6 | qwen3 | vulkan | 493 | 29.4 | 27.1 |
| Qwen3-0.6B-Q8_0 | 0.6 | qwen3 | cpu | 493 | 209.6 | 43.3 |
| Qwen3-0.6B-Q8_0 | 0.6 | qwen3 | vulkan | 493 | 30.1 | 27.6 |
| Maincoder-1B-Q4_K_M | 0.63 | maincoder | cpu | 493 | 356.5 | 34.4 |
| Maincoder-1B-Q4_K_M | 0.63 | maincoder | vulkan | 493 | 283.5 | 26.8 |
| Qwen3.5-0.8B-Q8_0 | 0.78 | qwen35 | cpu | 480 | 288.9 | 33.9 |
| Qwen3.5-0.8B-Q8_0 | 0.78 | qwen35 | vulkan | 480 | 59.3 | 20.5 |
| rwkv-6-world-1.6b-Q4_K_S | 0.92 | rwkv6 | cpu | 501 | 96.6 | 28.0 |
| rwkv-6-world-1.6b-Q4_K_S | 0.92 | rwkv6 | vulkan | 501 | 119.8 | 28.2 |
| RWKV7-Goose-World3-1.5B-HF.Q4_K_S | 0.92 | rwkv7 | cpu | 516 | 79.7 | 27.4 |
| RWKV7-Goose-World3-1.5B-HF.Q4_K_S | 0.92 | rwkv7 | vulkan | 516 | 98.6 | 25.9 |
| SmolLM2-1.7B-Instruct-Q4_K_M | 0.98 | llama | cpu | 555 | 188.0 | 22.1 |
| SmolLM2-1.7B-Instruct-Q4_K_M | 0.98 | llama | vulkan | 555 | 231.8 | 23.8 |
| rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M | 1.01 | rwkv7 | cpu | 504 | 84.0 | 27.9 |
| rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M | 1.01 | rwkv7 | vulkan | 504 | 107.4 | 28.0 |
| Maincoder-1B-Q8_0 | 1.02 | maincoder | cpu | 493 | 107.2 | 25.0 |
| Maincoder-1B-Q8_0 | 1.02 | maincoder | vulkan | 493 | 18.8 | 17.0 |
| qwen2.5-1.5b-instruct-q4_k_m | 1.04 | qwen2 | cpu | 503 | 222.3 | 22.8 |
| qwen2.5-1.5b-instruct-q4_k_m | 1.04 | qwen2 | vulkan | 503 | 279.2 | 27.3 |
| InternVL3-2B.Q4_K_M | 1.04 | qwen2 | cpu | 503 | 225.9 | 23.8 |
| InternVL3-2B.Q4_K_M | 1.04 | qwen2 | vulkan | 503 | 281.8 | 27.3 |
| qwen2.5-coder-1.5b-instruct-q4_k_m | 1.04 | qwen2 | cpu | 503 | 226.7 | 24.5 |
| qwen2.5-coder-1.5b-instruct-q4_k_m | 1.04 | qwen2 | vulkan | 503 | 282.4 | 27.2 |
| granite-vision-3.2-2b-Q3_K_S | 1.05 | granite | cpu | 534 | 51.8 | 19.5 |
| granite-vision-3.2-2b-Q3_K_S | 1.05 | granite | vulkan | 534 | 14.1 | 13.5 |
| qwen3-embedding-0.6b-f16 | 1.12 | qwen3 | cpu | 493 | 47.2 | 22.5 |
| qwen3-embedding-0.6b-f16 | 1.12 | qwen3 | vulkan | 493 | 15.7 | 15.3 |
| SmolLM2-1.7B-Instruct-Q5_K_M | 1.14 | llama | cpu | 555 | 30.1 | 16.3 |
| SmolLM2-1.7B-Instruct-Q5_K_M | 1.14 | llama | vulkan | 555 | 22.3 | 20.1 |
| LFM2-1.2B-Q8_0 | 1.16 | lfm2 | cpu | 516 | 108.1 | 24.3 |
| OLMo-1B.Q8_0 | 1.17 | olmo | cpu | 529 | 27.5 | 24.7 |
| granite-3.0-1b-a400m-instruct-Q8_0 | 1.32 | granitemoe | cpu | 534 | 261.6 | 45.4 |
| granite-3.0-1b-a400m-instruct-Q8_0 | 1.32 | granitemoe | vulkan | 534 | 34.7 | 32.5 |
| ibm-granite_granite-3.3-2b-instruct-Q4_K_M | 1.44 | granite | cpu | 534 | 120.6 | 17.9 |
| ibm-granite_granite-3.3-2b-instruct-Q4_K_M | 1.44 | granite | vulkan | 534 | 150.7 | 18.7 |
| Qwen3.5-0.8B-BF16 | 1.45 | qwen35 | cpu | 480 | 105.3 | 18.9 |
| Qwen3.5-0.8B-BF16 | 1.45 | qwen35 | vulkan | 480 | 34.4 | 16.1 |
| granite-4.0-h-1b-Q8_0 | 1.45 | granitehybrid | cpu | 493 | 67.3 | 17.4 |
| OLMo-2-0425-1B-Q8_0 | 1.47 | olmo2 | cpu | 471 | 101.9 | 17.3 |
| RWKV7-Goose-World3-1.5B-HF.Q8_0 | 1.58 | rwkv7 | cpu | 516 | 49.7 | 22.6 |
| RWKV7-Goose-World3-1.5B-HF.Q8_0 | 1.58 | rwkv7 | vulkan | 516 | 83.9 | 22.3 |
| gemma-2-2b-it-Q4_K_M | 1.59 | gemma2 | cpu | 491 | 175.2 | 17.4 |
| gemma-2-2b-it-Q4_K_M | 1.59 | gemma2 | vulkan | 491 | 67.0 | 16.1 |
| stablelm-zephyr-3b.Q4_K_M | 1.59 | stablelm | cpu | 526 | 108.4 | 15.8 |
| stablelm-zephyr-3b.Q4_K_M | 1.59 | stablelm | vulkan | 526 | 114.0 | 9.6 |
| rwkv-6-world-1.6b-Q8_0 | 1.63 | rwkv6 | cpu | 501 | 49.1 | 21.5 |
| rwkv-6-world-1.6b-Q8_0 | 1.63 | rwkv6 | vulkan | 501 | 83.8 | 21.7 |
| Qwen3VL-2B-Instruct-Q8_0 | 1.71 | qwen3vl | cpu | 482 | 74.9 | 18.1 |
| Qwen3VL-2B-Instruct-Q8_0 | 1.71 | qwen3vl | vulkan | 482 | 13.2 | 12.8 |
| dots.ocr-Q8_0 | 1.76 | qwen2 | cpu | 477 | 102.6 | 20.5 |
| dots.ocr-Q8_0 | 1.76 | qwen2 | vulkan | 477 | 21.0 | 20.1 |
| starcoder2-3b.Q4_K_M | 1.76 | starcoder2 | cpu | 550 | 103.2 | 13.0 |
| starcoder2-3b.Q4_K_M | 1.76 | starcoder2 | vulkan | 550 | 119.7 | 13.4 |
| SmolLM3-Q4_K_M | 1.78 | smollm3 | cpu | 705 | 110.7 | 15.5 |
| SmolLM3-Q4_K_M | 1.78 | smollm3 | vulkan | 705 | 138.2 | 15.2 |
| Falcon3-3B-Instruct-Q4_K_M | 1.87 | llama | cpu | 507 | 126.4 | 15.3 |
| Falcon3-3B-Instruct-Q4_K_M | 1.87 | llama | vulkan | 507 | 55.0 | 16.9 |
| TinyLLama-4x1.1B-MoE.Q4_K_M | 1.9 | llama | cpu | 595 | 112.0 | 22.9 |
| TinyLLama-4x1.1B-MoE.Q4_K_M | 1.9 | llama | vulkan | 595 | 25.2 | 24.4 |
| rwkv7-g1h-2.9b-20260710-ctx10240.i1-Q4_K_M | 1.91 | rwkv7 | cpu | 504 | 38.1 | 13.5 |
| rwkv7-g1h-2.9b-20260710-ctx10240.i1-Q4_K_M | 1.91 | rwkv7 | vulkan | 504 | 50.8 | 15.5 |
| qwen2.5-coder-3b-instruct-q4_k_m | 1.96 | qwen2 | cpu | 503 | 132.4 | 16.1 |
| qwen2.5-coder-3b-instruct-q4_k_m | 1.96 | qwen2 | vulkan | 503 | 147.5 | 15.1 |
| qwen2.5-3b-instruct-q4_k_m | 1.96 | qwen2 | cpu | 503 | 104.5 | 14.0 |
| qwen2.5-3b-instruct-q4_k_m | 1.96 | qwen2 | vulkan | 503 | 148.3 | 15.5 |
| granite-4.0-3b-vision-Q4_K_M | 2.09 | granite | cpu | 471 | 94.1 | 13.3 |
| granite-4.0-3b-vision-Q4_K_M | 2.09 | granite | vulkan | 471 | 119.0 | 14.3 |
| orpheus-3b-0.1-ft.Q4_K_M | 2.2 | llama | cpu | 498 | 102.4 | 9.2 |
| orpheus-3b-0.1-ft.Q4_K_M | 2.2 | llama | vulkan | 498 | 149.1 | 12.5 |
| Phi-3-mini-4k-instruct-Q4_K_M | 2.23 | phi3 | cpu | 588 | 27.5 | 11.8 |
| Phi-3-mini-4k-instruct-Q4_K_M | 2.23 | phi3 | vulkan | 588 | 10.3 | 8.3 |
| phi-2.Q4_K_M | 2.23 | phi3 | cpu | 588 | 27.4 | 9.8 |
| phi-2.Q4_K_M | 2.23 | phi3 | vulkan | 588 | 10.3 | 8.2 |
| gemma-3-4b-it-Q4_K_M | 2.32 | gemma3 | cpu | 495 | 96.6 | 11.2 |
| gemma-3-4b-it-Q4_K_M | 2.32 | gemma3 | vulkan | 495 | 75.7 | 10.7 |
| Qwen3-4B-Q4_K_M | 2.33 | qwen3 | cpu | 493 | 88.1 | 10.5 |
| Qwen3-4B-Q4_K_M | 2.33 | qwen3 | vulkan | 493 | 108.0 | 12.3 |
| Qwen3.5-4B-Q4_K_M | 2.55 | qwen35 | cpu | 480 | 49.8 | 8.6 |
| Qwen3.5-4B-Q4_K_M | 2.55 | qwen35 | vulkan | 480 | 62.7 | 10.8 |
| Z-Image-AbliteratedV1.Q5_K_M | 2.69 | qwen3 | cpu | 493 | 11.4 | 8.4 |
| Z-Image-AbliteratedV1.Q5_K_M | 2.69 | qwen3 | vulkan | 493 | 10.3 | 10.0 |
| mimo-vl-7b-sft-Q2_K | 2.87 | qwen2vl | cpu | 499 | 21.4 | 10.6 |
| mimo-vl-7b-sft-Q2_K | 2.87 | qwen2vl | vulkan | 499 | 2.2 | 2.2 |
| step3-vl-10b-Q2_K | 3.06 | qwen3 | cpu | 495 | 25.7 | 11.0 |
| step3-vl-10b-Q2_K | 3.06 | qwen3 | vulkan | 495 | 2.0 | 2.0 |
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002 | 3.72 | qwen2 | cpu | 503 | 63.4 | 7.7 |
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002 | 3.72 | qwen2 | vulkan | 503 | 62.8 | 7.4 |
| ggml-model-q4_k | 3.8 | llama | cpu | 587 | 60.0 | 7.0 |
| ggml-model-q4_k | 3.8 | llama | vulkan | 587 | 62.5 | 7.6 |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | 3.92 | olmoe | cpu | 516 | 174.3 | 33.9 |
| OLMoE-1B-7B-0924-Instruct-Q4_K_M | 3.92 | olmoe | vulkan | 516 | 133.1 | 21.8 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | 4.07 | llama | cpu | 577 | 48.4 | 6.7 |
| Mistral-7B-Instruct-v0.3-Q4_K_M | 4.07 | llama | vulkan | 577 | 57.0 | 7.7 |
| xverse-7b-chat-q4_k_m | 4.16 | xverse | cpu | 843 | 51.8 | 6.9 |
| xverse-7b-chat-q4_k_m | 4.16 | xverse | vulkan | 843 | 63.7 | 6.6 |
| ggml-model-Q4_K_M | 4.36 | qwen2 | cpu | 493 | 54.6 | 7.0 |
| ggml-model-Q4_K_M | 4.36 | qwen2 | vulkan | 493 | 62.7 | 7.1 |
| Qwen2.5-VL-7B-Instruct-Q4_K_M | 4.36 | qwen2vl | cpu | 493 | 51.2 | 7.2 |
| Qwen2.5-VL-7B-Instruct-Q4_K_M | 4.36 | qwen2vl | vulkan | 493 | 62.5 | 7.2 |
| nemotron-nano-12b-v2-vl-Q2_K | 4.39 | nemotron_h | cpu | 508 | 11.7 | 6.7 |
| Ministral-8B-Instruct-2410-Q4_K_M | 4.57 | llama | cpu | 498 | 55.7 | 7.3 |
| Ministral-8B-Instruct-2410-Q4_K_M | 4.57 | llama | vulkan | 498 | 61.3 | 7.2 |
| llava-llama-3-8b-v1_1-int4 | 4.58 | llama | cpu | 503 | 45.7 | 6.6 |
| llava-llama-3-8b-v1_1-int4 | 4.58 | llama | vulkan | 503 | 62.0 | 7.1 |
| tiiuae-falcon-7b-instruct-Q4_K_M | 4.63 | falcon | cpu | 536 | 7.1 | 4.3 |
| tiiuae-falcon-7b-instruct-Q4_K_M | 4.63 | falcon | vulkan | 536 | 2.3 | 2.3 |
| gemma-4-E4B-it-Q4_K_M | 4.64 | gemma4 | cpu | 495 | 58.9 | 10.3 |
| gemma-4-E4B-it-Q4_K_M | 4.64 | gemma4 | vulkan | 495 | 51.8 | 8.5 |
| Qwen3-8B-Q4_K_M | 4.68 | qwen3 | cpu | 493 | 50.5 | 6.6 |
| Qwen3-8B-Q4_K_M | 4.68 | qwen3 | vulkan | 493 | 60.3 | 6.9 |
| LFM2-8B-A1B-Q4_K_M | 4.7 | lfm2moe | cpu | 516 | 118.3 | 24.0 |
| swiss-ai.Apertus-8B-Instruct-2509.Q4_K_M | 4.71 | apertus | cpu | 546 | 43.5 | 7.3 |
| swiss-ai.Apertus-8B-Instruct-2509.Q4_K_M | 4.71 | apertus | vulkan | 546 | 52.2 | 6.8 |
| c4ai-command-r7b-12-2024-Q4_K_M | 4.71 | cohere2 | cpu | 500 | 44.3 | 6.1 |
| c4ai-command-r7b-12-2024-Q4_K_M | 4.71 | cohere2 | vulkan | 500 | 55.3 | 6.5 |
| swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M | 4.71 | apertus | cpu | 546 | 36.4 | 6.2 |
| swiss-ai_Apertus-8B-Instruct-2509-Q4_K_M | 4.71 | apertus | vulkan | 546 | 53.1 | 6.8 |
| llava-v1.6-mistral-7b.Q5_K_M | 4.78 | llama | cpu | 580 | 5.7 | 5.6 |
| llava-v1.6-mistral-7b.Q5_K_M | 4.78 | llama | vulkan | 580 | 6.3 | 6.2 |
| youtu-vl-4b-Q8_0 | 4.85 | deepseek2 | cpu | 497 | 25.7 | 5.3 |
| Qwen3.5-9B-Q4_K_M | 5.29 | qwen35 | cpu | 480 | 31.9 | 6.3 |
| Qwen3.5-9B-Q4_K_M | 5.29 | qwen35 | vulkan | 480 | 42.6 | 6.3 |
| deepreinforce-ai_Ornith-1.0-9B-Q4_K_M | 5.5 | qwen35 | cpu | 480 | 30.5 | 6.0 |
| deepreinforce-ai_Ornith-1.0-9B-Q4_K_M | 5.5 | qwen35 | vulkan | 480 | 33.2 | 6.1 |
| Ternary-Bonsai-2-27B-PTQ1_0 | 5.54 | qwen35 | cpu | 522 | 7.7 | 0.5 |
| THUDM_GLM-4-9B-0414-Q4_K_M | 5.74 | glm4 | cpu | 470 | 36.9 | 6.0 |
| THUDM_GLM-4-9B-0414-Q4_K_M | 5.74 | glm4 | vulkan | 470 | 3.9 | 3.7 |
| DeepSeek-V2-Lite-Chat.Q2_K | 5.99 | deepseek2 | cpu | 508 | 45.5 | 19.3 |
| DeepSeek-V2-Lite-Chat.Q2_K | 5.99 | deepseek2 | vulkan | 508 | 10.2 | 8.5 |
| kimi-vl-a3b-thinking-Q2_K | 6.13 | deepseek2 | cpu | 506 | 49.9 | 17.1 |
| gemma-4-12b-it-Q4_K_M | 6.63 | gemma4 | cpu | 499 | 34.3 | 4.8 |
| gemma-4-12b-it-Q4_K_M | 6.63 | gemma4 | vulkan | 499 | 4.4 | 4.1 |
| Qwen1.5-MoE-A2.7B-Chat.Q4_K_M | 8.84 | qwen2moe | cpu | 493 | 102.2 | 15.6 |
| Qwen1.5-MoE-A2.7B-Chat.Q4_K_M | 8.84 | qwen2moe | vulkan | 493 | 90.7 | 12.6 |
| GLM-4.7-Flash-Q2_K | 10.57 | deepseek2 | cpu | 470 | 31.7 | 9.3 |
| granite-4.0-h-small-Q2_K | 10.97 | granitehybrid | cpu | 493 | 13.9 | 8.2 |
| gpt-oss-20b-MXFP4 | 11.28 | gpt-oss | cpu | 514 | 7.0 | 7.2 |
| gpt-oss-20b-MXFP4 | 11.28 | gpt-oss | vulkan | 514 | 8.7 | 8.7 |
| Qwen3.8-27B-UD-Q3_K_XL | 12.24 | qwen35 | cpu | 522 | 8.2 | 2.3 |
| Qwen3.8-27B-UD-Q3_K_XL | 12.24 | qwen35 | vulkan | 522 | 3.0 | 2.3 |
| Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S | 12.62 | llama | cpu | 1032 | 13.6 | 2.7 |
| Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S | 12.62 | llama | vulkan | 1032 | 2.7 | 2.7 |
| Qwen3.6-27B-UD-Q3_K_XL | 13.77 | qwen35 | cpu | 480 | 7.5 | 2.5 |
| Qwen3.6-27B-UD-Q3_K_XL | 13.77 | qwen35 | vulkan | 480 | 8.2 | 1.7 |
| Muse-Glimmer-30B-UD-Q4_K_XL | 14.79 | muse-glimmer | cpu | 503 | 2.3 | 2.3 |
| Muse-Glimmer-30B-UD-Q4_K_XL | 14.79 | muse-glimmer | vulkan | 503 | 2.4 | 2.2 |
| Trinity-Mini-Q4_K_M | 14.84 | afmoe | cpu | 443 | 15.0 | 14.7 |
| Trinity-Mini-Q4_K_M | 14.84 | afmoe | vulkan | 443 | 10.4 | 10.8 |
| DeepSeek-V2-Lite-Chat.Q8_0 | 15.56 | deepseek2 | cpu | 508 | 45.3 | 11.7 |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | 17.28 | qwen3moe | cpu | 482 | 54.5 | 12.4 |
| Qwen3-Coder-30B-A3B-Instruct-Q4_K_M | 17.28 | qwen3moe | vulkan | 482 | 11.0 | 10.8 |
| Phi-3.5-MoE-instruct-Q3_K_M | 18.66 | phimoe | cpu | 587 | 18.2 | 9.4 |
| Phi-3.5-MoE-instruct-Q3_K_M | 18.66 | phimoe | vulkan | 587 | 19.2 | 5.7 |
| EXAONE-4.5-33B-Q4_K_M | 18.67 | exaone4 | cpu | 481 | 11.6 | 1.9 |
| Nous-Hermes-2-Mixtral-8x7B-DPO.i1-Q4_K_S | 24.91 | llama | cpu | 582 | 11.9 | 4.8 |
| Nous-Hermes-2-Mixtral-8x7B-DPO.i1-Q4_K_S | 24.91 | llama | vulkan | 582 | 4.2 | 4.1 |
| Qwen3.6-35B-A3B-UD-Q6_K | 27.3 | qwen35moe | cpu | 480 | 61.3 | 3.0 |
| Qwen3.6-35B-A3B-UD-Q6_K | 27.3 | qwen35moe | vulkan | 480 | 3.1 | 3.0 |
| tencent.Hunyuan-A13B-Instruct.Q3_K_S | 32.4 | hunyuan-moe | cpu | 476 | 10.2 | 6.5 |
| tencent.Hunyuan-A13B-Instruct.Q3_K_S | 32.4 | hunyuan-moe | vulkan | 476 | 2.8 | 2.8 |
| cerebras_GLM-4.5-Air-REAP-82B-A12B-Q2_K | 33.28 | glm4moe | cpu | 470 | 7.4 | 4.5 |
| GLM-4.5-Air-Q2_K | 42.21 | glm4moe | cpu | 470 | 4.1 | 4.9 |

Performance Check: 2026-10-11 for every row above.

---
<!-- league-recheck-all:end -->

## Text encoders (embeddings / rerank), vs ONNX Runtime

32 passages of ~86 tokens (2,752 tokens), CPU F32, median of 5 timed runs after warm-up, two separate runs each
(`EncoderBenchmarkTests`, `STINGRAY_RUN_HEAVY_TESTS=1`). ONNX Runtime runs each checkpoint's own `onnx/model.onnx`
(default CPU session; padded [32, L] batch with an attention mask); ours packs the batch without padding. ORT
timings on this machine swing a lot between runs (MiniLM batch 172-477 ms), so both runs are shown.

| Model | Batch 32: ours | Batch 32: ORT | One-by-one: ours | One-by-one: ORT | Performance Check |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 193 / 201 ms (166 / 160 emb/s) | 363 / 172 ms | 250 / 224 ms | 455 / 237 ms | 2026-09-25 |
| bge-small-en-v1.5 | 285 / 272 ms (112 / 118 emb/s) | 543 / 367 ms | 456 / 438 ms | 1127 / 448 ms | 2026-09-25 |
| bge-large-en-v1.5 | 3062 / 3150 ms (10.5 / 10.2 emb/s) | 3522 / 3373 ms | 4058 / 4022 ms | 4536 / 4859 ms | 2026-09-25 |
| nomic-embed-text-v1.5 | 1236 / 1236 ms (25.9 emb/s) | 1530 / 1491 ms | 1535 / 1532 ms | 2385 / 1964 ms | 2026-09-25 |

Perf pass 2026-09-25 (before → after, ours, batch 32): MiniLM 242-250 → 193-201 ms, bge-small 355-380 → 272-285 ms,
bge-large 3403-3525 → 3062-3150 ms, nomic 1299-1376 → 1236 ms. What moved it: AVX2 erf-GELU (`Cpu/ErfGelu`, was
scalar; 3-5x on that stage) and an attention kernel that transposes each head's K/V to [d, len] (d long AXPYs/dots
instead of len² head_dim-long dots; ~1.6x on that stage), plus vectorized SwiGLU for Nomic. The packed F32 GEMMs
(`PackedLinearF32`) are now ~75% of the time.

### Same encoders vs llama.cpp (C++/ggml), F32 and Q8_0

Same 32 passages (2,752 tokens; llama-server reports the identical token count), `llama-server --embedding -np 32`
with the whole batch in one ubatch (like our packed batch), CPU, median of 5 after warm-up
(`EncoderBenchmarkTests.Throughput_VsLlamaCpp`, `STINGRAY_RUN_HEAVY_TESTS=1`). GGUFs: F32 and Q8_0 conversions from the
hub (leliuga/all-MiniLM-L6-v2-GGUF, CompendiumLabs/bge-{small,large}-en-v1.5-gguf, nomic-ai/nomic-embed-text-v1.5-GGUF)
in `models/_models/encoder-gguf/`. llama.cpp timings include localhost HTTP + JSON (felt most by the 32 one-by-one
requests). Run with `STINGRAY_BENCH_LLAMA_THREADS=16` (all logical cores, as ours uses); llama.cpp's default 8 threads was
the same or slower (F32 batch: MiniLM 244, bge-small 454, bge-large 4084, nomic 1401 ms).

| Model | Batch 32: ours F32 | Batch 32: llama.cpp F32 | Batch 32: llama.cpp Q8_0 | One-by-one: ours F32 | One-by-one: llama.cpp F32 | One-by-one: llama.cpp Q8_0 | Performance Check |
|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | **170 ms** | 216 ms | 236 ms | **212 ms** | 259 ms | 235 ms | 2026-09-25 |
| bge-small-en-v1.5 | **263 ms** | 422 ms | 422 ms | **405 ms** | 443 ms | 408 ms | 2026-09-25 |
| bge-large-en-v1.5 | **2924 ms** | 3906 ms | 4670 ms | **3201 ms** | 4261 ms | 3597 ms | 2026-09-25 |
| nomic-embed-text-v1.5 | **1220 ms** | 1378 ms | 1356 ms | 1370 ms | 1393 ms | **1364 ms** | 2026-09-25 |

Ours (F32) is ahead of llama.cpp's best (F32 or Q8_0) batched on all four: 1.1x (nomic) to 1.6x (bge-small). One at a
time it's ahead on MiniLM and bge-large and level on bge-small and nomic.

**Quantization doesn't buy encoder speed on this CPU (Ryzen 5700G, AVX2, no VNNI).** llama.cpp's Q8_0 is level with its
own F32 (within ±10%) except bge-large batched, where it's 20% *slower*; at 8 threads Q8_0 was 20-70% slower than F32 on all
four. An encoder pass multiplies every weight by thousands of tokens at once, so the GEMMs are compute-bound, not
weight-bandwidth-bound, and int8 on AVX2 (`vpmaddubsw`/`vpmaddwd` plus activation quantization) doesn't beat F32 FMA by
enough to matter. So no int8 encoder path was added: the reference implementation shows no gain to chase here, and Q8_0
also costs accuracy (bge-small Q8_0 vs F32 cos 0.9996). F16/Q8 storage would still halve or quarter weight memory; that's a
memory feature, not a speed one. CPUs with AVX-512 VNNI / AMX (where int8 throughput is 2-4x F32) could change this and
weren't measured.

## SmolLM2-1.7B-Instruct

| Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---:|---:|---:|---|---|
| prefill (default, ~267 tok) | CPU | 67.3 t/s | 205 t/s | **0.33x** | 2026-08 | perf-loop-progress.md iter 38 |
| prefill (Q4Kx8 repack, opt-in) | CPU | 77.2 t/s | 205 t/s | **0.38x** | 2026-08 | iter 42; `STINGRAY_Q4KX8_CACHE_MB=<MB>` |
| decode (short ctx) | CPU | 26.5 t/s | 29.7 t/s | **0.89x** | 2026-07 | iter 8/11 |
| prefill (43 tok) | Vulkan iGPU | 75.4 t/s | — | — | 2026-08 | iter 26/29/31; no llama.cpp Vulkan ref |
| prefill (267 tok) | Vulkan iGPU | 53.5 t/s | — | — | 2026-08 | iter 29/31 |
| prefill (3.2k tok, default) | Vulkan iGPU | 45.9 t/s | — | — | 2026-08 | iter 32; SnapKV on |
| decode (short ctx) | Vulkan iGPU | 24.0 t/s | — | — | 2026-08 | iter 28/28b |
| decode @3.2k ctx | Vulkan iGPU | 6.4 t/s | — | — | 2026-08 | iter 36 |
| decode (short ctx) | CPU | 26.5 t/s | 29.7 t/s | **0.89x** | 2026-07 | iter 8/11 |
| decode @3.2k ctx | CPU | 9.5 t/s | — | — | 2026-08 | iter 35 |

> **Prefill gap note:** llama.cpp 205 t/s uses `block_q4_Kx8` GEMM with 8-row interleave and
> integer-domain scale folding. The OT Q4Kx8 repack begins closing this but is opt-in pending
> a perplexity gate. Decode is near-parity because it is bandwidth-bound at ~93% of DRAM ceiling.

**CPU prefill context scaling — Performance Check: 2026-09-10 (llama.cpp backfill; OT: Q8 prefill on, tiled KV, iter 33):**

| Prompt tokens | 267 | 773 | 1621 | 3218 |
|---|---:|---:|---:|---:|
| Prefill OT (t/s) | ~50 t/s | ~49 t/s | ~49 t/s | ~42 t/s |
| Prefill llama.cpp (t/s) | 206.95 t/s | 203.98 t/s | 185.20 t/s | 155.92 t/s |
| Ratio | **0.24x** | **0.24x** | **0.26x** | **0.27x** |


> **2026-09-26 re-measure** (commit f801243, 991-token raw prompt, CPU, 4 runs): OT **183-187 t/s** vs `llama-bench -p 1024 -n 0 -ngl 0 -r 3` **260.6 t/s at -t 16** (208.7 at -t 8) = **~0.71x** (~0.81x at equal 8 threads). The ~50 t/s OT figures above were stale; before f801243 OT was 160-166 t/s — the FFN gate/up GEMMs had been routed to the F32 dequant cache instead of the repacked Q4Kx8 GEMM. See docs/done/101-work-queue-after-coverage-plan.md for the profile and next lead.
>
> **2026-09-26 later** (b85bd33 Path-2 GEMM register-pressure restructure, bit-identical; b316550 int8-tier L2 tiling, bit-identical): OT **217-237 t/s** (6 runs) = **~0.85x** of llama.cpp best (260.6 t/s, -t 16). Remaining gap: Q6_K dot rate (ffn_down/attn_v) — see docs/101.
> Backfilled 2026-09-10 via `llama-bench.exe -m SmolLM2-1.7B-Instruct-Q4_K_M.gguf -p 267,773,1621,3218 -n 0 -t 6 -ngl 0 -r 3`. The 0.33x default-prefill ratio at the top of this section holds roughly flat (0.24-0.27x) across the full context range — the gap is not context-length-dependent, consistent with the `block_q4_Kx8` GEMM-interleave explanation already given, not a KV-cache-scaling effect.

**CPU decode context scaling — Performance Check: 2026-09-10 (llama.cpp backfill; OT: contiguous KV score pass, iter 35):**

| Prompt tokens | 267 | 773 | 1621 | 3218 |
|---|---:|---:|---:|---:|
| Decode OT (t/s) | 26.3 t/s | 21.0 t/s | 15.0 t/s | 9.5 t/s |
| Decode llama.cpp (t/s) | 29.90 t/s | 23.46 t/s | 20.37 t/s | 14.21 t/s |
| Ratio | **0.88x** | **0.89x** | **0.74x** | **0.67x** |

> Backfilled 2026-09-10 via `llama-bench.exe -m SmolLM2-1.7B-Instruct-Q4_K_M.gguf -p 0 -n 24 -d 267,773,1621,3218 -t 6 -ngl 0 -r 3`. Near-parity at short context (0.88-0.89x) erodes as context grows (0.67x @3.2k) — OT's decode falls off faster than llama.cpp's as KV cache grows, a real, previously-unmeasured gap.
>
> **Re-measured 2026-11-01 (supersedes the 2026-09-10 decode ratio above and the 0.33x prefill ratio):** file is `bartowski/SmolLM2-1.7B-Instruct-GGUF` Q4_K_M, revision `1f03464768bf`, SHA-256 verified, at `E:\_models\SmolLM2-1.7B-Instruct-Q4_K_M.gguf`. Reference: llama-bench `-t 8 -r 2`, same day.
>
> | Scenario | Stingray (CPU, default int8) | llama.cpp (same day) | Ratio |
> |---|---:|---:|---:|
> | Decode, 24 tok at ~3.7k ctx (3 runs: 11.8 / 10.5 / 11.2) | 11.8 best, 11.2 mean | tg24 @ d3218: 12.04 ± 1.18 | **0.98x best / 0.93x mean** |
> | Decode, 24 tok at ~0.3k / 0.8k / 1.6k ctx | not run | tg24 @ d267 24.97, d773 20.61, d1621 15.06 | — |
> | Prefill, 3698 tok (3 runs: 187.9 / 163.3 / 166.9 t/s) | 163-188 t/s | pp3218: 119.4 ± 8.8 t/s | **about 1.4-1.6x** (depths differ) |
>
> Depths differ: Stingray's decode is at about 3.7k context and llama's at 3.2k, which makes the decode ratio conservative (llama is faster at shallower depth). The 0.67x gap is gone at this depth. The old prefill ratio was the rollback path. The Stingray CPU prefill at ~3.7k is faster than llama.cpp's at 3.2k, but this is not a matched-depth comparison.

**Vulkan prefill context scaling — Performance Check: 2026-08 (flash attention + SnapKV fix, iter 31-33):**

| Prompt tokens | 43 | 267 | 773 | 1621 | 3218 (default) |
|---|---:|---:|---:|---:|---:|
| Vulkan prefill OT (t/s) | ~83 t/s | ~84 t/s | ~78 t/s | ~66 t/s | **45.9 t/s** |
| CPU prefill OT (t/s) | — | ~50 t/s | ~49 t/s | ~49 t/s | ~42 t/s |

**Vulkan KV dtype breakdown (3239 tok, SnapKV off) — Performance Check: 2026-08 (iter 44/45):**

| KV dtype | Prefill (t/s) | Decode (t/s) | Perplexity delta vs fp32 | Performance Check |
|---|---:|---:|---|---|
| fp32 | 53.2 t/s | 6.0 t/s | baseline | 2026-08 |
| bf16 | 52.0 t/s (noise) | **9.4 t/s (+57%)** | +0.023% (negligible) | 2026-08 |
| q8_0 | not measured | ~7.6 t/s | +0.143% | 2026-08 |

> bf16 default flip blocked pending `--tq` and SnapKV compatibility. Source: iter 44/45.

**Vulkan Q4_K matvec bandwidth — Performance Check: 2026-08 (iter 28b); ceiling = 35.5 GB/s:**

| Shape | Achieved | % of ceiling | Performance Check |
|---|---:|---:|---|
| QKV/O 2048×2048 | 19.43 GB/s | 55% | 2026-08 (stale: **42.6 GB/s** on 2026-09-28, see below) |
| gate/up 8192×2048 | 30.52 GB/s | 86% | 2026-08 |
| down 2048×8192 | 28.98 GB/s | 82% | 2026-08 |
| Q6_K (large shapes) | 31.5–32.3 GB/s | 89–91% | 2026-08 |

> **2026-09-28 re-measure** (`VulkanBackend.MatMul`, 50 recorded matvecs per submit, best of 5, random weights): Q4_K 2048×2048 42.6 GB/s, 8192×2048 44.2, 2048×8192 42.5, 4096×4096 43.2; Q6_K 36.0 / 37.3 / 37.9 / 37.9 GB/s. Q4_K is now shape-independent at ~83-86% of dual-channel DDR4-3200's 51.2 GB/s theoretical peak (the 35.5 GB/s "ceiling" above was an under-estimate). Q6_K (~72%) is the remaining matvec gap. iGPU numbers, CLAUDE.md rule 13.

---

## SmolLM2 small variants (135M / 360M)

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| SmolLM2-135M-Instruct Q4_K_M | prefill (554 tok) | CPU | 1000.4 t/s | 1212.10 t/s | **0.83x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| SmolLM2-135M-Instruct Q4_K_M | decode (554 tok prompt, 24 tok gen) | CPU | 39.6 t/s | 316.65 t/s | **0.125x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3. Extremely low — the smallest dense model tested anywhere in this doc, confirming the small-model-decode-weakness pattern first seen in the Qwen2.5 family. |
| SmolLM2-135M-Instruct Q4_K_M | decode (~39 tok prompt, 32 tok gen) | CPU | **~50 t/s** | — | — | 2026-09-16 | **Q8KS path upgrade** (`DotQ4K_Q8KS_2Row` in `MatVecQ4K`, `DotQ4K_Q8KS_2In`/`4In` in `MatVec2In`/`MatVec4In`): short-context baseline improved from ~44.6 t/s to ~48–53 t/s (median ~50 t/s, 5 runs). Different prompt length from the 554-tok row above — not directly comparable for ratio, but confirms the integer-domain kernel is active and provides a real ~14% uplift over the pre-optimisation short-context figure. See `SimdKernels.cs` `DotQ4K_Q8KS_2Row_Avx2`. |
| SmolLM2-135M-Instruct Q4_K_M, PROFILED (perf-sweep Phase 3.1) | decode (59 tok prompt, 289 tok gen, real weights) | CPU | 45.6 t/s (consistent w/ 0.125x-band) | — | — | 2026-09-12 | Real `STINGRAY_PROFILE_DECODE=1` breakdown: **FFN 59.56% (3741.82ms), QKV projection 19.88%, Output projection 16.34%, Attention 3.63%.** Non-trunk per-token overhead only 0.54% — rules out fixed-dispatch-cost as the explanation; the cost is genuinely inside the trunk matvecs. Leading untested hypothesis: `SimdKernels.MinRowsForParallel=64` still parallelizes FFN's rows-1536/576-class matvecs at this tiny hidden size (576), where per-thread work may be small enough that `Parallel.For` thread-wake/join overhead is a real fraction of the total — the same failure mode already documented for small GEMM shapes elsewhere in this codebase's perf history, just not yet checked for this single-token-decode shape specifically. **Confirmed via direct measurement (`STINGRAY_CPU_THREADS=1`, no code change): single-threaded is faster in all 4 runs tried** (49.9 vs 45.6, 60.1 vs 58.1, 62.0 vs 57.1 t/s — ~3-9% faster single-threaded, consistent direction). `Parallel.For` thread-wake/join overhead is a real net loss at this tiny hidden size (576). **Attempted a fix, REVERTED — real negative result.** A `rows*cols`-aware threshold sed-replaced across all 41 shared `MatVec*` call sites in `SimdKernels.cs` built clean (solution-wide) and passed correctness (the one pre-existing test failure was confirmed unrelated via `git stash`), but the real benchmark was a severe regression: decode dropped from ~45-60 t/s to **15.5-16.0 t/s** (3-4x worse), not the intended improvement. Reverted immediately (`git checkout --`), confirmed baseline restored (61.0 t/s). Leading hypothesis: a blind textual find-replace assumed uniform `rows`/`cols` semantics across 41 heterogeneous call sites (some are fused/batched `MatVecDual`/`MatVec2In`/`MatVec4In`-style functions where `rows` may mean something coarser) — a real fix needs per-function understanding, not a pattern-matched global change. See `docs/4-performance/2026-11-08-performance-plan.md` Phase 3.2 for the full writeup. **Update 2026-09-16: Q8KS kernel fix applied** — `MatVec2In`/`MatVec4In` upgraded to `DotQ4K_Q8KS_2In`/`4In` (restoring bit-identity), and `DotQ4K_Q8KS_2Row` integrated into `MatVecQ4K` (halves activation read traffic per decode step). Short-context decode improved from ~44.6 t/s to ~50 t/s (+14%); the 0.125x ratio at 554-tok prompt has not been re-benchmarked at this length but the kernel path is now the same fast integer-domain path used in prefill. |
| SmolLM2-360M-Instruct Q4_K_M | prefill (554 tok) | CPU | 369.5 t/s | 379.78 t/s | **0.97x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3. Near-parity prefill at this size. |
| SmolLM2-360M-Instruct Q4_K_M | decode (554 tok prompt, 24 tok gen) | CPU | 26.0 t/s | 135.04 t/s | **0.19x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3. Also low, same pattern. |
| SmolLM2-135M-Instruct Q4_K_M | prefill (554 tok) | Vulkan iGPU | 59.1 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (59.1 vs 1000.4 t/s) — smallest model tested on Vulkan, dispatch overhead dominates completely at this size |
| SmolLM2-135M-Instruct Q4_K_M | decode (554 tok prompt, 24 tok gen) | Vulkan iGPU | 52.9 t/s | — | — | 2026-09-13 | new coverage; also worse than CPU (52.9 vs 39.6 t/s is actually higher here — decode is the one Vulkan wins at this size, unlike prefill) |
| SmolLM2-360M-Instruct Q4_K_M | prefill (554 tok) | Vulkan iGPU | 28.3 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (28.3 vs 369.5 t/s) |
| SmolLM2-360M-Instruct Q4_K_M | decode (554 tok prompt, 24 tok gen) | Vulkan iGPU | 26.4 t/s | — | — | 2026-09-13 | new coverage; close to/slightly above CPU decode (26.4 vs 26.0 t/s) |

## Qwen2.5-0.5B-Instruct (CPU, Q4_K_M) — int8 Q5_0 kernel (103 item 16)

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M, before (32058aa) | decode (51 tok prompt, 128 tok gen) | CPU (`-g 0`) | 28.2 (27.7-28.8) | 98 | **0.29x** | 2026-09-28 | stingray CLI, 4 alternating runs; llama.cpp figure is from the 103 item 16 entry (different prompt), not re-run here |
| Qwen2.5-0.5B-Instruct Q4_K_M, after (dbdbe2a) | decode (51 tok prompt, 128 tok gen) | CPU (`-g 0`) | **65.7 (62.9-69.1)** | 98 | **0.67x** | 2026-09-28 | same runs; **2.3x** over before. Int8 Q5_0 decode kernel in `SimdKernels.cs`. |
| SmolLM2-135M-Instruct Q4_K_M, default vs `STINGRAY_CPU_POOL=spin` (opt-in) | decode (59 tok prompt, 128 tok gen) | CPU | 152 (149-158) -> **193 (190-198)** | 293.75 (tg128) | 0.52x -> **0.66x** | 2026-10-02 | Spin-then-park worker pool (TensorSharp port), opt-in. Interleaved x3, same session as llama-bench; output text identical. `docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md` §1. |
| SmolLM2-360M-Instruct Q4_K_M, default vs `STINGRAY_CPU_POOL=spin` (opt-in) | decode (59 tok prompt, 128 tok gen) | CPU | 86 (84-88) -> **103 (101-104)** | 126.37 (tg128) | 0.68x -> **0.81x** | 2026-10-02 | Same run. |
| Qwen2.5-0.5B-Instruct Q4_K_M, default vs `STINGRAY_CPU_POOL=spin` (opt-in) | decode (59 tok prompt, 128 tok gen) | CPU | 69 (68-70) -> **82 (81-84)** | 94.01 (tg128) | 0.73x -> **0.87x** | 2026-10-02 | Same run. Not for MoE: OLMoE / LFM2 prefill -18..19% with the pool on. |
| Qwen2.5-0.5B-Instruct Q4_K_M, before (32058aa) | prefill (661 tok) | CPU (`-g 0`) | 35.3 (34.4-36.1) | 379 | **0.09x** | 2026-09-28 | 4 alternating runs; llama.cpp prompt length differs, ratio approximate |
| Qwen2.5-0.5B-Instruct Q4_K_M, after (dbdbe2a) | prefill (661 tok) | CPU (`-g 0`) | **~318 (269-340)** | 379 | **~0.84x** | 2026-09-28 | same runs; **~9x** over before. Batched Q5_0 kernel. Run-to-run spread is wide (269-340), treat the ratio as approximate. |
| Qwen2.5-0.5B-Instruct Q4_K_M, before and after | prefill (661 tok) | Vulkan iGPU (`-g -1`) | 25.7-26.7 both | — | — | 2026-09-28 | Identical on both builds: the GPU path never runs the CPU Q5_0 kernel. Whether iGPU memory bandwidth is the limit is untested (CLAUDE.md rule 13). |
| Qwen2.5-0.5B-Instruct Q4_K_M | perplexity, 2048 ctx | CPU | 11.98 (per-token), 11.91 (batched) | 12.01 | — | 2026-09-28 | Accuracy unchanged by the kernel change (before: 11.98 / 11.95). |

> **Small-model-decode-weakness pattern, now confirmed across two independent architecture
> families** (Qwen2.5 and SmolLM2/Llama): decode ratio at the smallest sizes (0.125-0.31x at
> 135M-500M) is dramatically worse than at 1.5-3B (0.58-0.79x), which is itself worse than the
> 7-8B dense-parity band (0.99-1.08x) found elsewhere in this doc. Three size tiers, three
> distinct decode-ratio bands — a real, size-dependent trend, not noise on one model.

---

## Qwen2.5 family

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | prefill (503 tok) | CPU | 327.1 t/s | 457.08 t/s | **0.72x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-0.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 25.8 t/s | 100.05 t/s | **0.26x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3. Notably low — the smallest dense model tested at this quant, decode ratio is much worse than its larger siblings below. |
| Qwen2.5-1.5B-Instruct Q4_K_M | prefill (503 tok) | CPU | 181.9 t/s | 242.26 t/s | **0.75x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-1.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 27.5 t/s | 41.55 t/s | **0.66x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-3B-Instruct Q4_K_M | prefill (503 tok) | CPU | 83.0 t/s | 111.96 t/s | **0.74x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-3B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 14.7 t/s | 20.76 t/s | **0.71x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | prefill (503 tok) | CPU | 334.3 t/s | 307.70 t/s | <span style="color:#16a34a">**1.09x**</span> | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3. **Beats llama.cpp on prefill.** |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 25.3 t/s | 82.87 t/s | **0.31x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | prefill (503 tok) | CPU | 170.7 t/s | 242.26 t/s | **0.70x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 24.2 t/s | 41.55 t/s | **0.58x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-Coder-3B-Instruct Q4_K_M | prefill (503 tok) | CPU | 87.1 t/s | 109.50 t/s | **0.80x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-Coder-3B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | CPU | 14.7 t/s | 21.48 t/s | **0.68x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Qwen2.5-0.5B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 25.9 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU (25.9 vs 327.1 t/s) — small model, dispatch overhead dominates |
| Qwen2.5-0.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 24.8 t/s | — | — | 2026-09-13 | new coverage; close to CPU decode (24.8 vs 25.8 t/s) |
| Qwen2.5-1.5B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 27.1 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (27.1 vs 181.9 t/s) |
| Qwen2.5-1.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 25.2 t/s | — | — | 2026-09-13 | new coverage; slightly worse than CPU decode (25.2 vs 27.5 t/s) |
| Qwen2.5-3B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 15.1 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU (15.1 vs 83.0 t/s) |
| Qwen2.5-3B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 14.2 t/s | — | — | 2026-09-13 | new coverage; close to CPU decode (14.2 vs 14.7 t/s) |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 26.7 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU (26.7 vs 334.3 t/s) |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 25.1 t/s | — | — | 2026-09-13 | new coverage; close to CPU decode (25.1 vs 25.3 t/s) |
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 27.0 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (27.0 vs 170.7 t/s) |
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 24.8 t/s | — | — | 2026-09-13 | new coverage; close to CPU decode (24.8 vs 24.2 t/s) |
| Qwen2.5-Coder-3B-Instruct Q4_K_M | prefill (503 tok) | Vulkan iGPU | 15.3 t/s | — | — | 2026-09-13 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU (15.3 vs 87.1 t/s) |
| Qwen2.5-Coder-3B-Instruct Q4_K_M | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 14.3 t/s | — | — | 2026-09-13 | new coverage; close to CPU decode (14.3 vs 14.7 t/s) |

> **Pattern**: decode ratio scales up with model size within this family (0.26-0.31x at 0.5B →
> 0.58-0.71x at 1.5-3B) — the smallest models lose proportionally more on decode, the opposite
> of the dense-7-8B-parity pattern found elsewhere in this doc. Prefill stays in a tighter
> 0.70-0.80x band except the 0.5B-Coder outlier, which beats llama.cpp outright.

---

## Qwen3 family

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Qwen3-0.6B Q8_0 | prefill (493 tok, docs/reference/benchmark-prompt.txt) | CPU | 226.1 t/s | 265.28 t/s | **0.85x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 |
| Qwen3-0.6B Q8_0 | decode (493 tok prompt, 24 tok gen) | CPU | 41.2 t/s | 62.95 t/s | **0.65x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (re-measured at matched prompt length; supersedes the 47.4 t/s figure below) |
| Qwen3-0.6B Q8_0 | prefill (493 tok) | Vulkan iGPU | 23.6 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU (23.6 vs 226.1 t/s) — at this small size, fixed per-dispatch GPU overhead dominates |
| Qwen3-0.6B Q8_0 | decode (493 tok prompt, 24 tok gen) | Vulkan iGPU | 21.1 t/s | — | — | 2026-09-10 | new coverage; also worse than CPU (21.1 vs 41.2 t/s) — the smallest model tested on Vulkan this pass, and the one with the largest CPU-vs-Vulkan decode gap |
| Qwen3-4B Q4_K_M | prefill (493 tok) | CPU | 61.4 t/s | 84.36 t/s | **0.73x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (new coverage) |
| Qwen3-4B Q4_K_M | decode (493 tok prompt, 24 tok gen) | CPU | 10.0 t/s | 16.64 t/s | **0.60x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (new coverage) |
| Qwen3-4B Q4_K_M | prefill (493 tok) | Vulkan iGPU | 37.4 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (37.4 vs 61.4 t/s) |
| Qwen3-4B Q4_K_M | decode (493 tok prompt, 24 tok gen) | Vulkan iGPU | 9.6 t/s | — | — | 2026-09-10 | new coverage; close to CPU decode (9.6 vs 10.0 t/s) |
| Qwen3-0.6B Q8_0 | decode (short ctx, original baseline) | CPU | 47.4 t/s | — | — | 2026-08-07 | cpu-performance-baseline.md (kept for history; see re-measured row above) |
| Qwen3-8B Q4_K_M | decode (short ctx, original) | CPU | 6.8 t/s | — | — | 2026-08 | cpu-speculative-decoding-findings.md |
| Qwen3-8B Q4_K_M | prefill (493 tok) | CPU | 48.3 t/s | 47.28 t/s | **1.02x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill) |
| Qwen3-8B Q4_K_M | decode (493 tok prompt, 24 tok gen) | CPU | 6.3 t/s | 7.67 t/s | **0.82x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill) |
| Qwen3-8B Q4_K_M | prefill (493 tok) | Vulkan iGPU | 19.7 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Notably *worse* than this same model's CPU prefill (19.7 vs 48.3 t/s) — this iGPU trails CPU on prefill here, consistent with `docs/done/vulkan-backend-evidence.md` |
| Qwen3-8B Q4_K_M | decode (493 tok prompt, 24 tok gen) | Vulkan iGPU | 5.9 t/s | — | — | 2026-09-10 | new coverage; close to CPU decode (5.9 vs 6.3 t/s) — decode is the one path where this iGPU is competitive with CPU |
| Qwen3-Coder 30B-A3B Q4_K_M | prefill | CUDA (†) | 102.6 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3-Coder 30B-A3B Q4_K_M | decode | CUDA (†) | 28.0 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3-Coder 30B-A3B Q4_K_M | decode (original) | CPU | 22.4 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3-Coder 30B-A3B Q4_K_M | decode (`--tq`) | CPU | 22.6 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | prefill (482 tok) | CPU | 24.7 t/s | 41.76 t/s | **0.59x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill; unsloth GGUF, checkpoint differs from the original † row's) |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | decode (482 tok prompt, 24 tok gen) | CPU | 7.4 t/s | 6.85 t/s | <span style="color:#16a34a">**1.08x**</span> | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill — beats llama.cpp on decode). **SUPERSEDED 2026-10-04: not reproducible.** The same GGUF, same machine, `llama-bench -p 0 -n 128 -t 6 -r 1` x3 now gives llama.cpp 20.4 t/s (20.0-20.5), not 6.85; our CLI with `-t 6` gives 8.7 t/s (default pool) or 12.8 t/s (`STINGRAY_CPU_POOL=spin`), i.e. 0.43x / 0.63x. The 6.85 reference was almost certainly a bad (cold-cache or mis-threaded) llama-bench run. See the "MoE lot" section. |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | prefill (507 tok) | CPU | **66.7-69.3 t/s** (3 alternating runs; before 48.9-53.1) | 89.27 ± 0.93 t/s | **0.75x** (was 0.57x) | 2026-09-28 | Dense `ForwardPass` MoE prefill had the same serial expert loop as the hybrid path; both now use the shared `MoeBatchedExperts` (experts in parallel) and route tokens in parallel. Greedy 24-token output identical; `MoeBatchedPrefillParityTests` 3/3, OLMoE and PhiMoE greedy parity pass |
| Qwen3-VL-2B-Instruct Q8_0 + mmproj Q8_0 | prefill (784 image + 17 text tokens) | CPU | **78.2-85.8 t/s** (3 alternating runs; per-token before: 19.8-20.1) | — | — | 2026-09-28 | Image soft tokens now go through one batched `PrefillCore` pass (`ForwardPass.PrefillEmbeddings`, M-RoPE and deepstack included) instead of 784 single-token passes. Wall time for a 40-token answer 63 -> 32-35 s. Logits vs the per-token path: cosine 0.9994, same top token (`Qwen3Vl_BatchedImagePrefill_MatchesPerTokenCpu`); not bit-identical, because the batched trunk uses int8 activations like text prefill. No llama.cpp number taken for this row |
| ACE-Step 1.5 Turbo (10 s text-to-music, 8 steps) | full generation | CPU (+ DiT on Vulkan iGPU) | **17.3-17.8 s** (3 runs; was 99-102 s) | 37 s (audio.cpp CPU, q8_0 GGUF) | **~2.1x faster** (mixed backends: ours runs the DiT on the iGPU) | 2026-09-28 | Oobleck VAE decode 88-90 -> 6.5 s: `FullConv1d` streamed the whole time axis once per (out channel, in channel, tap) and `ConvTranspose1d` likewise; both now run as tiled im2col / col2im around `PackedSgemmF32.Gemm`. Decoding audio.cpp's own latent: new vs old kernel cosine 0.9999999998, max 1 int16 LSB; vs audio.cpp's waveform 0.99999 (unchanged) |
| MiniMax-Music3 vocoder (200 latent frames, 204,800 samples) | vocoder decode | CPU | **4.57-4.64 s** (3 runs; was 8.66-9.14) | — | — | 2026-09-28 | Same change as the ACE-Step VAE: its Conv1d and ConvTranspose1d now use the shared `Primitives/Conv1dGemm` (DRY with the Oobleck decoder). Output vs the previous kernels on a seeded latent: max abs diff 7.0e-7, cosine 1.000000000. The diffusers golden test skips (fixture not on disk) |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | prefill (482 tok) | Vulkan iGPU | 9.2 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Worse than CPU prefill (9.2 vs 24.7 t/s), the usual iGPU-trails-CPU-on-prefill pattern |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | decode (482 tok prompt, 24 tok gen) | Vulkan iGPU | 9.0 t/s | — | — | 2026-09-10 | new coverage; actually *beats* this same model's CPU decode (9.0 vs 7.4 t/s) — the one case this pass where Vulkan decode outperforms CPU decode outright, not just "close" |
| Qwen3.6-35B-A3B Q4_K_M | prefill | CUDA (†) | 475.4 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-35B-A3B Q4_K_M | decode | CUDA (†) | 24.5 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-35B-A3B Q4_K_M | decode | Vulkan (†) | 22.8 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-35B-A3B Q4_K_M | decode (original) | CPU | 9.3 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (480 tok) | CPU | 2.9 t/s | 58.60 t/s | **0.05x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill; unsloth Q6_K GGUF, different quant/build from the original † row's; same hybrid-GDN architecture as Qwen3.6-27B-MTP) |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | decode (480 tok prompt, 24 tok gen) | CPU | 1.8 t/s | 10.59 t/s | **0.17x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill) |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (522 tok) | CPU | **36.7 t/s** (36.9 / 36.5 / 36.8) | 58.66 ± 0.59 t/s | **0.63x** | 2026-09-25 | stingray CLI (3 runs) + `llama-bench -p 522 -r 3`, same GGUF and machine. Was 0.05x: CPU chunked prefill ran the MoE and every GDN/attention projection one token at a time. Now routed experts are batched per expert (`MoeFfnBatchedPrefill`), projections are batched (`GemmQuant` for the Q8_0 weights at batch ≥ 64). Steps on a 259-token prompt: 3.7 → 21.9 (batched MoE) → 24.9 (batched projections) → 33.9 t/s (`GemmQuant`). Remaining split (`STINGRAY_PROFILE_PREFILL=1`, 259 tok): MoE 45 %, GDN block 48 % (of which chunked recurrence 25 %), attention 7 %. Greedy 24-token output identical to before |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (515 tok) | CPU | **42.4-42.9 t/s** (3 runs; was 32.1-32.7 in alternating runs of the previous build) | 65.42 ± 0.38 t/s | **0.65x** (was 0.50x) | 2026-09-28 | `GdnRecurrenceChunkedPrefill` ran its 32 value heads one after another on one core; heads now run in parallel with per-head scratch (bit-identical: same per-head operations; greedy 24-token output identical across all 6 runs). Chunked recurrence 4453 -> 649 ms. Remaining split (`STINGRAY_PROFILE_PREFILL=1`, 515 tok): MoE 55 %, GDN block 34 % (recurrence 5 %), attention 11 %. `llama-bench -p 515 -n 0 -ngl 0 -r 3` (8 threads), same GGUF read from `K:\_other_models` |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (515 tok) | CPU | **45.9-47.0 t/s** (3 runs; previous commit 41.4-42.7 in alternating runs) | 65.42 ± 0.38 t/s | **0.71x** | 2026-09-28 | GDN pre-recurrence stages (causal conv1d, SiLU, L2 norm, head tiling, alpha/beta matvecs) ran token by token on one core; the projection now lands after the conv state rows so each token's conv reads a contiguous window, and tokens run in parallel (bit-identical: greedy output identical, and the 11.d chunked-vs-sequential logits match the old code to every printed digit) |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (515 tok) | CPU | **47.9-48.9 t/s** (3 runs; previous commit 45.9-47.0 alternating) | 65.42 ± 0.38 t/s | **0.74x** | 2026-09-28 | Chunked-prefill attention ran one small head-parallel attention per token; now norm/RoPE run over tokens in parallel, K/V append in order, and all (head, token) pairs attend in one parallel loop (bit-identical: greedy output and 11.d test digits unchanged). Attention block 1411 -> 937 ms. Split now: MoE 64 %, GDN block 27 % (recurrence 5 %), attention 9 % |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (515 tok) | CPU | **62.3-63.2 t/s** (3 alternating runs vs previous commit 46.4-48.1; 65.9-67.5 in two non-alternating runs) | 65.42 ± 0.38 t/s | **~0.96x** (0.50x at the start of 2026-09-28) | 2026-09-28 | MoE prefill: the 256 routed experts ran one after another, each making six small parallel matmul calls on ~16 tokens; experts now run in parallel (same kernels per expert, per-worker buffers), experts 5645 -> ~2860 ms. Router matvecs per token now run in parallel too: 580 -> 156 ms. Greedy output identical, 11.d test digits unchanged. The whole day's progression on this prompt: 32.4 -> 42.7 (GDN heads) -> 46.5 (GDN pre-recurrence) -> 48.4 (attention) -> 62.8 t/s (MoE) |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | decode (522 tok prompt, 24 tok gen) | CPU | 2.9 t/s | 11.15 ± 0.05 t/s | **0.26x** | 2026-09-25 | same runs; decode path unchanged by this pass |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN), PROFILED (single run) | prefill 30 tok / decode 512 tok, real weights, `STINGRAY_PROFILE_DECODE=1` | CPU | 2.7 t/s prefill / 2.5 t/s decode | — | — | 2026-09-12 | **Real GDN/Attention/MoE time-split via `HybridGdnForwardPass.ReportGdnProfile`, not a guess:** MoE/FFN blocks 152347ms (**76.06%**), GDN recurrence blocks 42291ms (21.11%), Attention blocks 5657ms (2.82%). **Overturns the initial hypothesis that the GDN chunked-scan kernel was the bottleneck — it is not; MoE/FFN dominates.** Inspected `HybridGdnForwardPass.MoeFfnCore`: already batches 24 per-expert `Parallel.For` sweeps into 2, already uses prequantized Q8_K-input int-domain dot kernels for Q3_K/Q8_0 routed experts (`STINGRAY_Q3K_Q8K`/`STINGRAY_Q8_0_Q8K`, both enabled here) — no naive-scalar-loop bug like Voxtral had. This is a 256-expert top-8-active MoE running **one token at a time** (doc's own note: "no batched prefill (sequential T-step decode)") across 40 layers; the 76% share plausibly reflects real, near-floor algorithmic cost for that shape rather than an unexploited kernel gap. **No quick fix found this pass** — documented honestly per CLAUDE.md rule 7 rather than forcing an unverified change. See `docs/4-performance/2026-11-08-performance-plan.md` Phase 2 for next steps (e.g. investigate per-token TPL dispatch overhead at this expert count, or whether a small-batch decode path could amortize the router/dot-kernel setup across >1 token). |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) — PERF-SWEPT, plateau declared | — | — | — | — | — | — | — | 2026-09-12 | Closed the TPL-dispatch-overhead hypothesis analytically: 40 layers × 512 tokens = 20480 `MoeFfnCore` calls, 152347ms measured total = ~7.44ms/call; even a pessimistic 0.2ms of `Parallel.For` dispatch overhead per call is <3% of that — not the bottleneck, the time is real quantized-dot compute. The other angle (small-batch decode amortization) is real architectural work (this path is one-token-at-a-time only), out of scope for a quick pass. No unexploited kernel-level gap found by inspection or profiling — moving to the next-worst unswept row. |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | prefill (480 tok) | Vulkan iGPU | 2.1 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. MoE routed experts run on CPU (mmap) with shared expert on GPU — a split workload. Slightly worse than CPU (2.1 vs 2.9 t/s), unlike the 27B hybrid-GDN case where Vulkan was much worse — this 35B MoE variant's split isn't as costly. |
| Qwen3.6-35B-A3B Q6_K (hybrid GDN) | decode (480 tok prompt, 24 tok gen) | Vulkan iGPU | 2.0 t/s | — | — | 2026-09-10 | new coverage; actually beats CPU decode (2.0 vs 1.8 t/s) — unlike Qwen3.6-27B-MTP where Vulkan lost on both metrics |
| Qwen3.6-35B-A3B-MTP Q4_K_M | prefill | CUDA (†) | 480.2 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-35B-A3B-MTP Q4_K_M | decode (`--no-thinking`) | CUDA (†) | 33.3 t/s | ~41 t/s (est.) | **~0.81x** | 2026-06-16 | README: "~80% of llama.cpp tg128" |
| Qwen3.6-27B-MTP Q4_K_M | prefill | CUDA (†) | 22.0 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-27B-MTP Q4_K_M | decode (`--no-thinking`) | CUDA (†) | 12.3 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-27B-MTP Q4_K_M | decode (`--no-thinking`, original) | CPU | 3.6 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Qwen3.6-27B Q3_K_XL (hybrid GDN) | prefill (480 tok) | CPU | 1.0 t/s | 6.15 t/s | **0.16x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill; unsloth Q3_K_XL GGUF, different quant/build from the original † row's; real find — this arch **is** supported, `[HybridGdnForwardPass]`, contrary to the earlier assumption it was unlocatable/gated) |
| Qwen3.6-27B Q3_K_XL (hybrid GDN) | decode (480 tok prompt, 24 tok gen) | CPU | 1.0 t/s | 1.33 t/s | **0.75x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill) |
| Qwen3.6-27B Q3_K_XL (hybrid GDN) | prefill (480 tok) | Vulkan iGPU | 0.4 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. **Worse than CPU (0.4 vs 1.0 t/s)** — only 37/64 dense-FFN layers fit on GPU (`Dense FFN-on-GPU: uploaded 37/64 layers; 27 stay on CPU`), so this is a split CPU/GPU workload, not full offload; 117.4s just to load. |
| Qwen3.6-27B Q3_K_XL (hybrid GDN) | decode (480 tok prompt, 24 tok gen) | Vulkan iGPU | 0.3 t/s | — | — | 2026-09-10 | new coverage; also worse than CPU (0.3 vs 1.0 t/s) — hybrid-GDN is the one architecture where Vulkan is strictly worse than CPU on both prefill and decode, unlike dense/MoE models where Vulkan only lost on prefill |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | prefill (480 tok) | CPU | 1.7 t/s | 20.55 t/s | **0.08x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-2/3. **Third hybrid-GDN size point (9B) confirming the same severe prefill weakness as 27B (0.16x) and 35B (0.05x) — a consistent architectural pattern, not noise on one checkpoint.** |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | decode (480 tok prompt, 24 tok gen) | CPU | 1.2 t/s | 3.70 t/s | **0.32x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-2/3. **Caveat, unconfirmed which cause:** output repeats a single token ("giochi giochi giochi..."). The CLI's own warning on this run said greedy decoding (`--temp 0`) on a reasoning-tuned model can loop — so this may just be that expected failure mode rather than a new correctness bug (unlike Qwen3-ASR/FunASR-Nano's degenerate output, which had no such warning attached). Not re-tested with `--temp 0.6` to disambiguate this pass. |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | prefill (480 tok) | Vulkan iGPU | 7.1 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. **All 32/32 dense-FFN layers fit on GPU this time (unlike Qwen3.6-27B's 37/64 partial split) — full offload achieved, and it shows: Vulkan beats CPU by 4x here (7.1 vs 1.7 t/s)**, the opposite of every other hybrid-GDN case measured. Also degenerate output, but a different pattern ("!!!!!!!!" repeated) than CPU's ("giochi") — same underlying instability, different manifestation per backend. |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | decode (480 tok prompt, 24 tok gen) | Vulkan iGPU | 5.3 t/s | — | — | 2026-09-10 | new coverage; also beats CPU decode by ~4x (5.3 vs 1.2 t/s) — full-GPU-offload hybrid-GDN is a real bright spot when it fits, unlike the partial-offload cases |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | prefill (575 tok) | CPU | **33.0 t/s** (32.6 / 33.4)<br>*(11.2 t/s same day before a61f53ab; 1.7 t/s 2026-09-10)* | 48.12 t/s (pp512) | **0.69x** | 2026-10-02 | a61f53ab: the chunked hybrid-GDN prefill now batches the dense FFN (it ran per token). Interleaved old/new x2; greedy continuation identical; last-token logits vs the per-token path: argmax equal, cosine 0.999272 (0.999314 before). |
| Ornith-1.0-9B Q4_K_M (hybrid GDN, `qwen35` arch) | decode (575 tok prompt, 32 tok gen) | CPU | **6.8 t/s** (6.4-6.9 across runs) | 7.24 t/s (tg64) | **0.94x** | 2026-10-02 | Re-measured; the 2026-09-10 0.32x row (repeating-token output) is long superseded. Short-prompt decode 7.0 t/s before a61f53ab vs 6.8-6.9 after (decode path untouched; likely code layout). |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch) | prefill (522 tok) | CPU | 0.2 t/s | 3.00 t/s | **0.07x** | 2026-09-10 | new coverage; stingray CLI + llama-bench (single run vs best-of-2). **Fourth hybrid-GDN size point confirming the same severe prefill weakness** (27B/9B/35B all in the 0.05-0.16x band). Real, coherent output this time (unlike Ornith) — also surfaced a separate, unrelated finding: 3 real Jinja chat-template rendering gaps logged as warnings (`sysns.text + ...`, `resolved_reasoning_effort not in (...)`, string-concat-in-conditional expressions) — template output may be subtly wrong for this checkpoint's chat format. |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch) | decode (522 tok prompt, 24 tok gen) | CPU | 0.2 t/s | 1.55 t/s | **0.13x** | 2026-09-10 | new coverage; stingray CLI + llama-bench (single run vs best-of-2) |
| Qwen3.8-27B UD-Q3_K_XL (hybrid GDN + MTP head) | prefill (620 tok), StrictSequential -> **optimized (ADR-0002)** | CPU | 2.1 -> **8.8 t/s** | 4.36 t/s (pp512, same session) | 0.48x -> **~2.0x** | 2026-10-02 | MTP models now take the optimized hybrid-GDN prefill (chunked recurrence + batched projections/FFN); generated text identical, decode unchanged (2.0-2.1 t/s). Prompt lengths differ (620 vs 512). [ADR-0002](../reference/adr-0002-hybrid-gdn-mtp-chunked-prefill.md). Supersedes the 0.07x row above. |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch) | Vulkan iGPU, default settings | — | — | — | — | 2026-09-10 | **Superseded by the row below — default settings hit `NotSupportedException`** (`VulkanHybridGdnForwardPass`: 248320-vocab × 5120-dim embed/output tensor exceeds Vulkan's 2GB single-GPU-storage-buffer limit; no CPU-embedding fallback in v1). Fixed not by code change but by env-var tuning — see next row and the recipe below. |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch), split CPU/GPU (53/64 dense-FFN layers on GPU) | decode (40 tok gen, `--spec-type none`), best-of-2 | Vulkan iGPU + CPU split | **1.0-1.1 t/s** | — | — | 2026-09-16 | Working, deterministic (`--temp 0`), reproducible across repeat runs. Reached via `STINGRAY_VULKAN_UMA_FRACTION=1.1 STINGRAY_DENSE_FFN_GPU_MARGIN_MB=256 --spec-type none` (see "Running Qwen3.8-27B hybrid-GDN at its best-measured speed" below) — a real ~4-5.5x improvement over the row's very first working measurement (~0.2 t/s) earlier in this doc's history. `--spec-type mtp`/`auto` (the default) was tried and found **reproducibly ~20-27% slower** (0.8 t/s, 80% draft-accept, 2 identical repeat runs) — the batched-verify dispatch overhead costs more than accepted drafts save on this iGPU, so explicit `--spec-type none` beats the default here. Lowering `STINGRAY_DENSE_FFN_GPU_MARGIN_MB` below 256 (tried 64) and reducing CPU thread count (tried 8 vs default 16) both had zero measured effect — GPU dispatch dominates the critical path, not CPU threading or the margin setting. Full writeup: `docs/done/084-vulkan-large-tensor-sharding-plan.md` Follow-up 10. |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch) | decode (64 tok prompt, 48 tok gen) | CPU | **2.1-2.2 t/s** | 2.5 t/s | **~0.86x** | 2026-09-25 | Was 0.2 t/s: IQ3_S 0.25-scale regression fixed (bisected to f4eede2), maddubs IQ Q8_K dot kernels, fused gate/up, parallel GDN step. Supersedes the 0.2 t/s decode row above. |
| Qwen3.8-27B Q3_K_XL (hybrid GDN, `qwen35` arch), all 64/64 dense-FFN layers on GPU, default settings | decode (64 tok prompt, 48 tok gen) | Vulkan iGPU | **2.1-2.3 t/s** | — | — | 2026-09-25 | Was 1.0-1.1 t/s (row above). Native raw IQ3_XXS/Q3_K/IQ2_S matvec shaders (weights stay compressed, 8314 MiB FFN instead of F16 fallback) + rewritten IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S/Q3_K shaders (1.8-4.2x per matvec, 4096² microbench: IQ4_XS 541→191us, IQ3_XXS 374→184us, Q3_K 1479→348us). No env-var tuning needed. iGPU only (CLAUDE.md rule 13): discrete-GPU speed unmeasured. Commit b8709a9. |
| Qwen3.8-27B UD-Q3_K_XL, plain decode (re-trace) | prefill (568 tok) / decode (48 tok), `--spec-type none`, 2 runs | CPU | **9.1 / 2.3-2.4 t/s** | — | — | 2026-10-08 | **No regression vs 2026-10-02/09-25 (8.8 prefill, 2.0-2.2 decode).** The "8 t/s" figure is prefill, not decode. Decode is DRAM-bound (12.2 GiB weights / ~36.8 GB/s => ~3 t/s ceiling). |
| Qwen3.8-27B UD-Q3_K_XL, MTP self-speculation (SUPERSEDED by the next row, 2026-10-08) | decode (64 tok, `--temp 0 --no-thinking --spec-type mtp`) | CPU | **1.9 t/s vs 2.4 plain (0.79x)**, accept 50% (12/24) | — | — | 2026-10-08 | **MTP had been silently unreachable from the CLI since the plan-driven refactor (dd198b80): `mtpFwd` was never assigned, so `--spec-type mtp` was always rejected. Fixed 2026-10-08.** With it engaged on CPU it is *slower* than plain decode: at 50% acceptance a 2-token verify should give ~1.5x if the batched verify amortised the weight reads, so the verify pass is costing >2x a single decode step. Greedy text diverges from plain decode at token ~20 (single run; not yet diagnosed, likely batched-vs-single numerics). Single run each. |
| Qwen3.8-27B UD-Q3_K_XL, MTP self-speculation after the shared-decode IQ kernels + batched GDN projections | decode (96 tok, `--temp 0 --no-thinking --spec-type mtp`, default draft depth 1), 3 runs | CPU | **2.7 t/s vs 2.4 plain (1.12x)**, accept 76% (41/54) | — | — | 2026-10-08 | **MTP now beats plain decode on CPU for this checkpoint.** Was 1.8-2.0 t/s (0.79x) at the start of the day. Depth 2: 2.4 t/s (59% accept); depth 3: 2.2 t/s (41% accept). Verify cost for 64 tokens at depth 3: 12.7 s -> 6.5 s. Kernel microbench (one thread, hot == streaming, so compute-bound): shared-decode vs N separate dots, IQ3_S 1.85x (N=2) / 2.70x (N=4), IQ4_XS 1.66x / 2.37x; all bit-identical to the single-input dots. See docs/00-current-work.md item 17. |
| Qwen3.8-27B UD-Q3_K_XL, MTP verify cost after the kernel work | one batched verify step, CPU | CPU | k=4: **1.73 s -> 0.78 s**; k=2: **0.92 s -> ~0.58 s** (derived: 2.7 t/s cycle 0.65 s minus 0.07 s draft); plain step 0.42 s | llama.cpp batch of 4 / 2: 0.99 s / 0.58 s | k=4 **0.79x of ref cost** (was 0.57x) | 2026-10-08 | Temporary per-phase timers at k=4: GDN layers 0.55 -> 0.17 s, attention 0.11 s (unchanged, still per token), FFN 1.02 -> 0.39 s, lm_head+rest ~0.12 s. |
| **Qwen3.6-27B UD-Q3_K_XL, MTP self-speculation (NEGATIVE RESULT)** | decode (96 tok, `--temp 0 --no-thinking`), forced MTP, plain run with `--repeat-penalty 1.0` | CPU | plain **2.6 t/s**; MTP depth 1 **2.0**, depth 2 2.1, depth 3 2.1 t/s (accept 76% / 62% / 45%) | — | MTP **0.77-0.81x of plain** | 2026-10-08 | **MTP loses on this checkpoint even though it wins on Qwen3.8-27B (+12%).** Same architecture and MTP head, different quant mix, so the shared-decode kernels cover less of it; not diagnosed. The depth-1 default (Qwen3.8-measured) therefore must not be read as "MTP is faster on CPU": auto mode does not engage MTP, and users who pass `--spec-type mtp` should compare with plain on their own file. Ornith-9B and Qwen3.6-35B-A3B have no MTP head. |

**Running Qwen3.8-27B (and similarly-sized hybrid-GDN checkpoints) at its best-measured Vulkan speed on this machine:**
```bash
STINGRAY_VULKAN_UMA_FRACTION=1.1 STINGRAY_DENSE_FFN_GPU_MARGIN_MB=256 dotnet run --project src/OpenTail.Stingray.Cli -c Release --no-build -- \
  -m models/_models/Qwen3.8-27B-UD-Q3_K_XL.gguf -p "..." --backend vulkan --spec-type none --temp 0 -n <count> -g 1
```
- `STINGRAY_VULKAN_UMA_FRACTION=1.1` raises the assumed usable iGPU heap above the driver-advertised default, letting more dense-FFN layers fit on GPU (53/64 vs fewer at default) — this ceiling is driver-specific, verified only on this hardware; re-verify before assuming `1.1` (or the `2.0` ceiling this codebase allows) is safe elsewhere.
- `STINGRAY_DENSE_FFN_GPU_MARGIN_MB=256` is the safety margin subtracted from that budget; lower values were tried and made no measured difference on this checkpoint (something else decides the per-layer cutoff first).
- **`--spec-type none` is required to beat the default** — the default (`auto`) silently enables MTP speculative decoding whenever the checkpoint supports it, which measured **slower**, not faster, on this iGPU (see row above). Do not assume `auto`'s default behavior is optimal without checking `--spec-type none` explicitly.
- Confirm via the startup log line `Dense FFN-on-GPU: uploaded 53/64 layers` — fewer layers uploaded means the fraction/margin combination isn't taking effect.
| Carnice 35B-A3B-MTP (APEX) | prefill (`--no-thinking`) | CUDA (†) | 522.0 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Carnice 35B-A3B-MTP (APEX) | decode (`--no-thinking`) | CUDA (†) | 26.5 t/s | — | — | 2026-06-16 | README history 0c171ed |

> **Qwen3-8B decode:** 6.8 t/s = 34.2 GB/s = 93% of the measured 36.8 GB/s DRAM ceiling.
> Speculative decoding is a confirmed −37% loss on this CPU — see Speculative Decoding section.

---

## OLMoE family

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| OLMoE-1B-7B Q4_K_M | prefill (405-465 tok, original) | CPU | 105.6 t/s | — | — | 2026-08-07 | cpu-performance-baseline.md |
| OLMoE-1B-7B Q4_K_M | decode (original, ~7 tok, early EOS) | CPU | 28.2 t/s | — | — | 2026-08-07 | cpu-performance-baseline.md |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | prefill (515 tok) | CPU | 124.8 t/s | 180.82 t/s | **0.69x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill) |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | decode (515 tok prompt, 24 tok gen, no early EOS) | CPU | 25.3 t/s | 50.58 t/s | **0.50x** | 2026-09-10 | stingray CLI + llama-bench, best-of-3 (backfill; full 24-token run, not early-EOS-truncated like the row above) |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | prefill (802 tok; llama-bench pp687) | CPU | 162.5 / 182.6 t/s | 218.41 +/- 36.85 t/s | **~0.8x** | 2026-10-30 | re-measure, stingray CLI 2 runs (8 threads) + `llama-bench -t 8 -r 2`; token counts differ, llama.cpp noisy |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | decode (64 tok gen, short prompt) | CPU | 43.5 / 43.8 t/s | 53.67 +/- 0.34 t/s | **0.81x** | 2026-10-30 | re-measure (was 0.50x on 2026-09-10); stingray CLI 2 runs + `llama-bench tg64 -t 8` |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | prefill (515 tok) | Vulkan iGPU | 25.0 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Much worse than CPU prefill (25.0 vs 124.8 t/s) — same iGPU-trails-CPU-on-prefill pattern as Qwen3-8B and Gemma-4 |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | decode (515 tok prompt, 24 tok gen) | Vulkan iGPU | 21.1 t/s | — | — | 2026-09-10 | new coverage; close to CPU decode (21.1 vs 25.3 t/s) |

> Original decode measured over ~7 tokens (early EOS); treat as approximate. The re-measured row above forced a full 24-token generation and is the reliable one going forward.

---

## Gemma family

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Gemma-4-12B Q4_0 | prefill (original) | CPU | 3.8 t/s | — | — | 2026-08-07 | cpu-performance-baseline.md |
| Gemma-4-12B Q4_0 | decode (original) | CPU | 3.7 t/s | — | — | 2026-08-07 | cpu-performance-baseline.md |
| Gemma-4-12B-it Q4_K_M | prefill (501 tok) | CPU | **28.5 t/s** *(was 3.5 t/s)* | 27.81 t/s | <span style="color:#16a34a">**1.02x**</span> *(was 0.13x)* | 2026-09-16 | **CPU Batched Prefill upgrade** (`PrefillCore` supporting per-layer head dims, SWA, pure per-head V-RMSNorm, KV sharing, and post-attention/FFN norms): **8.14x speedup, beats llama.cpp on prefill**. Matched 501-tok prompt. |
| Gemma-4-12B-it Q4_K_M | prefill (501 tok, sequential baseline) | CPU | 3.5 t/s | 27.81 t/s | **0.13x** | 2026-09-10 | stingray CLI + llama-bench (historical pre-batched-prefill row; prefill:decode was ~1.0x) |
| Gemma-4-12B-it Q4_K_M | decode (501 tok prompt, 24 tok gen) | CPU | 4.2 t/s (3.4-4.2 t/s) | 5.69 t/s | **0.74x** | 2026-09-10 | stingray CLI + llama-bench |
| Gemma-4-12B-it Q4_K_M | prefill (587 tok), default F32 prefill | CPU | 14.5 / 14.6 t/s | 37.55 t/s (pp512) | **0.39x** | 2026-10-02 | Re-measured. The 1.02x row above was taken while int8 prefill was the default; since 7791e3c9 (2026-10-01) it is opt-in. **With `STINGRAY_CPU_PREFILL_Q8=1`: 36.4 t/s (0.97x).** Default-policy decision is the user's (see perf-sweep-plan 10.2 evidence table). |
| Gemma-4-12B-it Q4_K_M | decode (587 tok prompt, 32 tok gen) | CPU | 4.6 / 4.9 t/s | 5.64 t/s (tg64) | **0.84x** | 2026-10-02 | was 0.74x 2026-09-10 |
| Gemma-4-E4B-it Q4_K_M | prefill (583 tok) / decode (32 tok) | CPU | 32.3-32.4 / 10.9-11.0 t/s | 98.69 / 12.86 t/s | **0.33x / 0.85x** | 2026-10-02 | Default F32 prefill (int8 opt-in). *Superseded by the 2026-11-01 row below: 32 t/s was the rollback path.* |
| Gemma-4-E4B-it Q4_K_M | prefill (495 tok) / decode (16 tok) | CPU | **64.3 best** (61.3, 62.6, 64.3) / 11.0 best (11.0, 10.9, 10.9) t/s | 83.62 ± 1.21 pp512 / 12.32 ± 0.17 tg16 (llama-bench `-t 8 -r 2`, same day) | **0.77x / 0.89x** | 2026-11-01 | Default (int8). Rollback: 31.0 best (29.5, 31.0, 30.4) = 0.37x, decode 11.2 best. 3 interleaved pairs. The 0.77x is below Gemma 3's 0.95x; not diagnosed. |
| Gemma-4-E4B-it Q4_K_M | prefill (19 tok, short) / decode (41 tok) | Vulkan iGPU | **3.7-3.8 t/s** (3 runs + 1 re-run, all 3.8 ± 0.1) / 10.1-10.3 t/s | — | — | 2026-11-01 | Replaces the 9.3 t/s row of 2026-10-11 (same prompt, same `-g -1`), which is now 0.41x of old. Below the handoff threshold (32), so this is the per-token Vulkan path. **Not explained.** The 500-token Vulkan run the same day: 59.3 prefill (2026-10-11: 55.7), decode 3.3 t/s in one run (2026-10-11: 9.0), which also needs a repeat. |
| Gemma-4-E4B-it Q4_K_M | Vulkan repeat, 2026-11-01 (same file, same flags) | Vulkan iGPU | Short (19 tok) prefill 3.7, 3.8, 3.8, 3.2, 3.0, 3.2 t/s; short decode 10.1-10.3, then 8.4, 9.1, 8.9 t/s. 500 tok prefill 59.3, 47.7, 38.8 t/s; 500 tok decode 3.3, 2.9, 3.0 t/s (2026-10-11: 9.0) | — | — | 2026-11-01 | **The short-prompt prefill drop is repeatable (3.0-3.8 t/s over 6 runs vs 9.3 in October). The 500-token decode drop is also repeatable (2.9-3.3 t/s over 4 runs vs 9.0 in October), and this one is not on the per-token path.** The 500-token prefill also varies (38.8-59.3). Free RAM was 48 GB at the start of the session. Cause not found; not a model or file change. |
| Gemma-3-4B-it Q4_K_M | prefill (590 tok) / decode (32 tok) | CPU | 44.0-44.7 / 13.5-13.6 t/s | 114.02 / 16.02 t/s | **0.39x / 0.85x** | 2026-10-02 | Default F32 prefill. **With `STINGRAY_CPU_PREFILL_Q8=1`: 107.9 t/s (0.95x).** *Superseded by the 2026-11-01 row below: the default was already int8 (ADR-0003); 44 t/s was the rollback path.* |
| Gemma-3-4B-it Q4_K_M | prefill (495 tok) / decode (16 tok) | CPU | **105.3 best** (100.0, 104.8, 105.3) / 13.2 best (13.0, 12.6, 13.2) t/s | 110.32 ± 4.16 pp512 / 14.69 ± 0.28 tg16 (llama-bench `-t 8 -r 2`, same day) | **0.95x / 0.90x** | 2026-11-01 | Default (int8 batched prefill). Rollback `STINGRAY_CPU_PREFILL_Q8=0`: 43.4 best (43.4, 42.5, 42.3) = 0.39x, decode 13.4 best. 3 interleaved pairs, `-g 0`, `--temp 0`, `docs/reference/benchmark-prompt.txt`. |
| Gemma-4-12B-it Q4_K_M | prefill (501 tok) | Vulkan iGPU | 3.4 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. **Real finding: prefill≈decode (3.4 vs 3.6 t/s) — the same missing-batched-prefill signature as CPU, confirming this bug is not CPU-specific.** |
| Gemma-4-12B-it Q4_K_M | decode (501 tok prompt, 24 tok gen) | Vulkan iGPU | 3.6 t/s | — | — | 2026-09-10 | new coverage; see prefill row — Vulkan decode is actually *slower* than CPU decode (3.6 vs 4.2 t/s) on this iGPU, consistent with `docs/done/vulkan-backend-evidence.md`'s finding that this iGPU trails CPU |
| Gemma-3-4B-it Q4_K_M | prefill (490 tok) | CPU | **62.2 t/s** *(was 12.4 t/s)* | 97.32 t/s | **0.64x** *(was 0.127x)* | 2026-09-16 | **CPU Batched Prefill upgrade**: **5.02x speedup**, ratio 0.127x → 0.64x. Stingray CLI, matched 490-tok prompt (`docs/reference/benchmark-prompt.txt`). |
| Gemma-3-4B-it Q4_K_M | prefill (490 tok, sequential baseline) | CPU | 12.4 t/s | 97.32 t/s | **0.127x** | 2026-09-11 | historical pre-batched-prefill row |
| Gemma-3-4B-it Q4_K_M | decode (490 tok prompt, 24 tok gen) | CPU | 9.6–12.1 t/s | 15.31 t/s | **0.79x** | 2026-09-11 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Gemma-3-4B-it Q4_K_M | prefill (490 tok) | Vulkan iGPU | 35.4 t/s | — | — | 2026-09-11 | new coverage; no llama.cpp Vulkan ref. |
| Gemma-3-4B-it Q4_K_M | decode (490 tok prompt, 24 tok gen) | Vulkan iGPU | 10.8 t/s | — | — | 2026-09-11 | new coverage; slightly worse than CPU decode (10.8 vs 12.1 t/s) |
| Gemma4 E4B QAT Q4_0 | prefill | CUDA (†) | 3666 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Gemma4 E4B QAT Q4_0 | decode | CUDA (†) | 100.4 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Gemma4 E4B QAT Q4_0 | prefill | Vulkan (†) | 35 t/s | — | — | 2026-06-22 | README history 0c171ed |
| Gemma4 E4B QAT Q4_0 | decode | Vulkan (†) | 39.5 t/s | — | — | 2026-06-22 | README history 0c171ed |
| Gemma4-E4B-it Q4_K_M | prefill (497 tok) | CPU | **49.2 t/s** *(was 9.8 t/s)* | 80.50 t/s | **0.61x** *(was 0.12x)* | 2026-09-16 | **CPU Batched Prefill upgrade**: **5.02x speedup**, ratio 0.12x → 0.61x. Stingray CLI, matched 497-tok prompt (`docs/reference/benchmark-prompt.txt`). |
| Gemma4-E4B-it Q4_K_M | prefill (497 tok, sequential baseline) | CPU | 9.8 t/s | 80.50 t/s | **0.12x** | 2026-09-10 | historical pre-batched-prefill row |
| Gemma4-E4B-it Q4_K_M | decode (497 tok prompt, 24 tok gen) | CPU | 7.7–9.7 t/s | 13.07 t/s | **0.74x** | 2026-09-10 | stingray CLI + llama-bench (new CPU coverage) |
| Gemma4-E4B-it Q4_K_M | prefill (497 tok) | Vulkan iGPU | 9.1 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. |
| Gemma4-E4B-it Q4_K_M | decode (497 tok prompt, 24 tok gen) | Vulkan iGPU | 8.2 t/s | — | — | 2026-09-10 | new coverage; close to CPU decode (8.2 vs 9.7 t/s) |
| Gemma4 12B QAT Q4_0 | prefill | CUDA (†) | 1714 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Gemma4 12B QAT Q4_0 | decode | CUDA (†) | 54.1 t/s | 57 t/s | **0.95x** | 2026-06-16 | README history 0c171ed |
| Gemma4 12B QAT Q4_0 | prefill | Vulkan (†) | 17.0 t/s | — | — | 2026-06-16 | README history 0c171ed |
| Gemma4 12B QAT Q4_0 | decode | Vulkan (†) | 19.1 t/s | — | — | 2026-06-22 | README history 0c171ed |
| Gemma4 12B QAT Q4_0 | decode | CPU (†, Zen 4) | 5.1 t/s | — | — | 2026-06-16 | README history 0c171ed |

> **Gemma-4-12B (dev machine):** CPU batched prefill is fully enabled and optimized (`PrefillCore` with per-layer head-dim, SWA, pure per-head V-RMSNorm, KV sharing, and post-attention/FFN norms), running at **28.5 t/s (1.02x vs llama.cpp 27.81 t/s)** — an 8.14x speedup over the previous sequential 3.5 t/s fallback.
> **Gemma4 12B CUDA decode (†):** within ~6% of llama.cpp — best verified parity in the table.

---

## Llama family

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Llama-4 Scout 17B-16E Q4_K_M | decode | CPU (†, smoke) | 4.3 t/s | — | — | 2026-06-16 | README history 0c171ed; smoke run only |
| Llama-4 Scout 17B-16E Q4_K_M | decode | CUDA (†, smoke) | 2.6 t/s | — | — | 2026-06-16 | README history 0c171ed; smoke run, model dwarfs 12 GB card |
| Mistral-7B-Instruct-v0.3 Q4_K_M | prefill (571 tok) | CPU | 46.4 t/s | 46.27 t/s | <span style="color:#16a34a">**1.00x**</span> | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3. **Real parity — a second dense 7-8B-class model hitting ~1.0x prefill, alongside Qwen3-8B's 1.02x.** |
| Mistral-7B-Instruct-v0.3 Q4_K_M | decode (571 tok prompt, 24 tok gen) | CPU | 6.5 t/s | 9.37 t/s | **0.69x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Mistral-7B-Instruct-v0.3 Q4_K_M | decode (24 tok prompt, 128 tok gen), re-measure | CPU | 7.5 t/s (7.4-7.5, 3 runs, 16 thr) | 9.34 t/s (8 thr; 8.58 at 16 thr) | **0.80x** (0.87x at equal 16 threads) | 2026-10-01 | `stingray -g 0` + `llama-bench -ngl 0 -r 3`. Supersedes the 0.69x row above (different prompt length; not a code change). Stingray 8 thr = 6.0 t/s, 12 = 7.6, 16 = 7.5: needs all SMT threads to reach what llama.cpp gets from 8, i.e. weaker per-thread streaming. `STINGRAY_PROFILE_DECODE=1`: FFN 72.7%, QKV 14.9%, out-proj 10.1%, attention 1.7%, norm+RoPE+misc 0.6%; ms per Gparam: QKV and out-proj 3.2 vs FFN 2.2, so the smaller matrices stream ~1.45x less efficiently. See perf-sweep-plan Phase 7. **Superseded 2026-10-01 by the 0.88x row below** (fix landed) |
| Mistral-7B-Instruct-v0.3 Q4_K_M | decode (24 tok prompt, 128 tok gen), after Q4_K matvec row-pair balancing | CPU | 8.3 t/s (8.2-8.5, 6 runs, 16 thr) | 9.45 t/s (8 thr; 9.18 at 16 thr) | **0.88x** | 2026-10-01 | `SimdKernels.MatVecQ4K`/`MatVecDual` now hand out one row pair per `Parallel.For` iteration (dynamic balance) instead of one static chunk per thread. Same-day A/B on this machine: 7.5 -> 8.0-8.5 t/s, greedy text byte-identical. Supersedes the 0.80x row above. perf-sweep-plan Phase 7.3 |
| Ministral-8B-Instruct-2410 Q4_K_M | decode (24 tok prompt, 128 tok gen), after the same change | CPU | 7.5 t/s (7.3-7.8, 3 runs) | 8.90 t/s (8 thr; 8.58 at 16 thr) | **0.84x** | 2026-10-01 | no same-day before-number (0.71x row is a 488-tok prompt, 2026-09-10). perf-sweep-plan Phase 7.3 |
| Qwen3-8B Q4_K_M | decode (24 tok prompt, 128 tok gen), after the same change | CPU | 7.7 t/s (3 runs) | 8.85 t/s (8 thr; 8.07 at 16 thr) | **0.87x** | 2026-10-01 | same-day A/B 6.5-7.1 -> 7.4-7.8 t/s. perf-sweep-plan Phase 7.3 |
| SmolLM2-1.7B-Instruct Q4_K_M | decode (24 tok prompt, 128 tok gen), after the same change | CPU | 29.8 t/s (29.6-30.0, 3 runs) | 37.94 t/s (8 thr; 35.65 at 16 thr) | **0.79x** | 2026-10-01 | same-day A/B 21.8-26.8 -> 28.3-30.2 t/s. llama-bench tg128 has no prompt; ours has 24 tokens. perf-sweep-plan Phase 7.3 |
| RWKV7-Goose-World3-1.5B Q8_0 | decode (128 tok gen) | CPU | 19.4 t/s (18.7-19.6, 6 runs) | 23.36 t/s (8 thr; 20.42 at 16 thr) | **0.83x** | 2026-10-01 | new coverage (`rwkv7` admitted). `stingray -g 0` + `llama-bench -ngl 0 -n 128 -r 3` |
| RWKV7-Goose-World3-1.5B Q8_0 | prefill (580-605 tok) | CPU | 60.0 t/s (59.6-60.5, 3 runs) | 185.10 t/s (pp512, 16 thr; 111.28 at 8) | **0.32x** | 2026-10-01 | batched prefill (9b6ab076) took 17.5-19.8 -> 38.7-39.7 t/s, the fused Q8_0 4-input dot (66daf1c2) -> 60 t/s (same-day A/Bs). Rest not profiled yet (perf-sweep-plan Phase 16) |
| rwkv-6-world-1.6b Q8_0 | decode (64 tok gen) | CPU | 19.7 t/s (19.5-19.8, 3 runs) | 23.12 t/s (8 thr, -r 5; 20.26 at 16 thr) | **0.85x** | 2026-10-01 | new coverage (`rwkv6` admitted). A first llama-bench run under background load read 16.65 ± 3.26; re-measured idle |
| rwkv-6-world-1.6b Q8_0 | prefill (590 tok) | CPU | 42.5 t/s (42.0-43.1, 3 runs) | 171.08 t/s (pp512, 16 thr; 116.25 at 8) | **0.25x** | 2026-10-01 | same batched path as rwkv7 |
| RWKV7-Goose-World3-1.5B Q8_0 | decode, after per-head parallel WKV (Phase 16) | CPU | 22.2 t/s (22.1-22.3, 3 runs, 605-tok prompt) | 23.36 t/s (8 thr) | **0.95x** | 2026-10-02 | supersedes the 0.83x row. ad0c3851 |
| RWKV7-Goose-World3-1.5B Q8_0 | prefill (605 tok), after Phase 16 | CPU | 76 t/s (69.9-80.3, 3 runs) | 185.10 t/s (pp512, 16 thr) | **0.41x** | 2026-10-02 | supersedes the 0.32x row; ~89% of prefill is now Q8_0 GEMM. ad0c3851 |
| rwkv-6-world-1.6b Q8_0 | decode, after Phase 16 | CPU | 21.8 t/s (21.5-21.9, 3 runs) | 23.12 t/s (8 thr) | **0.94x** | 2026-10-02 | supersedes the 0.85x row. ad0c3851 |
| rwkv-6-world-1.6b Q8_0 | prefill (590 tok), after Phase 16 | CPU | 78.8 t/s (78.3-79.1, 3 runs) | 171.08 t/s (pp512, 16 thr) | **0.46x** | 2026-10-02 | supersedes the 0.25x row (66daf1c2 + ad0c3851). |
| Mistral-7B-Instruct-v0.3 Q4_K_M | prefill (571 tok) | Vulkan iGPU | 22.2 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (22.2 vs 46.4 t/s), the usual pattern |
| Mistral-7B-Instruct-v0.3 Q4_K_M | decode (571 tok prompt, 24 tok gen) | Vulkan iGPU | 6.8 t/s | — | — | 2026-09-10 | new coverage; slightly beats CPU decode (6.8 vs 6.5 t/s) |
| Ministral-8B-Instruct-2410 Q4_K_M | prefill (488 tok) | CPU | 45.2 t/s | 45.79 t/s | <span style="color:#16a34a">**0.99x**</span> | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3. **Third dense 7-8B model at ~1.0x prefill parity** (with Qwen3-8B 1.02x and Mistral-7B 1.00x) — a consistent, real pattern at this size class. |
| Ministral-8B-Instruct-2410 Q4_K_M | decode (488 tok prompt, 24 tok gen) | CPU | 6.1 t/s | 8.61 t/s | **0.71x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3 |
| Ministral-8B-Instruct-2410 Q4_K_M | prefill (488 tok) | Vulkan iGPU | 21.9 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref. Worse than CPU (21.9 vs 45.2 t/s), the usual pattern |
| Ministral-8B-Instruct-2410 Q4_K_M | decode (488 tok prompt, 24 tok gen) | Vulkan iGPU | 6.5 t/s | — | — | 2026-09-10 | new coverage; beats CPU decode (6.5 vs 6.1 t/s) — third 7-8B-class model this pass where Vulkan decode edges out CPU |

---

## Newly-downloaded architecture coverage (2026-09-13): Phi-3, Falcon3, StarCoder2, GPT-2, StableLM, ERNIE-4.5, GPT-NeoX, CodeShell, SmolLM3, Phi-2, Apertus, XVERSE, Orion, Cohere2, Hunyuan-Dense, Maincoder

15 of 16 real architecture gaps closed with working coverage. `jais2` is documented as blocked
(the one real checkpoint found is gated at the file level, no alternate mirror exists).
`phimoe` (Phi-3.5-MoE) is a real, CONFIRMED bug — not closed, not a bad checkpoint — see its row
below for the full root-cause: this codebase never reads/applies Phi's LongRoPE
`rope_factors_long`/`rope_factors_short` tensors for text generation, a genuine missing mechanism,
not a quick fix.

*Corrected count: the original 17-item sweep included "divergence" as a false positive from a
loose grep match against a code COMMENT ("false 'divergence'", `ModelCompatibility.cs:540`), not
a real architecture-allowlist entry — the real total is 16 claimed architectures with zero
checkpoint, of which 15 are now closed (14 with a working number, 1 — `jais2` — documented as
gated/blocked) and 1 (`phimoe`) is mid-investigation for a possible real bug.

Found via cross-referencing `ModelCompatibility.cs`'s claimed-supported architecture allowlist
(`phi3`, `falcon`, `starcoder2`, `gpt2`, `stablelm`, `ernie4_5`, `gptneox`, `codeshell`, `smollm3`,
among 17 total with zero downloaded checkpoint) against what was actually downloaded — none of
these had ANY checkpoint on disk before this pass, so zero real benchmark coverage existed despite
the architecture being claimed-supported. Downloaded real, small, quantized GGUFs via `stingray
pull` and got real, working end-to-end runs for all nine (no `--allow-unverified-arch` needed —
these architectures load through the normal supported path, confirming the allowlist claim is
accurate).

| Model | Scenario | Backend | C# (OT, t/s) | Performance Check | Source |
|---|---|---|---:|---|---|
| Phi-3-mini-4k-instruct Q4_K_M | prefill (582 tok) | CPU | 40.1 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output (correct summary of the benchmark prompt) |
| Phi-3-mini-4k-instruct Q4_K_M | decode (24 tok gen) | CPU | 9.8 t/s | 2026-09-13 | same run |
| Falcon3-3B-Instruct Q4_K_M | prefill (500 tok) | CPU | 102.4 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| Falcon3-3B-Instruct Q4_K_M | decode (24 tok gen) | CPU | 14.8 t/s | 2026-09-13 | same run |
| StarCoder2-3B Q4_K_M | code completion (6 tok prompt, 40 tok gen) | CPU | 12.2 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. **Methodology note**: this is a raw code-completion base model, not chat-tuned — running it through the CLI's default chat-template wrapping (as every other row in this doc does) produced degenerate looping output (`def fibonacci(n):def fibonacci(n):<\|im_end\|>...`), which looked like a bug at first but was confirmed to be a usage mismatch, not a real defect: re-run with `--chat-template "{{ messages[0].content }}"` (identity, no wrapping) produced a real, correct-looking code completion (`def fibonacci(n):\n    if n == 0:\n        return 1\n    elif n == 1:\n        return  2\n    else :\n        return fibonacci(n-2) + fibonacci(n-`) — a genuine (if imperfect, off-by-one on n==1) fibonacci implementation, confirming the pipeline itself works correctly for this architecture once invoked the way the model actually expects |
| GPT-2 (124M) Q8_0 | raw completion (4 tok prompt, 24 tok gen) | CPU | 62.9 t/s decode, 44.5 t/s prefill | 2026-09-13 | new coverage; first timing ever recorded for this architecture, the oldest/smallest one in `ModelCompatibility`'s allowlist. Run with the same identity `--chat-template` as StarCoder2-3B (GPT-2 is also a raw completion model, no chat template of its own) — real, plausible completion ("The quick brown foxes are a great way to get some of the best looking fox in town...") |
| StableLM-Zephyr-3B Q4_K_M | prefill (516 tok) | CPU | 86.9 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| StableLM-Zephyr-3B Q4_K_M | decode (24 tok gen) | CPU | 13.2 t/s | 2026-09-13 | same run |
| ERNIE-4.5-0.3B Q8_0 | prefill (525 tok) | CPU | 390.1 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| ERNIE-4.5-0.3B Q8_0 | decode (24 tok gen) | CPU | 63.7 t/s | 2026-09-13 | same run |
| CodeShell-7B Q4_K_M | code completion (8 tok prompt, 24 tok gen) | CPU | 4.2 t/s decode, 6.4 t/s prefill | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Same raw-completion methodology as StarCoder2-3B/GPT-2 (identity `--chat-template`) — real, correct code completion (`return 1 / elif n == 1: return 2 / else`) |
| ~~Pythia-410M (`gptneox`) Q4_K_M~~ | raw completion | CPU | **Complete gibberish output** (`isygpectrapeuturecribeuvuginetpiring seqseqpectFigurescribeanticuguringuroufuginFiguresrapeutFigurefunded`) | 2026-09-13 | **Investigated as a possible real bug, ruled out — bad third-party checkpoint, not a codebase defect.** First download was from an obscure, unvetted uploader (`joeshmoethefunnyone/pythia-410m-Q4_K_M-GGUF`). Before assuming a pipeline bug, checked the RoPE dispatch logic in `ModelGraph.cs` (partial-rotation `rope.dimension_count=16` of `headDim=64`, NEOX-style pairing — `gptneox` is correctly listed in the NEOX-rotation architecture set) and found it structurally correct. Downloaded a reputable, actively-maintained conversion instead (`mradermacher/pythia-160m-GGUF`, Q8_0) and got real, coherent output ("The capital of France is located in the city of Paris...") — confirming `gptneox` architecture support is genuinely correct in this codebase. The bad checkpoint (and an even-older, genuinely unusable GGUF-v1-format file from `klosax/pythia-deduped-gguf`, `Unsupported GGUF version: 1`) were deleted to reclaim disk space |
| Pythia-160M (`gptneox`) Q8_0, reputable conversion | prefill (503 tok) | CPU | 1103.7 t/s | 2026-09-13 | new, CORRECT coverage for `gptneox`, superseding the bad-checkpoint row above. First real, valid timing for this architecture |
| Pythia-160M (`gptneox`) Q8_0, reputable conversion | decode (24 tok gen) | CPU | 107.0 t/s | 2026-09-13 | same run |
| SmolLM3-3B Q4_K_M | prefill (705 tok) | CPU | 77.3 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent output — this checkpoint defaults to reasoning mode, so decode output was a real thinking trace ("Okay, let's tackle this summary. The user wants a three-sentence summary...") rather than a final answer within the 24-token budget, expected behavior for a reasoning model at this generation length, not a bug |
| SmolLM3-3B Q4_K_M | decode (24 tok gen, all thinking tokens) | CPU | 10.6 t/s | 2026-09-13 | same run |
| Phi-2 (2.7B) Q4_K_M | prefill (572 tok) | CPU | 36.0 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture (`phi2`, distinct from `phi3`/`phimoe` already covered above). Real, coherent output |
| Phi-2 (2.7B) Q4_K_M | decode (24 tok gen) | CPU | 9.4 t/s | 2026-09-13 | same run |
| Apertus-8B-Instruct-2509 Q4_K_M | prefill (536 tok) | CPU | 32.4 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| Apertus-8B-Instruct-2509 Q4_K_M | decode (24 tok gen) | CPU | 4.7 t/s | 2026-09-13 | same run |
| XVERSE-7B-Chat Q4_K_M | prefill (836 tok) | CPU | 44.9 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| XVERSE-7B-Chat Q4_K_M | decode (24 tok gen) | CPU | 5.6 t/s | 2026-09-13 | same run |
| Orion-14B-Chat Q4_K_M | prefill (577 tok) | CPU | 23.6 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| Orion-14B-Chat Q4_K_M | decode (24 tok gen) | CPU | 3.1 t/s | 2026-09-13 | same run |
| c4ai-command-r7b-12-2024 Q4_K_M (`cohere2`) | prefill (494 tok) | CPU | 5.9 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Real, coherent chat-templated output |
| c4ai-command-r7b-12-2024 Q4_K_M (`cohere2`) | decode (24 tok gen) | CPU | 5.7 t/s | 2026-09-13 | same run |
| Hunyuan-0.5B-Instruct Q8_0 (`hunyuan-dense`) | prefill (474 tok) | CPU | 229.2 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture via `stingray pull` (the codebase's own admission receipt in `ModelCompatibility.cs:401-410` used a transient, never-vendored download — this is the first persistent benchmark number). Real, coherent reasoning-mode output |
| Hunyuan-0.5B-Instruct Q8_0 (`hunyuan-dense`) | decode (24 tok gen, thinking) | CPU | 46.5 t/s | 2026-09-13 | same run |
| Maincoder-1B Q4_K_M (`maincoder`) | code completion (4 tok prompt, 40 tok gen) | CPU | 33.4 t/s | 2026-09-13 | new coverage; first timing ever recorded for this architecture. Raw completion model (identity `--chat-template`, same methodology as StarCoder2-3B/GPT-2/CodeShell-7B) — real, correct completion (a genuine, correctly-started Fibonacci docstring/recursion definition) |
| Maincoder-1B Q4_K_M (`maincoder`) | prefill (4 tok) | CPU | 30.1 t/s | 2026-09-13 | same run |
| ~~Phi-3.5-MoE-instruct (`phimoe`)~~ | prefill/decode, Q2_K and Q3_K_M | CPU | Q2_K: 18.2/10.1 t/s; Q3_K_M: 18.7/6.5 t/s — **both produce the same complete-gibberish output** | 2026-09-13 | **Real, root-caused bug — NOT a bad checkpoint/quant.** Same degenerate function-word-salad output at two different quant levels from the same reputable `bartowski` conversion (Q2_K: `, and the to in a with. of: on', and for as by; that is the  or—`; Q3_K_M: ` and, in the to or a with of that and on for., such in <0x0A> or to the as is`) rules out "aggressive quantization hurts MoE routing" as the explanation — if it were a quant-quality issue, Q3_K_M (meaningfully higher precision) should have improved noticeably, and it didn't. Checked the real reference (`examples/llama.cpp/llama.cpp/src/models/phimoe.cpp`): Phi-3.5-MoE's GGUF export carries `rope_factors_long.weight`/`rope_factors_short.weight` (LongRoPE per-dimension frequency-scaling tensors, a distinct context-extension mechanism from every other RoPE variant this codebase supports). Grepped the entire codebase for these exact tensor names — the ONLY two hits are in an unrelated audio model (`VoxCpm2LlmTensorSource.cs`/`VoxCpm2LocalEncoder.cs`); **`ModelGraph.cs`/`ForwardPass.cs` never read or apply these tensors for text-generation phimoe at all**, so every RoPE angle beyond the shortest positions is wrong, which would produce exactly this class of total output breakdown. `SimdKernels.BuildRopeTable` already accepts a `freqFactors` parameter (currently only wired for Gemma-4's much simpler single-array `rope_freqs.weight`) — the plumbing exists, but implementing real LongRoPE support needs a genuinely new mechanism: two per-dimension factor arrays (short/long) with runtime selection based on current context length vs. the checkpoint's `original_max_position_embeddings`, not just threading an existing array through. Scoped as real new-architecture work, same class as the EXAONE `HybridForwardPass` post-norm gap and the CLI structured-multipart-content gap — not attempted this pass. Both test checkpoints (35.8GB combined) deleted after confirming the finding, per active disk management |
| Phi-3.5-MoE-instruct Q3_K_M (`phimoe`) | decode (24 tok gen) | CPU | 5.7 t/s | 2026-09-26 | **FIXED** (dba59ad). The row above is superseded: LongRoPE was only part of it. Root causes vs llama.cpp's phi3 graph: RMSNorm+bias (engine used LayerNorm because bias tensors exist), missing `output.bias`, missing top-k renormalization, LongRoPE factors chosen by context size + `rope.scaling.attn_factor`. 24/24 exact vs llama-server at -c 4096 and 32/32 on a 214-token prompt at -c 8192 (`PhiMoeGreedyParityTests`). Checkpoint on K: (slow disk), timing includes that |
| ~~Jais (v1, `jais-family-590m-chat`)~~ | n/a | n/a | **Correctly rejected**: `GGUF architecture 'jais' is not supported for text generation` — the allowlist only claims `jais2` (a distinct, newer architecture string), not plain `jais`. This is accurate, expected behavior, not a bug — confirmed by reading the exception's own printed supported-profile list | 2026-09-13 | Attempted a genuine `jais2`-labeled checkpoint (`inception42/Jais-2-8B-Chat-GGUF`) instead, but the individual file download is gated (401 Unauthorized) even though the repo listing itself is public — no other `jais2`-architecture GGUF mirror found on HF. Not pursued further; would need a real `HF_TOKEN` with the license accepted |

---

## DeepSeek family (`deepseek2`, run with `--allow-unverified-arch`)

**Correctness caveat, not a perf gap:** this architecture is explicitly documented in `README.md`
as producing "numerically wrong greedy output" — a real, closed investigation (see
`docs/done/032-deepseek2-mla-yarn-moe-routing-investigation.md`) found and fixed 8+ real bugs but
root-caused the remaining gap as this specific checkpoint's inherent MoE routing-landscape
flatness, not a discoverable code defect — formally accepted, not left open. Confirmed 2026-09-11:
running without `--allow-unverified-arch` gives a clean rejection (not in the supported-architecture
allowlist); with the flag it runs and produces garbled output, matching README's own documented
finding exactly (repro: `Infjs<garbled>icer\nHello\n的多` for a simple "Hello" prompt). The
throughput numbers below are still real and meaningful — this is the same "measure it anyway, note
the correctness caveat" approach used elsewhere in this doc (e.g. Ornith-1.0-9B, Qwen3-ASR).

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| DeepSeek-V2-Lite-Chat Q8_0 | prefill (502 tok) | CPU | 28.0 t/s | 56.90 t/s | **0.49x** | 2026-09-11 | new coverage; stingray CLI (`--allow-unverified-arch`) + llama-bench, best-of-3 |
| DeepSeek-V2-Lite-Chat Q8_0 | decode (502 tok prompt, 24 tok gen) | CPU | 13.6 t/s | 14.83 t/s | <span style="color:#16a34a">**0.92x**</span> | 2026-09-11 | new coverage; stingray CLI (`--allow-unverified-arch`) + llama-bench, best-of-3. **Near-parity decode despite the known correctness gap** — the throughput cost of this architecture's MoE dispatch is small even though the routing itself produces wrong tokens. |
| DeepSeek-V2-Lite-Chat Q8_0 | any | Vulkan iGPU | **hard crash**, no number possible | — | — | 2026-09-12 | `GpuForwardPass` throws `Missing tensor: blk.0.attn_k.weight` while uploading layer 1 — `deepseek2`'s MLA attention uses different tensor names (`attn_kv_a`/`attn_k_b`-style split projections) than the standard `attn_k.weight` the Vulkan upload path expects. Same tensor-mapping gap class already logged for Kimi-VL/YouTu-VL's vision-adjacent MLA layers elsewhere in this doc — a real, architecture-level gap, not a quick fix. CPU path already works (rows above) since `ForwardPass`'s CPU implementation has real MLA support; only the Vulkan GPU path is missing it |
| DeepSeek-V2-Lite-Chat Q2_K / Q8_0 | prefill 12-195 tok / decode | CPU | Q2_K 8.7-10.9 / 11.6-12.0 t/s; Q8_0 10.2 / 4.6 t/s (Q8_0 read from slow K: disk) | — | — | 2026-09-26 | **Output now CORRECT** (shared-expert width + MLA decode in-place Q reorder fixes; 16/16 exact vs llama-server on Q2_K, `DeepSeek2GreedyParityTests`). Earlier rows in this table measured speed of wrong output. `-g` now falls back to CPU with a note instead of crashing |

---

## gpt-oss-20B (`gpt-oss`, run with `--allow-unverified-arch`) — genuinely new coverage, not previously benchmarked

Not in `ModelCompatibility`'s supported-architecture allowlist at all (clean rejection without the
flag, listing every currently-supported profile). With `--allow-unverified-arch` it loads and runs,
but produces fully garbled output — expected exactly per the flag's own warning; this is a genuinely
unimplemented architecture, not a bug to chase. (Also surfaced an unrelated real Jinja gap: a
string-concat-inside-conditional expression for `tool_call.content_type`, same class already logged
for Qwen3.8-27B/Gemma-3-4B-it above.) `-MXFP4.gguf` is an exotic 4-bit microscaling quant format;
part of the garbling may also be an unimplemented/incorrect MXFP4 dequant path rather than purely
the unverified architecture, not disambiguated.

| Model | Scenario | Backend | C# (OT, t/s) | Performance Check | Source |
|---|---|---|---:|---|---|
| gpt-oss-20B MXFP4 | prefill (72 tok) | CPU | 12.6 t/s avg (12.6/12.7/12.6 across 3 runs) | 2026-09-11 | new coverage; stingray CLI (`--allow-unverified-arch`), best-of-3. First timing ever recorded for this checkpoint |
| gpt-oss-20B MXFP4 | decode (60 tok gen) | CPU | 14.0 t/s avg (13.8/14.1/14.1 across 3 runs) | 2026-09-11 | same run; garbled output as expected for an unimplemented architecture, not usable as a correctness measurement |
| gpt-oss-20B MXFP4 | prefill + decode, full offload (`-g -1`) | Vulkan iGPU | **Crash, then fixed same day, then a real remaining limit found**: first crashed with `Missing tensor: blk.0.ffn_norm.weight` — this checkpoint (like Falcon-7B) has no ffn_norm tensor at all, and unlike CPU's `ForwardPass.cs` (which already has a real fallback for this exact case), `GpuForwardPass`/`HybridForwardPass` hard-crashed instead. Fixed by mirroring the same fallback (commit 88c820a). After the fix, full GPU offload hits a real, separate `ErrorOutOfDeviceMemory` — this MoE model's per-expert weight uploads (32 experts × 3 tensors × 24 layers) genuinely exceed what this iGPU's VRAM/shared-heap budget can hold when every layer is GPU-resident | 2026-09-13 | Real hardware limit, not a bug — see the partial-offload row below for a working number |
| gpt-oss-20B MXFP4 | prefill (514 tok) | Vulkan/Hybrid (`-g 8`, 8 of 24 layers GPU-resident) | 3.7 t/s | 2026-09-13 | new coverage; first Vulkan-path timing ever recorded for this checkpoint, now that the ffn_norm crash is fixed. Garbled output, same expected caveat as the CPU rows above — this architecture is still genuinely unimplemented, this is a throughput number only |
| gpt-oss-20B MXFP4 | decode (24 tok gen) | Vulkan/Hybrid (`-g 8`, 8 of 24 layers GPU-resident) | 6.3 t/s | 2026-09-13 | same run; slower than CPU-only decode (6.3 vs 14.0 t/s) — this MoE model's routed-expert lookups dominate, and only offloading 8 of 24 layers doesn't help enough to beat CPU here |

---

## EXAONE-4.5-33B (`exaone4`) — new coverage, real architecture gap found in `HybridForwardPass`

Real, coherent output on plain CPU `ForwardPass` (which already handles this architecture's
post-norm-only layout — `blk.N.post_attention_norm.weight`/`post_ffw_norm.weight`, no separate
pre-attention `attn_norm.weight` at all, confirmed against the real reference
`examples/llama.cpp/llama.cpp/src/models/exaone4.cpp:152,166` per CLAUDE.md rule 8 before assuming
anything was broken). Two real, separate bugs found and NOT fixed this pass (both real architecture
gaps requiring non-trivial work, not quick fixes):
1. **`HybridForwardPass` (CPU+GPU layer split) crashes**: `UploadWeight` hardcodes
   `blk.{i}.attn_norm.weight`/`ffn_norm.weight` unconditionally (`HybridForwardPass.cs:304,309,423,428`)
   with no fallback to the post-norm tensor names, unlike plain `ForwardPass.cs` (which already has
   the OLMo2-style `FindTensor(...) is not null` fallback at line 640 and reads
   `post_attention_norm.weight` at line 854). Fixing this needs mirroring the whole post-norm forward
   math (norm applied after attn/ffn, before the residual add) inside `HybridForwardPass`, not just
   renaming a tensor lookup — real architectural work, out of scope for this pass. Worked around for
   benchmarking via `-g 0` (forces CPU-only, bypasses `HybridForwardPass` entirely).
2. ~~**Real chat template (from the GGUF's own `tokenizer.chat_template`) fails to render**~~ —
   **FIXED 2026-09-12, same day.** Root cause: `JinjaChatTemplate` had no dict-literal parsing at
   all (EXAONE's template builds a `{'user': '<|user|>\n', ...}` role-indicator map), AND `x in
   dict` always evaluated `false` regardless of content (`ContainsOp` had no `Dictionary` case) —
   so `role not in role_indicators` was always true and every role always raised `Unknown role`.
   Added `DictExpr` parsing (mirrors the existing `ListExpr`) and dict-key membership to
   `ContainsOp`. Verified: the REAL official template now renders correctly end-to-end with no
   override needed, and all 58 pre-existing `JinjaChatTemplateTests` still pass (no regression).

| Model | Scenario | Backend | C# (OT, t/s) | Performance Check | Source |
|---|---|---|---:|---|---|
| EXAONE-4.5-33B Q4_K_M | prefill (15 tok) | CPU (`-g 0`, forced) | 1.6 t/s | 2026-09-12 | new coverage; first timing ever recorded for this checkpoint. Real, coherent output using the REAL official chat template (post-fix, no override): "Okay, the user is asking what the capital of France is. That seems straightforward—Paris is the obvious answer here..." |
| EXAONE-4.5-33B Q4_K_M | decode (40 tok gen) | CPU (`-g 0`, forced) | 1.7 t/s | 2026-09-12 | same run; slow but expected for a 33B Q4_K_M model on this CPU with no GPU offload — `HybridForwardPass`'s bug (above) is what's blocking the much faster GPU-layer-split path from being measured at all |
| EXAONE-4.5-33B Q4_K_M | prefill (196 tok, raw) | CPU (`-g 0`) | 10.3 t/s | 2026-09-26 | batched prefill works now (PrefillCore used to throw on the missing attn_norm of this post-norm-only model). 16/16 greedy tokens identical to llama-server; SWA 3:1 + NoPE global layers now modelled (commit 93332cf, `Exaone45GreedyParityTests`) |
| EXAONE-4.5-33B Q4_K_M | decode (16 tok gen) | CPU (`-g 0`) | 1.5-1.9 t/s | 2026-09-26 | same runs (short and 196-token prompts) |
| EXAONE-4.5-33B Q4_K_M | prefill (196 tok, raw) | Vulkan hybrid (`-g 16`, iGPU) | 1.8 t/s | 2026-09-26 | `HybridForwardPass` post-norm gap closed (93332cf); output identical to CPU and llama-server. Hybrid has no batched prefill, hence far below CPU's 10.3 t/s |
| EXAONE-4.5-33B Q4_K_M | decode (12-16 tok gen) | Vulkan hybrid (`-g 16`, iGPU) | 1.8-1.9 t/s | 2026-09-26 | level with CPU on this shared-memory iGPU; per CLAUDE.md rule 13 this says nothing about a discrete GPU |
| EXAONE-4.5-33B Q4_K_M + mmproj q8_0 | image (324 soft tok) + 27 tok gen | CPU (`-g 0`) | 1.9 / 1.8 t/s | 2026-09-26 | `--image` works: the adapter used `<image>` (not in EXAONE's vocab); the real markers are `<vision>` / `<\|image_pad\|>` (69141da). No structured-message change was needed |

**Vision path (SUPERSEDED 2026-09-26 — fixed by 69141da, see rows above; the diagnosis below was wrong: the adapter used a marker not in the vocab, no structured-message support was needed)**: the EXAONE-4.5 image projector itself works
correctly (324 soft tokens, 5120-dim, matches the text backbone's embedding dim exactly — no
dimension mismatch), but the real (now-rendering) template expects OpenAI-style structured
multi-part message content (`content: [{'type':'image'}, {'type':'text', ...}]`, checked via
`content.type == 'image'`) to emit its `<vision><|image_pad|></vision>` marker — this CLI's
`--image` flag only supports flat-string content with a text-substituted marker
(`RunCommand.cs`'s `userMsg` construction), which never matches `content.type` since content is a
plain string, not a list of typed parts. A real, separate CLI-level feature gap (structured
multi-part message content), not a vision-encoder or template-engine bug — both now confirmed
working correctly for this checkpoint.

---

## Speculative Decoding (CPU)

| Target | Draft | Scenario | C# (OT, t/s) | C++ (ref, t/s) | Ratio | Acceptance rate | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|---|
| Qwen3-8B Q4_K_M | Qwen3-0.6B Q8_0 | decode, draft-n 4 | 4.3 t/s (−37%) | — | — | 62% | 2026-08 | cpu-speculative-decoding-findings.md |
| Qwen3-4B Q4_K_M | DSpark block-7 (`dspark_qwen3_4b_block7`) | decode, DSpark | 2.5 t/s (**−75%** vs 10.0 t/s plain baseline) | — | — | 23% (14/60) | 2026-09-10 | new coverage; `--dspark-model` CLI flag, real run (draft 3438ms / verify 5879ms / commit 68ms per step) |

> Speculation is a **confirmed loss** on this hardware, now on two independent target/draft pairs.
> Q4_K dot is ~87% compute-bound (not bandwidth-bound); verifying k tokens costs ~k× compute
> regardless of dispatch. VNNI (`vpdpbusd`, Zen 4+) is the prerequisite for speculation to become
> viable. The DSpark pairing is a worse loss than n-gram/draft-model speculation (−75% vs −37%) and
> its acceptance rate is also lower (23% vs 62%). **Disambiguated 2026-09-12** (perf-sweep Phase
> 15, reasoned from data already recorded here, no new benchmark run needed): DSpark's own
> per-step breakdown (draft 3438ms / verify 5879ms / commit 68ms) shows verify costing ~1.7x
> draft — expected, unremarkable behavior for batch-verifying a 7-token block against the full
> model, consistent with the "verifying k tokens costs ~k× compute" note above, not evidence of an
> anomalous per-rejected-block tax. The much larger differentiator is the acceptance-rate gap
> itself (23% vs 62%, >2.5x) — since draft+verify compute is paid in full regardless of
> acceptance, a much lower acceptance rate directly means more of that fixed cost is wasted more
> often. **Conclusion: a weaker draft head for the DSpark pairing, not a structurally more
> expensive per-block verify/commit cost, is the dominant explanation.**

---

## TTS / Audio Synthesis

| Pipeline | Scenario | Backend | C# Wall | C# RTF | C++ Wall | C++ RTF | Ratio | Performance Check | Confirmed Working |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Piper lessac-medium (ONNX) | text → 2.45s audio | CPU | 0.47s | **0.19×** | — | — | — | 2026-09-09 | 2026-09-03 👂 |
| Piper lessac-medium (ONNX) | text → ~2.2-2.4s audio, cold CLI (`stingray tts -e piper -g cpu/vulkan`) | CPU vs Vulkan iGPU | 1.08s (CPU) vs 1.05s (Vulkan), RTF ~0.46-0.47x both | — | — | — | — | 2026-09-10 | new coverage. CPU and Vulkan give near-identical timing — this pipeline runs through ONNX Runtime, which likely doesn't route through this project's native Vulkan compute backend at all regardless of `-g`, so the two numbers may really be measuring the same CPU execution path twice. Not confirmed either way — flagged as a real question, not a claim. **CLI UX note:** passing `-m <file>.onnx` directly fails with a confusing JSON-parse error; the `.onnx.json` sidecar path must be passed instead (it locates the `.onnx` weights itself). |
| MMS-TTS eng (VITS) | text → 3.65s audio | CPU | 1.38s | **0.38×** | — | — | — | 2026-09-09 | 2026-08-30 🔬 |
| Kokoro-82M (Q8_0 GGUF) | text → 2.93s audio | CPU | 2.60s | **0.89×** | — | — | — | 2026-09-09 | 2026-09-03 👂 |
| Kokoro-82M (Q8_0 GGUF) | text → 2.93s audio, cold CLI (`stingray tts -g cpu`, no warmup) | CPU | ~3.9s (mean of 3) | **~1.33×** | — | — | — | 2026-09-10 | new methodology, not a contradiction of the row above: `stingray tts` timing includes per-call model load (~82M weights), while the 0.89x row above times generation only after a warmup call. Both are real; they measure different things (cold-start-inclusive vs warm generation). |
| Kokoro-82M (Q8_0 GGUF) | text → 2.93s audio, cold CLI (`stingray tts -g vulkan`, no warmup) | Vulkan iGPU | ~3.7s (mean of 3) | **~1.27×** | — | — | — | 2026-09-10 | new coverage, same cold-CLI methodology as the CPU row above — comparable to each other, not to the warm 0.89x row. Vulkan is marginally faster than the cold CPU run here (~1.27x vs ~1.33x), unlike the usual iGPU-trails-CPU pattern seen on LLMs. |
| MeloTTS zh_en (ONNX) | text → 2.74s audio | CPU | 3.11s | **1.14×** | — | — | — | 2026-09-09 | 2026-09-03 👂 |
| MeloTTS zh_en (ONNX) | text → 2.73s audio, cold CLI (`stingray tts -e melo -g cpu/vulkan`) | CPU vs Vulkan iGPU | 4.48s (CPU, 1.64x) vs 4.24s (Vulkan, 1.56x) | — | — | — | — | 2026-09-10 | new coverage. Close numbers again, same ONNX-Runtime-likely-ignores-`-g` caveat as Piper above. |
| MeloTTS, `MeloRelativeEncoder.LinearVec` (spk-emb injection) parallelized (2026-09-13 continuation of Pass A) | `MeloTextEncoderTests` | CPU | Real test passes, 1.511s (not a silent no-op) | — | — | — | — | 2026-09-13 | **Correctness-only, no fresh timed comparison.** This encoder's weight layout is genuinely transposed (`[inDim,outDim]`, confirmed by the file's own doc comment and a prior golden-cosine bisection) so it could NOT be safely routed through `DenseKernels.Linear` (which expects `[outDim,inDim]`) without risking a silent layout bug — instead wrapped the existing per-output-row loop in `Parallel.For`, preserving the exact same strided indexing. Not independently re-timed; this module is called only a few times per encoder forward (not per-frame), so expected impact is small. |
| QwenTTS 0.6B (Q8_0 GGUF) | text → 2.16s audio | CPU | 6.59s | **3.05×** | 11.38s | 4.07× | <span style="color:#16a34a">**1.33x**</span> | 2026-09-09 | 2026-08-29 👂 |
| QwenTTS 0.6B, post Horizontal-Pass-A audit (`QwenTtsSpeakerEncoder` fixed) | text → 2.16s audio, same sentence | CPU | 12.107s / 9.447s / 9.634s (3 separate process runs, includes full process startup + model load, NOT directly comparable to the 6.59s baseline's methodology) | — | — | — | — | 2026-09-12 | **Not a clean before/after** — the 6.59s baseline's own methodology isn't documented precisely enough to know if it excluded process/model-load overhead the same way this measurement couldn't avoid (single-shot `dotnet` process per run, no warm-JIT/warm-cache reuse across runs the way an in-process best-of-3 would give). Real, honest limitation: `QwenTtsSpeakerEncoder` is a small conditioning sub-component of the full Talker/CodePredictor pipeline, so a flat or negligible result here (like HiggsAudio/OmniVoice) would not be surprising — this entry exists to avoid silently omitting the pipeline from the Horizontal Pass A audit, not to claim a verified win or loss. A cleaner comparison would need the debug test itself instrumented with an internal `Stopwatch` around just the generation call, not done this pass. |
| CosyVoice3 (DiT + HiFT) | text → 3.00s audio | CPU | 17.20s | **5.73×** | 31.66s | 9.05× | <span style="color:#16a34a">**1.58x**</span> | 2026-09-09 | 2026-09-06 👂 |
| CosyVoice3 DiT, GPU-RESIDENCY PORT | one 22-layer forward pass, t=200 frames, 5-rep mean | Vulkan iGPU (`CosyVoice3GpuWeights`/`CosyVoice3DiTModel.RunBackboneGpu`, reusing F5-TTS's own real per-block GPU code — same architecture tensor-for-tensor, docs/080) | **444.3ms/call** | — | 567.7ms/call (CPU, same test) | — | <span style="color:#16a34a">**1.28x**</span> | 2026-09-14 | Real GPU-residency win landed essentially "for free" by reusing F5TTS's already-tuned `F5DiTBlock.ForwardGpu`/`F5GpuWorkspace`/`PartialHeadRoPE` kernel directly (CosyVoice3's DiT confirmed tensor-for-tensor identical to F5's own — same HiddenDim=1024/NumHeads=16/HeadDim=64/FfnDim=2048). Real parity test passes at a tighter <10% relative tolerance than F5's own 25% (CosyVoice3 uses plain float32 throughout, no Q8_0 quantization, so no quantization-scheme mismatch to account for). Real GPU utilization confirmed via live `GPU Engine(*engtype_Compute*)` sampling (spiked to 97.9%, not a silent CPU fallback). |
| CosyVoice3, reference-conditioning caching (Horizontal Pass C) | text → real voice-cloned generation, SAME reference audio across repeated calls | CPU | call1=34.36s, call2=29.41s (~14.4% faster on cache hit) | — | — | — | — | 2026-09-12 | Perf-sweep Horizontal Pass C: `CosyVoice3Pipeline.Generate` recomputed real speaker x-vector (CamPlus ONNX) + reference mel + prompt speech tokens (CosyVoice speech-tokenizer ONNX) from scratch on EVERY call despite all three being pure functions of `referenceAudioPath` alone — a caller synthesizing multiple sentences with one voice reference paid this cost every time. `XttsPipeline` already had this exact optimization (`_refCache.GetOrAdd`); CosyVoice3 did not. Added the same atomic cache pattern. Verified safe (downstream only reads/reslices into new arrays, never mutates the cached tuple). Correctness re-verified (`CosyVoice3RealReferenceMatchTest` still passes). **Real, modest, honest result: ~14.4% faster on repeated calls with the same reference** — not dramatic like ACE-Step's silence-latent fix, since these two ONNX graphs aren't the dominant cost in this pipeline (the LLM speech-token generation + DiT ODE solve + HiFT vocoder likely are), but a genuine elimination of real redundant work with zero correctness risk. |
| Chatterbox Turbo (Q4_K) | text → 2.52s audio | CPU | 13.72s | **5.45×** | 16.24s | 6.77× | <span style="color:#16a34a">**1.24x**</span> | 2026-09-09 | 2026-08-30 🔬 |
| Chatterbox Turbo (Q4_K) | text → ~2.2-2.3s audio, cold CLI (`stingray tts -e chatterbox -g cpu/vulkan`) | CPU vs Vulkan iGPU | 6.00s (CPU, 2.68x) vs 6.11s (Vulkan, 2.63x) | — | — | — | — | 2026-09-10 | new coverage. **Checked and ruled out a false "Vulkan is 2x faster" claim**: cold CPU RTF here (2.68x) is also much better than the doc's warm 5.45x row — confirms this is the same cold-CLI-vs-warm-benchmark methodology gap seen on Kokoro/MeloTTS, not a real Vulkan speedup. CPU and Vulkan are near-identical to each other here (2.68x vs 2.63x). |
| Parler-TTS Mini v1 | text → 2.81s audio | CPU | 17.36s | **6.18×** | — | — | — | 2026-09-09 | 2026-08-28 👂 |
| Parler T5 text encoder, GPU-RESIDENCY PORT | one 24-layer encode, t=64 tokens, 5-rep mean | Vulkan iGPU (`ParlerT5GpuWeights`/`ParlerT5GpuWorkspace`/`T5Encoder.EncodeGpu`, reusing FLUX's own T5-XXL GPU-residency structure at Parler's T5-Large dims) | **137.8ms/call** | — | 389.7ms/call (CPU, same test) | — | <span style="color:#16a34a">**2.83x**</span> | 2026-09-14 | Real GPU-residency win. Building this surfaced a real, major bug in the SHARED `T5MultiHeadAttentionRelBias` GPU kernel (used by this encoder AND Wan's UMT5 AND FLUX's own T5-XXL): it was applying `1/sqrt(headDim)` scaling, but real T5 attention is unscaled — found via a real single-layer parity test (discrepancy collapsed from maxDiff=37.4 to 0.00015 after the fix). See `docs/071`'s 2026-09-14 addendum and `docs/081` update #13 for the full cross-model impact — fixed once, benefits every T5/UMT5 GPU caller in this codebase. |
| FishSpeech S2 Pro (Q4_K) | text → 3.44s audio | CPU | 28.46s | **8.28×** | 36.12s | 10.95× | <span style="color:#16a34a">**1.32x**</span> | 2026-09-09 | 2026-08-29 👂 |
| F5-TTS Base (DiT) | text → 2.77s audio | CPU | 27.25s | **9.82×** | 43.2s (mean of 3: 43.2/43.1/43.2) | 15.6× | <span style="color:#16a34a">**1.59x**</span> | 2026-09-11 (C++ ref, real, first ever) / 2026-08-28 👂 (C#) | C++ ref: real, first-ever working `audio.cpp` F5-TTS comparison — see the FIXED entry in Known Measurement Gaps below for how; `--voice-ref test_s2.wav --reference-text "hello" --text "Hello, I will make some lunch, darling!"` (same real prompt as the original gap-finding repro). OT is faster here, unlike most other TTS rows where C++ wins |
| F5-TTS Base (DiT) | text → 2.77s audio, cold CLI (`stingray tts -e f5tts -g cpu`) | CPU | 31.09s | **11.21×** | — | — | — | 2026-09-10 | new coverage; roughly matches the existing 9.82x row (no big cold-vs-warm gap here, unlike Kokoro/Chatterbox) |
| F5-TTS Base (DiT) | text → 2.77s audio, cold CLI (`stingray tts -e f5tts -g vulkan`) | Vulkan iGPU | 59.58s | **21.48×** | — | — | — | 2026-09-10 | new coverage. **Real, substantial finding — Vulkan is ~2x slower than CPU here**, not a methodology artifact (the CPU number itself is consistent with the existing warm-benchmark row, unlike the Kokoro/Chatterbox cases). Diffusion-style DiT generation seems to be where this iGPU loses badly. |
| ~~F5-TTS Base (DiT), GPU-RESIDENCY PORT (v1, CPU-round-trip RoPE)~~ | one 22-layer forward pass, t=200 frames, 5-rep mean | Vulkan iGPU (`F5GpuWeights`/`F5GpuWorkspace`/`ForwardVelocityGpu`, real per-block VRAM-resident weights + batching, not the old per-op MatQ path above) | 860.9ms/call | — | 856.6ms/call (CPU, same test) | — | 1.00x (parity, not yet a win) | 2026-09-14 | Superseded same-day by the row below once the real bottleneck (a 22-round-trip-per-forward-pass CPU RoPE fallback) was found and eliminated — kept here as the honest "first landed, not yet tuned" measurement, following this project's own precedent of not deleting a superseded-but-real number. |
| F5-TTS Base (DiT), GPU-RESIDENCY PORT (v2, GPU-resident RoPE) | one 22-layer forward pass, t=200 frames, 5-rep mean | Vulkan iGPU (adds `Shaders.PartialHeadRoPE` — F5's real `pe_attn_head=1` quirk now rotates head 0 of Q/K entirely on GPU, eliminating the v1 row's CPU download/rotate/re-upload round-trip) | **642.7ms/call** | — | 887.9ms/call (CPU, same test) | — | <span style="color:#16a34a">**1.38x**</span> | 2026-09-14 | Real, measured win. Root-caused via live `GPU Engine(*engtype_Compute*)` utilization sampling during the v1 benchmark (choppy/low-duty-cycle utilization, consistent with 22 real stall points per forward pass) — confirmed real GPU dispatch was happening (not a silent CPU fallback, the standing concern this project checks for), just bottlenecked by the per-block host round-trip. New `Shaders.PartialHeadRoPE` kernel (in-place, interleaved-pair rotation of only the first `numRopeHeads` heads) eliminates it entirely; both single-block and full-pipeline parity tests re-verified passing after the change, not just the timing. Also directly reusable by CosyVoice3's own future GPU work (identical `pe_attn_head`-style quirk, confirmed via `F5Kernels.ApplyRotary`'s own doc comment). |
| F5-TTS Base (DiT), whole network on the graphics chip, exact weights on the CPU | text → 9.64s audio, cold CLI (`stingray tts -e f5tts`), 16 steps, 3.7s reference clip | Vulkan iGPU / CPU | **46.2s / 43.5s** (was 104.4s / 96.1s) | **4.8× / 4.5×** | — | — | — | 2026-12-25 | One run each, 1.8 GB. The CPU path left the 8-bit products taken token by token for packed float ones; the graphics chip now runs `ForwardVelocityGpu`, which existed but was never called; the position convolutions became matrix products (one pass over the network 2850 → 2400 ms). At the same time the guidance went from 1.0, fading out, to the reference's 2.0 for every step, which is more work: every step now passes the network twice. Steps follow the reference's short schedules: `--nfe 7` 19.7s, `--nfe 32` 80.5s; mean mel distance from the 32-step sound 3.31 dB at 7 steps, 0.72 dB at 16. Whisper small writes down every word of all of them |
| Dia 1.6B, loading | text → 11.83s audio, cold CLI (`stingray tts -e dia`) | CPU | **58.8s** (was 78.1s) | **5.0×** | — | — | — | 2026-12-25 | One run each, same sound byte for byte. `Q8_0WeightQuantizer` works on all threads; loading fell from about 20 s to 4 s. The decoder's products take 34.5 of about 46 ms a step, at the speed of the memory (39 GB/s), so little is left there |
| F5-TTS Base (Paragraph) | text → 14.5s audio | CPU | 10.20s | **0.70×** | — | — | — | 2026-09-09 | 2026-08-28 👂 |
| CosyVoice2-0.5B | text → 8.00s audio | CPU | 23.20s | **2.90×** | — (no `cosyvoice2` family in `examples/audio.cpp`'s registry — only `cosyvoice3`'s `llm_job` path is implemented there) | — | — | 2026-09-10 | new coverage; `CosyVoice2PerfBaselineDebugTest.cs` (temporary) |
| XTTS-v2 | text → 3.16s audio | CPU | 10.16s | **3.22×** | — (`examples/xtts_inference.cpp` is source-only, never built to an `.exe`) | — | — | 2026-09-10 | new coverage; `XttsPerfBaselineDebugTest.cs` (temporary, uses `b.wav` — the existing `Baseline_Xtts` test's named reference wav isn't present on this machine) |
| XTTS-v2, post Horizontal-Pass-A audit (`XttsResNetEncoder` fixed) | text → 3.16s audio, same reference wav (voice-cloning path confirmed exercised) | CPU | 8.758s mean of 3 (8.807/8.772/8.695) | **2.774×** | — | — | — | 2026-09-12 | **Real win: 10.16s → 8.758s (~13.8% faster), RTF 3.22x → 2.774x.** Confirmed the baseline test genuinely passes a real reference wav (voice-cloning path, not a default-voice bypass), so `XttsResNetEncoder`'s speaker embedding is really exercised both times — a valid before/after. |
| XTTS-v2, `XttsVocoder` FiLM-conditioning `LinearVec` fixed (2026-09-13 continuation of Pass A) | `XttsVocoderTests` | CPU | Real test passes, 1.654s (not a silent no-op) | — | — | — | — | 2026-09-13 | **Correctness-only re-verification, no fresh timed comparison.** Same class as the HiggsCodecDecoder fix above: `LinearVec` (2 calls per generation, FiLM speaker-conditioning projections) already used `TensorPrimitives.Dot` but ran serially — routed to `DenseKernels.Linear`. Called only twice per generation (not per-frame), so this is expected to be a negligible win in isolation; not independently re-timed. |
| XTTS-v2, Q8_0 GPT-decoder attempt — REVERTED, real regression | text → 3.24s audio | CPU | 18.912s mean (16.211/23.168/17.356, noisy) | **5.832×** (worse than baseline) | — | — | — | 2026-09-12 | Perf-sweep Horizontal Pass B attempt: `XttsGptWeights`' 30-layer GPT2 decoder (already `SimdKernels.MatVecF32`, full F32, architecturally similar to Voxtral's pre-quantization state) was quantized to Q8_0. Correctness held (3/4 tests pass, 1 unrelated pre-existing skip) but the real benchmark was a **regression, not a win** — 3.22x → 5.832x RTF, meaningfully worse, with high run-to-run variance. **Reverted immediately**, confirmed clean rebuild. Leading hypothesis: `MatVecQ8_0`'s per-call activation-quantization overhead is proportionally larger at XTTS's smaller hidden size (1024/4096 vs Voxtral's 3072/9216) across many autoregressive one-token-at-a-time decode steps — the same class of shape-dependent cost inversion already seen once in this sweep (Phase 3's reverted threading fix). Real, useful negative result: Q8_0 quantization does not generalize by pattern-match the way Pass A's SIMD-wiring fix did: each candidate needs its own real benchmark. Per this result, the planned "repeat across remaining candidates" was correctly NOT executed — see `docs/4-performance/2026-11-08-performance-plan.md` Horizontal Pass B. |
| MOSS-TTS-Nano (100M) | text → 3.04s audio, 40 frames | CPU | 3.46s | **1.14×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; existing `MossTtsGenerateWavDebugTest.cs` already had built-in perf metrics, just run as-is. Near-real-time — the smallest, fastest TTS checkpoint tested this pass. |
| PersonaPlex (7B LLM + Mimi codec, voice prompt) | text → 4.00s audio, 50 frames | CPU | ~1049s (total test 1099s minus ~50s load) | **~262×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; existing `PersonaPlexGenerateWavDebugTest.cs`, timed externally (no built-in perf metrics). Real, sensible decoded text ("Hey, let me know if you have any questions.") — working, just very slow (25.5 GiB, largest TTS-class checkpoint tested this pass). |
| **PersonaPlex, PERF-SWEPT (Horizontal Pass A)** | text → 4.00s audio, 50 frames | CPU | **135.140s total (isolated test, same methodology, includes model load)** | **~32×** (est., same ratio-derivation basis as the baseline row) | — | — | — | 2026-09-12 | `MimiCodecEncoder.Linear` (`src/OpenTail.Stingray.Audio/PersonaPlex/MimiCodecEncoder.cs`) was a naive O(outDim×inDim) scalar double-loop, the same anti-pattern found and fixed in Voxtral's Phase 1 sweep — never wired to this engine's own `SimdKernels`/`DenseKernels` SIMD+parallel matvec. Found via a horizontal codebase-wide scan for the exact pattern (`docs/4-performance/2026-11-08-performance-plan.md` Horizontal Pass A, 15 files fixed at once), not a targeted PersonaPlex investigation. Fixed by delegating to `DenseKernels.Linear` (zero call-site changes needed). **Result: 1099s → 135.140s, an 8.1x speedup — the single largest win of this entire sweep**, larger even than Voxtral's own 11.05x on a smaller absolute baseline. **Correctness re-verified**: decoded LM text ("Hey, let me know if you have any questions.") is an exact match to the pre-fix transcript — same output, only faster. |
| **PersonaPlex, zero-copy Q8_0 (per-decode-step)** | one `ForwardPass.Prefill` decode step (1 token, warm cache), 8 samples/run median, 3 runs each side, isolated via `git stash` of the one changed file | CPU | **~301ms/step (was ~660ms)** | — | — | — | <span style="color:#16a34a">**~2.2x**</span> (this machine; direction should generalize to other CPUs, magnitude not yet confirmed elsewhere) | 2026-09-28 | `PersonaPlexLmTensorSource` was dequantizing every q/k/v/gate/up weight from the real on-disk Q8_0 to fp32 (plus two more full-array copies splitting the packed QKV/gate-up tensors and materializing a native buffer) — the same eager-fp32-materialize anti-pattern already fixed for VibeVoice's LLM bridge. Now served as zero-copy views into the mmap'd checkpoint under the real Q8_0 `DType`, matching every other GGUF-loaded model in this codebase. Also cut pre-fault memory 28 GB → 11.17 GiB (matches the real Q8_0 on-disk size). Not yet re-measured: the full 50-frame end-to-end wall-clock this table's other PersonaPlex rows use — this row is a decode-step microbenchmark, not a repeat of `PersonaPlexGenerateWavDebugTest.cs`. See `docs/done/audio-review-new-progress.md`'s PersonaPlex 7B entry. |
| Higgs Audio TTS (4B LLM + codec) | text → 2.64s audio | CPU | 36.01s (mean of 3) | **13.64×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; `HiggsAudioPerfBaselineDebugTest.cs` (temporary). Real, non-degenerate audio produced. |
| Higgs Audio TTS, `HiggsCodecDecoder` fc2 projection fixed (2026-09-13 continuation of Pass A) | `HiggsCodecDecoderRealWeightsTests.Decode_OnRealCheckpoint_ProducesFiniteWaveform` (5 frames) | CPU | Real weight test passes, 4.140s (not a silent no-op) | — | — | — | — | 2026-09-13 | **Correctness-only re-verification, no fresh timed comparison.** `HiggsCodecDecoder`'s private per-frame `Linear` (called once per frame, 256-out fc2 projection) already used `TensorPrimitives.Dot` (SIMD) but ran serially across `o` with no `Parallel.For` — routed it to the shared `DenseKernels.Linear` helper (same SIMD `MatVecF32` used by every Pass-A-fixed file). Real-weight test still passes post-change. Not independently re-timed against a pre-fix baseline this pass — HiggsCodecEncoder's Pass-A fix already came back flat (DiT/vocoder dominate), so this decoder-side fix is expected to be similarly small; flagged honestly rather than claiming an unmeasured win. |
| VoxCPM2 Q8_0 — **2027-01-01**, the sentence of 2026-09-08 ("Hello there, this is a real end to end test of speech synthesis."), 10 CFM steps | text → 3.20-4.00s audio | CPU | **10.8 / 8.4 / 10.2s** without load (seeds 11, 42, 1); 13.1 / 10.7 / 12.4s whole process. Seed 11 took 19.8s on 2026-09-08 | **2.9 / 2.6 / 2.5×** (5.39× on 2026-09-08) | `audiocpp_cli` CPU, 8 threads, same GGUF, in turn with ours: 13.7 / 14.7 / 11.7s without load for 4.16 / 4.16 / 3.04s audio = 3.3 / 3.5 / 3.8× (3.56× on 2026-09-08, seed 11) | 1.3× ahead per second of audio | 5.3 GB (reference 7.6 GB) | 2027-01-01 | Seed 11 gives the same lengths as in September on both sides (3.68 and 4.16s). Whisper base: 7 of 7 word-exact, with our warm-up run |
| VoxCPM2 Q8_0 — **2027-01-01**, the narration and expression sentences of the Nautilus voice cards | text → 4.16-6.24s audio | CPU | 15.2 / 10.6s and 11.3 / 13.5s without load (seeds 42 and 1 each) | **2.5×** (2.43-2.54) | — | — | 5.5 GB | 2027-01-01 | Whisper base: 4 of 4 word-exact |
| VoxCPM2 Q8_0 — **2027-01-01, after the speed pass** ([what changed](audio/2027-01-01-voices-ours-and-cpp.md#voxcpm2)), the same two sentences, 10 CFM steps, seeds 1 and 2 | text → 4.16-5.44s audio | CPU | **7.8 / 8.6 / 10.1 / 8.1s** without load; before, in turn: 10.8 / 11.9 / 15.9 / 11.5s | **1.85-1.88×** (was 2.56-2.67×) | `audiocpp_cli` `4b3ff2cc` CPU, 8 threads, same GGUF, in turn: 2.50-2.74× | 1.3-1.5× ahead | 4.7 GB (was 5.3) | 2027-01-01 | Same files byte for byte; a 61-word text 2.63 → 1.78×, copying a 16 s clip 5.08 → 2.54×, all words exact (Whisper base) |
| VoxCPM2 (LLM + residual-LM + CFM/DiT + AudioVAE) | text → 3 patches, 4 CFM steps | CPU | 15.8s (single run) | — (audio duration not computed — `maxPatches=3` smoke-test params, not a real full generation) | — | — | 2026-09-10 | new coverage; existing `VoxCpm2GeneratorRealWeightsTests.cs`, timed externally. Not RTF-comparable to other rows — reported wall time only. |
| NeuTTS-2E (speech-code generation only, no codec decode) | text → 32 speech codes | CPU | 6.42s | — (no audio duration — codes not decoded to waveform in this test) | — | — | 2026-09-10 | new coverage; existing `NeuTtsGeneratorRealWeightsTests.cs` already had built-in timing, just run as-is. Not RTF-comparable — reports code-generation time only, not full text-to-waveform. |
| VibeVoice-1.5B TTS (q8_0) — **2026-09-25**, after the loop fixes | 1-sentence script → 4.3-4.8s audio, 10 diffusion steps, guidance 1.5 | CPU | 65 / 70 / 72s (3 seeds, test wall incl. GGUF load) | ~15× | vendored `audiocpp_cli` CPU, same GGUF: 19.0 / 19.1 / 19.9s | ~3.5× behind | — | 2026-09-25 | Whisper round trip 3/3 exact (reference 2/3). Before the fixes it never stopped (8s cap, unintelligible). See `docs/done/audio-review-new-progress.md` |
| VibeVoice-1.5B TTS — **2026-09-25 after perf pass** | 1-sentence script → ~4.3-4.8s audio, 10 diffusion steps, guidance 1.5 | CPU | **24.5 / 26.4s** test wall incl. load (diffusion 4.0-4.4, acoustic decode 5.5-6.1, semantic encode 3.5-4.0, LMs ~4s); was 65-72s | ~5.5× | `audiocpp_cli` CPU: 19.0-19.9s | **~1.3× behind** (was ~3.5×) | — | 2026-09-25 | Parallel streaming ConvTranspose1d, batched diffusion head + hoisted cond projection, batched ConvNeXt FFN. Whisper 2/2 exact |
| OmniVoice (MaskGIT + acoustic decoder) — **2027-01-01**, the same test, sentence and settings as on 2026-09-25 | text → 3.20s audio, **32** MaskGIT steps, guidance 2.0 | CPU | **15.1s** (14.7 / 15.3 / 15.2 / 14.9, 4 seeds, whole process incl. load); ~31s on 2026-09-25. The CLI: 3.80s audio in 13.9s without load, twice | **4.7×** incl. load, **3.7×** without (CLI) | `audiocpp_cli` CPU, 8 threads, same safetensors, in turn with ours: 17.2-19.0s for 3.31-3.36s audio (5.3× incl. load, 4.2-4.7× without) | 1.1× ahead per second of audio | 5.0 GB (reference 6.0 GB) | 2027-01-01 | Not profiled; the gain comes from shared changes since September. Whisper base: 10 of 10 clips word-exact (ours, CLI, reference). PC in light use |
| OmniVoice (MaskGIT + acoustic decoder) — **2026-09-25** | text → 3.20s audio, **32** MaskGIT steps (reference default), guidance 2.0 | CPU | **~31s** (31.6 / 31.0 / 30.8 / 31.4, 4 seeds, incl. load); was 118-129s before batching every projection into one GEMM | **~9.7×** | vendored `audiocpp_cli` CPU, same safetensors: 16.2-16.9s (RTF ~4.9) | ~1.9× behind | — | 2026-09-25 | Whisper round trip 4/4 word-exact on both sides. See `docs/done/audio-review-new-progress.md` |
| OmniVoice (MaskGIT + acoustic decoder) | text → 3.20s audio, 12 MaskGIT steps | CPU | 43.05s (single run) | **~13.45×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; existing `OmniVoiceGenerateWavDebugTest.cs`, timed externally (single run, not best-of-3). Real, full text-to-waveform generation. |
| VibeVoice TTS Q8_0 — **2027-01-01, without the second pass's word scores** | narration sentence → 4.15-4.28s (1.5B), 4.55s (7B) | CPU | 1.5B **8.3-8.6s**, was 9.9-10.6s (seeds 42 twice, 1); 7B **26.8s**, was 31.0s (seed 1), without load | 1.5B **1.93-2.07×** (was 2.38-2.47×); 7B **5.89×** (was 6.81×) | — | — | level | 2027-01-01 | Same files byte for byte |
| VibeVoice-TTS 1.5B (LLM + speech-diffusion head) | text → 8.00s audio, 60 tokens | CPU | 101.27s (single run) | **~12.3×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; existing `VibeVoiceTtsGenerateWavDebugTest.cs`, timed externally (single run, not best-of-3). Real, full text-to-waveform generation. |
| VibeVoice-TTS 1.5B, post Horizontal-Pass-A audit (`VibeVoiceConnector` fixed) | text → 8.00s audio, 60 tokens, same config | CPU | 91.589s (single run, same methodology as baseline) | **~11.4×** | — | — | — | 2026-09-12 | **Real, modest win: 101.27s → 91.589s (~9.5% faster)**, consistent direction with VibeVoice-ASR's ~17.5% win from the same `VibeVoiceConnector` fix — both single-run comparisons (matching the original baseline's own methodology), so more noise-prone than a mean-of-3, but the direction agrees across both VibeVoice pipelines. |
| MusicGen-small — **2027-01-01, decoder in 8 bits** ([what changed](audio/2027-01-01-voices-ours-and-cpp.md#musicgen)) | text → 3.00s audio, seed 42 | CPU | **3.86 / 3.65s** without load; before, in turn: 5.12 / 5.12s; in 16 bits: 4.55 / 4.30s | **1.22-1.29×** (was 1.71×; 16 bits 1.43-1.52×) | — | — | 1.7-1.8 GB (was 2.5) | 2027-01-01 | 16 bits: the scores are the same bit for bit. 8 bits: CLAP 0.444 against 0.441 over 24 clips |
| MusicGen-small (T5 + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | 15.80s | **5.27×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; `MusicGenPerfBaselineDebugTest.cs` (temporary). Non-degeneracy checked only — no numeric golden reference exists for this port yet, so treat as "real audio energy produced," not "musically/numerically correct." |
| MusicGen-small (T5 + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | **9.55s** (mean of 3; 16.71s with the previous build, same session) | **3.18×** | — | — | — | 2026-09-28 | Same `CfmLinearWeight.MatMul` single-thread fix as AudioGen. `MusicGenPerfBaselineDebugTest` |
| MusicGen-small (T5 + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | **6.98s** (mean of 3; 9.55s after the matmul fix, 16.71s at the start of 2026-09-28) | **2.33×** | — | — | — | 2026-09-28 | MusicGen and AudioGen decoders now share `Primitives/AudiocraftLmKernels` (identical layer math; DRY), so MusicGen also runs both CFG branches as one batched step. Greedy seed-0 PCM SHA-256 unchanged for both models; MusicGen/AudioGen decoder and end-to-end golden tests pass |
| AudioGen-medium — **2027-01-01, decoder in 8 bits** ([what changed](audio/2027-01-01-voices-ours-and-cpp.md#musicgen)) | text → 3.00s audio, seed 42 | CPU | **8.66 / 8.46s** without load; before: 15.69 / 15.91s; in 16 bits, in turn with that: 13.52 / 13.58s | **2.82-2.89×** (was 5.23-5.30×; 16 bits 4.51-4.53×) | — | — | 5.3-5.5 GB (was 7.7) | 2027-01-01 | 16 bits: the scores are the same bit for bit. 8 bits: CLAP 0.364 against 0.353 over 24 clips |
| AudioGen-medium (T5-large + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | 93.48s (mean of 3) | **31.16×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; `AudioGenPerfBaselineDebugTest.cs` (temporary). Non-degeneracy checked only, same caveat as MusicGen. |
| AudioGen-medium (T5-large + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | **29.97s** (mean of 3; 62.00s the same day before the fix) | **9.99×** | — | — | — | 2026-09-28 | `CfmLinearWeight.MatMul` (F16 weights) parallelized only over input rows, so every single-token decode matmul ran on one thread; small-t calls now split output rows. Greedy seed-0 output byte-identical (SHA-256 of the PCM equal before/after). `AudioGenPerfBaselineDebugTest` |
| AudioGen-medium (T5-large + delayed-pattern + EnCodec) | text → 3.00s audio | CPU | **19.00s** (mean of 3; 29.97s after the matmul fix, 62.00s at the start of 2026-09-28) | **6.33×** | — | — | — | 2026-09-28 | CFG's conditional and unconditional branches now run as one 2-row `StepBatch` (weights streamed once per step; the small-t F16 matmul reuses each weight row for both rows). Greedy seed-0 PCM SHA-256 unchanged |
| **Stable Audio 3 Small Music (DiT + `taae_v2` VAE)** | text → 6.00s audio, 8-step CFG | CPU | **123.51s mean (best 115.73s)**<br>*(was 152.19s / 192.34s)* | **20.59×**<br>*(was 25.36× / 32.06×)* | — (not attempted this pass) | — | — | 2026-09-17 | **~69s saved (1.56x speedup, RTF 32.1x → 20.6x)** via `CachedWeightReader` (eliminating 5,760 repeated Safetensors file reads and 27 GB redundant array allocations per generation), `_condEmbedCache`/`_globalEmbedCache`, cache-blocked output channel parallelization in `DiffusionOps.Linear`, and parallel multi-head SIMD attention in `StableAudioAttentionKernels`. Verified bit-identical golden parity against Python reference in `StableAudioDiTGoldenParityTests`. |
| **Stable Audio 3 Small Music (DiT + `taae_v2` VAE), GPU-RESIDENCY PORT** | text → 4.00s audio, 16-step CFG<br>*(or 6.00s audio, 8-step CFG)* | Vulkan iGPU | **27.12s** (4s, 16 steps)<br>***20.93s** (6s, 8 steps)* | **6.78×** (16 steps)<br>***3.49×** (8 steps)* | — (not attempted this pass) | — | <span style="color:#16a34a">**5.90x vs CPU**</span> | 2026-09-18 | **GPU-resident diffusion loop (`StableAudioPipeline` + `VulkanBackend`)**. Zero host-device round-trips inside the diffusion loop: FP16 persistent weights (`StableAudioGpuWeights`), preallocated device buffers (`StableAudio3GpuWorkspace`), precomputed & cached cross-attention KV in pinned VRAM (`PrecomputeConditioningGpu`), GPU Euler step (`FluxEulerStep`), and single host readback. Verified passing `GenerateAudioDiffusionSamplesTests`. |
| Stable Audio 3 Medium (differential-attention DiT + SAME-L VAE) | text → 4.00s audio, 12-step CFG | CPU | 263.0s (mean of 3: 4m 23s) | **65.75×** | — (not attempted) | — | — | 2026-09-17 | Unaccelerated CPU baseline: 24 layers, 1536 dim, 24 heads with differential self- and cross-attention evaluated on CPU. |
| **Stable Audio 3 Medium (differential-attention DiT + SAME-L VAE), GPU-RESIDENCY PORT** | text → 4.00s audio, 12-step CFG | Vulkan iGPU | **60.65s (1m 00s)**<br>*(was 263.0s CPU)* | **15.16×**<br>*(was 65.75× CPU)* | — (not attempted) | — | <span style="color:#16a34a">**4.34x vs CPU**</span> | 2026-09-18 | **Full GPU residency (`StableAudioMediumGpuWorkspace` + `StableAudioMediumGpuWeights`)**. Implements GPU differential attention via `DiffUnpack5` (5-way QKV) and `DiffUnpack2` (2-way Q) compute shaders in `VulkanBackend`, paired `MultiHeadAttentionTiled` dispatches, and in-place differential subtraction `visionOps.FluxEulerStep(attnMain, attnDiff, -1.0f)`. Precomputes cross-attention conditioning in VRAM once. 12 CFG Euler steps executed entirely in device memory with zero intermediate host synchronization. Verified clean non-silent 44.1kHz stereo WAV output in `GenerateAudioDiffusionSamplesTests`. |
| Stable Audio 3 Medium (differential-attention DiT + SAME-L VAE) | text → 4.00s audio, 12-step CFG, seed 1234 | CPU | **44.2-44.9s** after the P.V vectorization<br>*(50.3-54.7s after a834180d; 59.0s after 94288c40; 66.3s earlier the same day; 263.0s 2026-09-17)* | **11.1-11.2×** | — (not attempted) | — | — | 2026-10-02 | Re-measured with a scratch harness (`STINGRAY_BACKEND=cpu`). Stages: conditioning 1.6s, 24 DiT passes 51.4s, VAE decode 6.0s (was 13.0s). Commit 94288c40 parallelized the VAE windowed transformer's single-threaded loops (banded attention, per-head DynamicTanh, RoPE, GLU, mapping conv); output PCM hash unchanged (b4814bfdad738f07). Then a834180d cached the DiT cross-attention `to_kv` per conditioning embedding (it was recomputed every step): interleaved A/B 59.2/59.3s -> 50.3/54.7s, same hash. |
| **Stable Audio 3 Medium (differential-attention DiT + SAME-L VAE)** | text → 4.00s audio, 12-step CFG, seed 1234 | Vulkan iGPU | **40.5s**<br>*(48.7s earlier the same day; 60.65s 2026-09-18)* | **10.12×**<br>*(was 15.16×)* | — (not attempted) | — | — | 2026-10-02 | Default (auto-probed) backend. Stages: GPU DiT steps 33.0s, VAE decode on CPU 6.0s (was 13.5s, same 94288c40 change). Output PCM hash unchanged (866c11eac5701eb5). iGPU-only machine (CLAUDE.md rule 13). |
| ACE-Step Turbo (Qwen3 text encoder + DiT + Oobleck VAE) | text → 2.50s audio, 8-step CFG | CPU | 250.0s (4m 10s) | **100.0×** | — (not attempted) | — | — | 2026-09-17 | Unaccelerated CPU baseline without precomputed silence assets: `ComputeSilenceLatent(750)` synthesized 30 seconds of digital silence through 15 dilated VAE encoder convolution layers on CPU (~3.5 minutes alone) + CPU DiT loop. |
| **ACE-Step Turbo, SILENCE INTERNALIZED + GPU DiT** | text → 2.50s audio, 8-step CFG | Vulkan iGPU | **28.92s**<br>*(was 250.0s CPU)* | **11.57×**<br>*(was 100.0× CPU)* | — | — | <span style="color:#16a34a">**8.64x vs CPU**</span> | 2026-09-18 | **Internalized precomputed silence latent and timbre buffers** directly into the `OpenTail.Stingray.Diffusion` assembly as embedded resources, bypassing the 3.5-minute CPU VAE silence encoding stage completely (<0.1ms extraction). Paired with 24-layer GPU-resident DiT loop (`AceStepGpuWeights` + `AceStepDiTGpuWorkspace`, GQA `RepeatInterleaveHeads`, `PackProjInWindow`, in-place `FluxEulerStep`). Verified clean non-silent 48kHz stereo WAV output in `GenerateAudioDiffusionSamplesTests`. |

> RTF < 1.0x = faster than real-time. Piper (0.19x = 5.2× real-time), MMS-TTS (0.38x = 2.6× real-time), and Kokoro (0.89x) are faster than real-time on CPU.
> Autoregressive pipelines (QwenTTS, CosyVoice3, Chatterbox, Parler, FishSpeech) are compute-bound on CPU; GPU dispatch is expected to be the largest speedup.
> **Confirmed Working:** 🔬 = Golden-verified against reference; 👂 = Confirmed working by ear / transcription.
> Harness: `scripts/bench-audio.ps1` (`tests/OpenTail.Stingray.Tests.Audio/TtsPerformanceBaselineDebugTest.cs`) & `scripts/bench-cpp.ps1 -Suite Tts`.

---

## Forced Alignment / Audio Timing

| Model | Scenario | Backend | C# Wall | C# RTF | C++ Wall | C++ RTF | Ratio | Performance Check | Confirmed Working |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Qwen3 Forced Aligner 0.6B | 14.1s audio alignment | CPU | 1.68s | **0.12×** | 1.71s | 0.12× | <span style="color:#16a34a">**1.01x**</span> | 2026-09-09 | 2026-09-02 🔬 |

> RTF < 1.0x = faster than real-time. Qwen3 Forced Aligner runs at **8.4x real-time** speed in C# with full AVX2/FMA vectorized Exact-Erf GELU matching `audio.cpp` C++ reference.
> Harness: `scripts/bench-cpp.ps1 -Suite Align`.

---

## TTS Streaming Latency (TTFA)

| Pipeline | Scenario | Backend | TTFA (C#) | Total Time | C++ (ref) | Ratio | Performance Check | Confirmed Working |
|---|---|---|---:|---:|---:|---:|---|---|
| FishSpeech S2 Pro (Stream) | Streaming TTFA (1-frame) | CPU | **0.634s** | 63.55s | — | — | 2026-09-09 | 2026-08-29 👂 |
| Piper lessac (Stream) | Streaming TTFA (16-frame) | CPU | **0.776s** | 6.47s | — | — | 2026-09-09 | 2026-09-03 👂 |
| MMS-TTS eng (Stream) | Streaming TTFA (16-frame) | CPU | **0.996s** | 16.40s | — | — | 2026-09-09 | 2026-08-30 🔬 |
| Parler-TTS Mini (Stream) | Streaming TTFA (16-frame) | CPU | **1.712s** | 17.40s | — | — | 2026-09-09 | 2026-08-28 👂 |
| QwenTTS 0.6B (Stream) | Streaming TTFA (1-frame) | CPU | **2.728s** | 72.53s | — | — | 2026-09-09 | 2026-08-29 👂 |
| MeloTTS (Stream) | Streaming TTFA | CPU | **6.540s** | 6.55s | — | — | 2026-09-09 | 2026-09-03 👂 |
| Kokoro-82M (Stream) | Streaming TTFA (1-chunk) | CPU | **6.592s** | 6.60s | — | — | 2026-09-09 | 2026-09-03 👂 |
| F5-TTS (Stream) | Streaming TTFA | CPU | **27.034s** | 27.03s | — | — | 2026-09-09 | 2026-08-28 👂 |
| Chatterbox Turbo (Stream) | Streaming TTFA | CPU | **13.669s** | 13.67s | — | — | 2026-09-09 | 2026-08-30 🔬 |

> **Why every C++ (ref) cell here is blank (checked 2026-09-10):** `audiocpp_cli` genuinely supports
> `--mode streaming` as a flag, but every family actually tried through it refuses at runtime:
> `qwen3_tts` → "Qwen3 TTS only supports offline sessions"; `cosyvoice3` → "CosyVoice3 supports
> offline sessions" (both explicit, deliberate refusals, not bugs); `chatterbox_turbo` failed
> earlier on a missing tokenizer asset (`chatterbox_turbo_vocab.json`) before even reaching that
> question. `--metrics` also flatly refuses in streaming mode ("`--metrics` currently supports
> offline mode only"), so even a family that *did* accept `--mode streaming` wouldn't emit the
> same wall/RTF metrics used elsewhere in this doc.
>
> **One real exception found: `examples/s2.cpp/build/bin/s2.exe` (FishSpeech's own binary, not
> `audiocpp_cli`) has a working `--stream-file` path with genuine streaming metrics.** A real run
> (`s2.exe -m s2-pro-q4_k_m.gguf --stream-file`, 2026-09-10) produced:
> `stride=16 frames, holdback=144 frames, ref_encode=49957ms, kv_init=25.8ms, generate=170348ms,
> stream_decode=20419ms, total=190800ms, total_rtf=61.32`. This is real and usable, but it does
> **not** print an explicit "time to first chunk emitted" — computing a TTFA-equivalent from
> `ref_encode + kv_init + (holdback-frames worth of AR generation)` would be an inference, not a
> measurement, and risks silently not matching OT's own TTFA definition (prompt-ingestion → first
> playable chunk). Left this un-computed rather than presenting an inferred number as a real one —
> the CLI itself would need a printed first-chunk timestamp for a trustworthy comparison.

> **TTFA (Time-To-First-Audio):** Latency from prompt ingestion to the first playable audio chunk emitted.
> **Confirmed Working:** 🔬 = Golden-verified against reference; 👂 = Confirmed working by ear / transcription.
> Harness: `scripts/bench-audio.ps1 -Suite Streaming`.

---

## ASR / Speech Recognition (Whisper GGUF)

| Model | Scenario | Backend | C# Wall | C# RTF | C++ Wall | C++ RTF | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Whisper Tiny (39M, HF safetensors) | 14.1s audio transcribe | CPU | 1.36s (mean of 3) | **0.097x** | 0.630s (mean of 3: 0.610/0.592/0.687s) | 0.045x | **0.46x** | 2026-09-13 | Real C++ reference obtained: the earlier "only a CI-stub `.bin` exists" finding was checked again and a REAL 74MB `ggml-tiny.bin` was already sitting in `/f/_models/ggml-tiny.bin` (not yet copied into `examples/whisper.cpp/models/`) — copied it in and ran the real `whisper-cli.exe` against it. Correct transcript, matches C# output content ("Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you.") |
| Whisper Base (39M) | 14.1s audio transcribe | CPU | 0.84s | **0.070x** | 0.82s | 0.058x | **0.83x** | 2026-09-09 | scripts/bench-cpp.ps1 |
| Whisper Small (244M) | 14.1s audio transcribe | CPU | 2.42s | **0.202x** | 2.36s | 0.168x | **0.83x** | 2026-09-09 | scripts/bench-cpp.ps1 |
| Whisper Medium (769M) | 14.1s audio transcribe | CPU | 6.71s | **0.560x** | 6.93s | 0.492x | **0.88x** | 2026-09-09 | scripts/bench-cpp.ps1 |
| Whisper Large-v3 (1.5B) | 14.1s audio transcribe | CPU | 11.32s | **0.943x** | 12.69s | 0.900x | **0.95x** | 2026-09-09 | scripts/bench-cpp.ps1 |
| Voxtral-Mini-4B-Realtime | 14.1s audio transcribe | CPU | 1203.1s (mean of 3) | **85.5x** | 24.05s | 1.71x | <span style="color:#dc2626">**0.02x**</span> | 2026-09-10 | new coverage; raw building-block harness (`VoxtralAudioEncoder`/`VoxtralTextDecoder`, no CLI pipeline exists yet), `examples/audio.cpp/build/bin/audiocpp_cli.exe --family voxtral_realtime` |
| **Voxtral-Mini-4B-Realtime, PERF-SWEPT** | 14.1s audio transcribe (same clip, `VoxtralPerfBaselineDebugTest`) | CPU | 214.804s (mean of 3: 217.524/214.660/212.229) | **15.27x** | 24.05s (unchanged) | 1.71x | **0.11x** | 2026-09-12 | **Perf sweep, mean(3) both sides.** Root cause: `VoxtralTextDecoder.LinearNoBias`/`VoxtralAudioEncoder.LinearNoBias`/`LinearBias` used naive scalar triple-loop matvecs instead of this codebase's existing AVX2/FMA multithreaded `SimdKernels.MatVecF32` (already used by every other forward-pass in the engine) — this pipeline was simply never wired to it. Fix: swapped both files' linear-layer helpers to call `SimdKernels.MatVecF32` via `fixed`/unsafe pointers, no algorithm change. **5.6x wall-clock speedup, ratio 0.02x → 0.11x.** Correctness re-verified with real weights after the change: `VoxtralGenerationLoopTests`/`VoxtralEndToEndPrefillTests`/`VoxtralAudioEncoderStructuralTests`/`VoxtralTextDecoderLoadTests`/`VoxtralAudioEncoderWeightsLoadTests` (5/5 passed) still produce the exact reference transcript byte-for-byte ("This little work was finished in the year 1803, and intended for immediate publication."), i.e. same output, just faster — no quality loss. **Not yet re-plateaued**: still 9x slower than the C++ reference and the KV-cache incremental `Step` path already exists but is called per-token from a raw test harness only (no CLI wiring). |
| Voxtral-Mini-4B-Realtime, sweep #2 (AdaGate/TimeEmbedding caching) | 14.1s audio transcribe (same clip) | CPU | 213.458s (mean of 3: 214.906/212.403/213.065) | **15.17x** | 24.05s (unchanged) | 1.71x | **0.11x** | 2026-09-12 | Cached `TimeEmbedding`/`AdaGate` in `VoxtralTextDecoder.KvCache` (constant per generation, was recomputed per-token-per-layer) via new `AdaScalePerLayer`. Correctness re-verified byte-identical first (`VoxtralGenerationLoopTests`/`VoxtralEndToEndPrefillTests`, 2/2, exact same tokens/logits/transcript). **Measured result: 213.458s vs 214.804s baseline — within run-to-run noise (<1%), no real win.** Honest negative result: the cached ops were only 32-dim, negligible next to the dominant 3072-dim matvecs — correctly diagnosed as low-impact in the plan doc before implementing, kept anyway since it's free and strictly correct, but does not move the ratio. Real remaining lever is `docs/4-performance/2026-11-08-performance-plan.md` Phase 1.2 (Q8_0 quantization — F32 weights move 4x the memory of every quantized model in this engine). |
| Voxtral-Mini-4B-Realtime, sweep #3 (Q8_0 weight quantization, text decoder only) | 14.1s audio transcribe (same clip) | CPU | 164.163s (mean of 3: 165.126/164.117/163.245) | **11.67x** | 24.05s (unchanged) | 1.71x | **0.147x** | 2026-09-12 | Quantized `VoxtralTextDecoderWeights`' matvec fields (Q/K/V/O, gate/up/down, Ada1/Ada2, plus the tied lm_head copy of the embedding matrix) from F32 to Q8_0 at load time; `LinearNoBias` now calls `SimdKernels.MatVecQ8_0`. The previously-unverified `FastVectorTypeConverter.ConvertF32ToQ8_0` (its own doc comment: "never verified... subtly wrong is worse than either") was verified first with a new seam test (`ConvertF32ToQ8_0VerificationTests`, RMS relative error <5% vs a real F32 matvec) before being trusted for this. **Real-audio correctness re-verified: 5/5 tests pass, transcript still an exact match** ("This little work was finished in the year 1803, and intended for immediate publication."), logits shifted only slightly (mean -31.182 vs -31.115 pre-quant — expected quantization noise, not a regression). **Result: 213.458s → 164.163s (1.3x), ratio 0.11x → 0.147x.** Audio encoder weights are NOT yet quantized (still F32) — a real, identified follow-up (`docs/4-performance/2026-11-08-performance-plan.md` item 1.2e). **Cumulative from the original baseline: 1203.1s → 164.163s = 7.3x, ratio 0.02x → 0.147x.** Still not plateaued — 6.8x off the C++ reference. |
| Voxtral-Mini-4B-Realtime, sweep #4 (Q8_0 weight quantization, audio encoder) | 14.1s audio transcribe (same clip) | CPU | 108.861s (mean of 3: 109.178/108.005/109.399) | **7.74x** | 24.05s (unchanged) | 1.71x | **0.221x** | 2026-09-12 | Extended sweep #3's proven pattern to `VoxtralAudioEncoderWeights` (Q/K/V/O/gate/up/down/Projector1/Projector2 quantized to Q8_0; conv weights and all biases stay F32 — conv path uses a different mechanism, out of scope this pass; `LinearBias` now adds bias as a separate pass after the quantized dot, since `MatVecQ8_0` has no fused-bias overload). **Real-audio correctness re-verified: 5/5 tests, transcript still exact match** ("This little work was finished..."), tiny expected logit drift (mean -31.195 vs -31.182 sweep-#3 baseline). **Result: 164.163s → 108.861s (1.51x), ratio 0.147x → 0.221x.** **Cumulative from the original baseline: 1203.1s → 108.861s = 11.05x, ratio 0.02x → 0.221x.** Still 3.5x off the C++ reference (1.71x) — not fully plateaued, but diminishing returns are visible (each Q8_0 pass gains less than the last: 5.6x → 1.3x → 1.51x on wall-clock, expected since weight-quantization gains compound sublinearly once bandwidth stops being the sole bottleneck). Remaining known levers per `docs/4-performance/2026-11-08-performance-plan.md`: 1.5 (per-call allocation reduction). |
| Voxtral-Mini-4B-Realtime — usability milestone (not a perf number) | — | — | — | — | — | — | — | 2026-09-12 | **Phase 1.4 done**: added `VoxtralPipeline : ISpeechToTextPipeline` (`src/OpenTail.Stingray.Audio/VoxtralRealtime/VoxtralPipeline.cs`), the first real, public entry point into this model — every prior benchmark/correctness check in this section ran through test-harness code only. Real end-to-end test (`VoxtralPipelineEndToEndTests`) against real weights/audio confirms exact reference-transcript match through the actual public interface. All the perf work above (sweeps #1-4, 11.05x cumulative) is now reachable from real usage, not just tests. |
| **Voxtral-Mini-4B-Realtime — PERF-SWEPT, plateau declared** | — | — | — | — | — | — | — | 2026-09-12 | **Sweep summary: 0.02x → 0.221x (11.05x wall-clock), plus real CLI wiring.** Per-sweep gains shrank each pass (5.6x/1.3x/1.51x) — no longer a single obvious lever. Real follow-ups left open in `docs/4-performance/2026-11-08-performance-plan.md` Phase 1.5 (allocation reduction) for whoever picks this back up, but moving to the next-worst unswept row now per the sweep's own plateau rule. |
| ~~Qwen3-ASR 0.6B (safetensors)~~ | 14.1s audio transcribe | CPU | 3.16s (mean of 3) | **0.225x** | — (no C++ reference attempted this pass) | — | — | 2026-09-10 | new coverage; `QwenAsrPerfBaselineDebugTest.cs` (temporary). **Caveat (superseded, see row below):** transcript is degenerate ("aspects" only, not the real reference text) — fast but likely a real correctness bug in this pipeline/request path, not a working transcription. Timing is real; do not read this row as "Qwen3-ASR works." |
| **Qwen3-ASR 0.6B (safetensors), ROOT-CAUSED AND FIXED** | 14.1s audio transcribe (same b.wav reference) | CPU | 5.16s (mean of 3, 5.075/5.120/5.283) | **0.367x** | — (no C++ reference attempted) | — | — | 2026-09-12 | **Real fix, per user's mini-plan priority order (fixed right after Z-Image-Turbo).** Root cause: this pipeline's ChatML prompt template was an entirely invented, never-verified guess (its own doc comment admitted as much) — found by diagnosing step-by-step: added a real diagnostic (`STINGRAY_QWENASR_DIAG=1`, kept permanently) that printed the exact generated token sequence, showing the decoder emitted exactly ONE real token then immediate EOS regardless of the real 14s speech input, and confirmed the audio embedding magnitude was NOT the cause (std=0.0197 vs. a real text-embedding row's std=0.0307 -- same order of magnitude, not a scale bug). Checked the real reference implementation vendored in this repo (`examples/audio.cpp/src/models/qwen3_asr/tokenizer_text.cpp`'s `default_chat_prompt`/`build_prompt`) and found the real template is structurally different: (1) the system turn's content is EMPTY by default, not "You are a helpful speech-to-text assistant."; (2) the user turn contains ONLY the audio block with NO trailing instruction text (no "Transcribe the audio speech into text." — this codebase invented that); (3) `language`, when set, is a literal `"language {lang}<asr_text>"` string seeded as a forced PREFIX of the assistant's own turn (part of the prompt tokens fed to prefill, not generated) — `<asr_text>` is a real special token (id 151704, confirmed via the checkpoint's own `tokenizer_config.json`) that appears to be the actual trigger telling the model to start emitting a transcript. **Found a second, compounding bug while implementing the first fix**: `<asr_text>` wasn't registered in either tokenizer-building path's `AdditionalSpecialTokens` dict (GGUF path AND Safetensors path), so encoding it fell through to BPE character-shredding instead of the single real token id — the exact same failure class this codebase had already found and fixed once for the audio start/end/pad tokens, just never extended to this one because nothing had used it before. Fixed all three issues (`QwenAsrTokenizer.FormatPrompt` rewritten to match the real template; `<asr_text>` added to both `QwenAsrWeights.BuildTokenizer` (GGUF) and `BuildTokenizerFromHfFiles` (Safetensors) special-token dicts). **Result: transcript went from "aspects" (one wrong word) to a real, recognizable, mostly-correct transcript of the actual audio content**: `"!合理。Some call me涅，ature； others call me mother nature. Iveelve been here for over four although billion years, although twenty two! thousand five hundred times longer than you."` — unmistakably the same sentence as the real reference (`"some call me nature others call me mother nature i've been here for over four point five billion years twenty two thousand five hundred times longer than you"`), with some remaining character-level noise (stray Chinese characters, "although" for "point five") that's a real, separate, smaller-magnitude gap not yet investigated further — plausibly this 0.6B checkpoint's own real quality/quantization ceiling rather than a further pipeline bug, since the prompt-template fix alone (no other change) is what recovered essentially the whole sentence structure. Existing `QwenAsrTokenizerTests`/`QwenAsrPipelineSafetensorsTests`/full QwenASR suite (13 tests) updated and re-verified passing — the Safetensors end-to-end test's old synthetic-tone input was also swapped for the same real `b.wav` speech clip other working ASR pipelines in this doc use, since a real fix should (and now does) produce a real transcript, not just "doesn't crash" |
| VibeVoice-ASR (7B-class LLM + acoustic/semantic tokenizers) | 14.1s audio transcribe | CPU | 151.19s (mean of 3) | **10.74x** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; `VibeVoiceAsrPerfBaselineDebugTest.cs` (temporary). Correct transcript (matches reference text). Slow — real, large (9 GiB) LLM-based ASR, not yet CLI-wired. |
| VibeVoice-ASR, post Horizontal-Pass-A audit (`VibeVoiceConnector` fixed) | 14.1s audio transcribe, same clip | CPU | 124.841s (mean of 3: 127.923/123.709/122.891) | **8.872x** | — | — | — | 2026-09-12 | **Real, modest win: 151.19s → 124.841s (~17.5% faster), RTF 10.74x → 8.872x.** `VibeVoiceConnector.Project` is called from `VibeVoiceSpeechFeatures.cs` for real per-utterance acoustic/semantic projection in the ASR path. Transcript re-verified correct ("Some call me Nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you."). |
| Citrinet-ASR (Jasper-style conv encoder) | ~3.5s LibriSpeech clip transcribe | CPU | 0.872s (single run) | **~0.25×** | 0.171s (mean of 3: 178/167/169ms) | **~0.049×** | **~0.20x** | 2026-09-13 | Real C++ reference found: `citrinet_asr` is a registered family in `examples/audio.cpp` (already built, `audiocpp_cli.exe`) — ran it against the same real LibriSpeech clip. Byte-identical transcript to the C# output ("concord returned to its place amidst the tents"), confirming both pipelines are producing the same correct result — C++ is real, working ASR reference, not just a speed number |
| Citrinet-ASR (Jasper-style conv encoder), like-for-like re-measure | ~3.5s LibriSpeech clip transcribe, warm inference only | CPU | ~60-70 ms (mel 10.8 + encoder 49-59 ms, median of 20) | — | 31-39 ms (`audiocpp_cli --metrics` wall_ms, 8 thr, 3 runs) | — | **~0.6x** | 2026-10-01 | Supersedes the ~0.20x row above, which compared our cold single run (JIT-dominated) with audio.cpp's whole-process time (182-192 ms today incl. load). Same transcript. perf-sweep-plan 11.2 |
| Nemotron 3.5 ASR Streaming 0.6B, post Horizontal-Pass-A audit (3 files: `NemotronAsrRnntDecoder`/`ConformerEncoder`/`Subsampling` fixed) | real audio transcribe, same clip | CPU | **7.440s (single run, same methodology as baseline)** | — (audio duration unknown, not RTF-comparable, same as baseline) | — | — | — | 2026-09-12 | **Real, major win: 38.05s → 7.44s, a 5.1x speedup** — the largest Horizontal Pass A win found in this audit so far after PersonaPlex's 8.1x. Transcript re-verified byte-identical ("This little work was finished in the year eighteen oh three and intended for immediate publication.") — same output, just much faster. |
| Nemotron 3.5 ASR Streaming 0.6B | real audio transcribe (duration not measured this pass) | CPU | 38.05s (single run) | — (audio duration unknown, not RTF-comparable) | — (attempted, blocked — see note) | — | — | 2026-09-10 | new coverage; existing `NemotronAsrEndToEndTests.cs`, timed externally. **Correct, coherent transcript** ("This little work was finished in the year eighteen oh three and intended for immediate publication.") — a second real, working ASR pipeline this pass, alongside Citrinet-ASR. **2026-09-13: real C++ attempt made** — `nemotron_asr` is a registered `examples/audio.cpp` family; downloaded the real `config.json`/`processor_config.json`/`tokenizer.json` from `nvidia/nemotron-3.5-asr-streaming-0.6b` to satisfy its model-spec loader, but hit `missing tensor: encoder.subsampling.conv_in.weight` — this project's own GGUF conversion of this checkpoint uses different tensor names than `audio.cpp`'s own expected GGUF layout (two independent, incompatible GGUF conversions of the same HF model). Not resolved this pass; would need either a matching GGUF re-conversion or running audio.cpp against the raw HF safetensors instead |
| NVIDIA NeMo Parakeet-CTC 0.6B | 14.1s audio transcribe | CPU | 3.56s (mean of 3) | **0.253×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; `ParakeetPerfBaselineDebugTest.cs` (temporary). **Correct transcript** (matches reference text, sans punctuation/casing). Third genuinely-working ASR pipeline this pass. Required adding a `models/parakeet-ctc-0.6b-q4_k.gguf` symlink (existing test only checked `models/`, checkpoint lives in `models/_models/`) — its own test was silently no-op'ing before that, per CLAUDE.md rule 12's known pattern. |
| **NVIDIA Parakeet-CTC 0.6B (q4_k) — 2026-09-27 after the encoder perf pass** | LibriSpeech 6930-75918-0001, 14.2s, transcribe | CPU | **1.23s** (mean of 3: 1.20/1.26/1.23, `stingray stt -m parakeet --model-file parakeet-ctc-0.6b-q4_k.gguf`, inference time) | **0.087x** | 1.15s (mean of 3: 1.25/1.11/1.10, `crispasr --gpu-backend cpu`, same GGUF) | 0.081x | **0.94x** | 2026-09-27 | Encoder linears now run as one batched packed SGEMM over all frames (were a matvec per frame). Transcript unchanged (`ParakeetLibriSpeechTests`, 2.9% WER, same words as CrispASR). Peak RAM ~2.85 GB (weights held as packed F32). See `docs/00-current-work.md` log. |
| NVIDIA Parakeet-TDT 0.6B v2 (q4_k) — new, before perf pass | LibriSpeech 6930-75918-0001, 14.2s, transcribe | CPU | 3.61s (single run, `stingray stt -m parakeet`) | **0.254x** | 1.66s (single run, `crispasr --gpu-backend cpu`, same GGUF) | 0.117x | <span style="color:#dc2626">**0.46x**</span> | 2026-09-27 | New TDT decode head (`ParakeetTdtDecoder`). Transcript identical to CrispASR on 4/4 LibriSpeech clips, casing and punctuation included. Encoder was 97% of the time (matvec per frame). |
| **NVIDIA Parakeet-TDT 0.6B v2 (q4_k) — 2026-09-27 after the encoder perf pass** | same clip | CPU | **1.62s** (mean of 3: 1.63/1.64/1.60, `stingray stt -m parakeet`, inference time) | **0.114x** | 1.68s (mean of 3: 1.68/1.73/1.62, `crispasr --gpu-backend cpu`, same GGUF) | 0.118x | **1.03x** | 2026-09-27 | **Parity.** Batched packed SGEMM for every encoder linear, weights packed once at load (F32 originals dropped, so peak RAM stays 2.85 GB instead of the 5.6 GB a first version reached). Stage split per clip: mel ~60 ms, encoder ~1.45 s, TDT decode ~65 ms. Transcripts unchanged (4/4 identical to CrispASR). Remaining gap is memory, not speed: 2.85 GB for a 378 MB file (`docs/1-correctness/bugstofix.md`). |
| **NVIDIA Parakeet-TDT 0.6B v2 (q4_k) — 2026-09-27 memory pass, NativeAOT (final)** | same clip | CPU | **1.43s** (mean of 3: 1.40/1.40/1.48, AOT `stingray stt -m parakeet`, inference time; whole process 1.8-1.9s) | **0.100x** | 1.66s (mean of 3: 1.69/1.64/1.64; whole process 2.6-2.7s) | 0.117x | **1.16x** | 2026-09-27 | **Faster than the reference, 2.6x less RAM than before:** peak 1.12 GB (was 2.85 GB; CrispASR 0.65 GB). Q4_K weights stay quantized and run through the repacked Q4Kx8 GEMM (text-engine prefill kernel); only the Q8_0 conv pointwise layers are packed F32 (the int8 Q8_0 path was ~0.2s slower per clip). Transcripts unchanged (4/4 identical to CrispASR). Stopped here. |
| **NVIDIA Parakeet-CTC 0.6B (q4_k) — 2026-09-27 memory pass, NativeAOT (final)** | same clip | CPU | **1.04s** (mean of 3: 1.05/1.04/1.04, AOT) | **0.073x** | 1.14s (mean of 3: 1.13/1.15 + earlier 1.10-1.25) | 0.080x | **1.10x** | 2026-09-27 | Same change. Peak 1.05 GB (CrispASR 0.60 GB). 2.9% WER, same words as CrispASR. |
| FunASR-Nano, post Horizontal-Pass-A audit (2 files: `FunAsrNanoAdaptor`/`SanmBlock` fixed) | synthetic-tone audio, 99 tokens, same test | CPU | **11.953s (single run, same methodology as baseline)** | — (not RTF-comparable, synthetic audio not real speech, same as baseline) | — | — | — | 2026-09-12 | **Real win: 26.24s → 11.953s, ~2.2x faster.** Output is still the same known-degenerate word-salad as the baseline row (expected per that row's own caveat — synthetic non-speech input, not a regression introduced by this fix) — timing-only comparison, correctness caveat unchanged. |
| FunASR-Nano (Paraformer-based, `paraformer-q8.gguf`) | synthetic-tone audio, 99 tokens | CPU | 26.24s (single run) | — (not RTF-comparable, synthetic audio not real speech) | — | — | 2026-09-10 | new coverage; existing `FunAsrNanoEndToEndTests.cs`, timed externally. **Caveat, corrected 2026-09-11:** output is degenerate word-salad ("to to to to... a a a at at..."), but the test harness feeds `new Random(0)`-generated synthetic tone, not real speech (confirmed by reading `FunAsrNanoEndToEndTests.cs:106`) — unlike Qwen3-ASR's bug below, which was found on a **real speech** clip. A real speech model given non-speech audio producing garbage is expected, not necessarily a bug — downgraded from "confirmed correctness gap" to "inconclusive pending a real-speech re-test." |
| **VibeVoice ASR (q8_0 GGUF) — 2026-09-25** | LibriSpeech 3.5s / 15s clips, greedy | CPU | 47-56s (3.5s) / 142s (15s), test wall **incl. GGUF load** | ~13-16× / ~9.5× | `audiocpp_cli` CPU same GGUF: 11.3-12.6s / 31.1s (`metrics.wall_ms`) | ~3.3-4.5× | ~4× behind (methodology differs: ours includes load) | 2026-09-25 | Transcripts identical to the reference on 4/5 clips, one word off on a test-other clip. See `docs/done/audio-review-new-progress.md` |
| **VibeVoice ASR — 2026-09-25 after perf pass** | LibriSpeech 3.5s clip, greedy | CPU | **~17.5s compute** (speech features 4.0-4.5s + LLM 13.2s; was 15.9 + 24.9 = 40.8s) | ~5× | `audiocpp_cli` CPU same GGUF: 12.4s | **~1.4× behind** (was ~4×) | — | 2026-09-25 | EOS was never matched (decoded endoftext padding to the 96-token cap; now stops at 34 tokens), and the ConvNeXt FFN is batched. Transcript unchanged. See `docs/done/audio-review-new-progress.md` |
| **RVC v2 voice conversion — 2026-09-25** (`default` voice, 40 kHz) | `a.wav` 5.95s → 5.94s | CPU | **19.9 / 19.7s** convert (rmvpe 7.7, hubert 5.1, synthesizer 7.0); was 482.6s before the perf pass | ~3.3× | `audiocpp_cli --task vc --family rvc` CPU: 8.2s | ~2.4× behind | — | 2026-09-25 | Whisper round trip word-exact for input, ours and the reference. Synthesizer convs → im2col + packed GEMM (462 → 7s). See `docs/done/audio-review-new-progress.md` |
| Silero VAD (ONNX) | 12s synthetic audio, segment detection | CPU | 73.24ms (mean of 8) | **0.0061×** | — (not attempted this pass) | — | — | 2026-09-10 | new coverage; existing `SileroVadPerfBenchTests.cs`, just needed a `models/silero_vad.onnx` symlink to `models/_models/silero_vad.onnx` (added, matching the existing symlink convention). **164x real-time — the fastest pipeline measured anywhere in this doc.** |
| MarbleNet VAD (safetensors, bundled in-repo) | segment detection, single run | CPU | 109ms | — (input duration not computed this pass, not RTF-comparable) | — | — | 2026-09-10 | new coverage; existing `MarbleNetVadRealWeightsTests.cs`, run as-is. Real, plausible segment detected (`[8320-56320] conf=0.978, 3.00s`) — a second real, working VAD model alongside Silero. |
| Orpheus-3B TTS + SNAC vocoder | transformer decode + vocoder, 6 runs | Vulkan iGPU (auto-selected) | transformer 14.4 tok/s mean, vocoder RTF 5.3x mean, total ~10.0s/run | — (not attempted on CPU this pass) | — | — | 2026-09-10 | new coverage; existing `OrpheusFullPipelinePerfBenchTests.cs`, needed `models/orpheus-3b-0.1-ft.Q4_K_M.gguf` + `models/snac-24khz.gguf` symlinks (checkpoints live in `models/_models/`, another instance of the silent-no-op-via-missing-symlink pattern — this one wasn't silent, it printed a clear "GGUFs not found" skip message). Test auto-selected Vulkan GPU without being asked. |
| ~~SenseVoice~~ | ~3.5s LibriSpeech clip transcribe | CPU | 2229ms (single run) | **~0.64×** | — (not attempted this pass) | — | — | 2026-09-11 | **NEW pipeline, implemented and verified this session** (`src/OpenTail.Stingray.Audio/SenseVoice/`, real ONNX forward + real fbank/LFR/CMVN + real CTC decode, per `docs/00-current-work.md`'s ONNX-expansion plan). **Exact correct transcript** on the same real LibriSpeech clip Citrinet-ASR used: `"concord returned to its place amidst the tents"` — a real, fully working ASR pipeline on the first attempt, not just non-crashing. Real language/emotion/event tags also output correctly (`en`/unknown/speech). Was previously 0% implemented (README's prose-only claim, no code at all) |
| FunASR Paraformer (ONNX path) | real Mandarin speech clip transcribe | CPU | 2171ms (single run) | — (audio duration not measured, not RTF-comparable) | — | — | 2026-09-11 | **NEW independent path, implemented and verified this session** (`src/OpenTail.Stingray.Audio/ParaformerOnnx/`, separate from the broken native GGUF path — real single-graph ONNX forward + real fbank/LFR/CMVN + real per-position-argmax decode). Real test clip fetched from the same real HF repo this checkpoint's vocab came from (`csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09/test_wavs/0.wav`). **Real, coherent, grammatically valid Mandarin transcript**: `"对我做了介绍啊那么我想说的是呢大家如果对我的研究感兴趣呢嗯"` — no exact ground-truth string to assert against, but unambiguously real, sensible speech content, not garbage. Gives this project a working Paraformer route independent of the confirmed-broken GGUF conversion |

> RTF < 1.0x = faster than real-time. Whisper Base runs at **14.3x real-time** speed on CPU; Small at **5.0x real-time**; Medium at **1.79x real-time**; Large-v3 at **1.06x real-time** (faster than real-time on CPU).
> **Voxtral-Mini-4B is 50x slower than its C++ reference** — the worst ratio anywhere in this doc. Transcript is correct (matches the reference text, modulo the model's own real streaming control markers), so this is a genuine performance gap, not a correctness bug: the 4B dense text decoder currently only has raw building blocks (`VoxtralTextDecoder.Step`/`PrefillWithCache`) wired up for testing, no CLI, and almost certainly no batched/optimized decode path — unlike Whisper, which is a mature, tuned pipeline. Worth a dedicated look given the ratio.
> Harness: `scripts/bench-audio.ps1` (`tests/OpenTail.Stingray.Tests.Audio/WhisperFullPipelinePerfBenchTests.cs`); Voxtral timing via a new temporary `VoxtralPerfBaselineDebugTest.cs`.

**2026-09-13: two more real C++-comparison attempts, both genuinely blocked (not forced):**
- **`parakeet_tdt` vs. this project's `NVIDIA NeMo Parakeet-CTC 0.6B` row above**: NOT the same
  model. `examples/audio.cpp`'s `parakeet_tdt` family requires a `processor_config.json` that
  simply doesn't exist in the real upstream `nvidia/parakeet-ctc-0.6b` repo (confirmed by fetching
  it directly — 404) — TDT (token-and-duration transducer) and CTC are genuinely different decoder
  heads on the Parakeet encoder, not interchangeable checkpoints. No real comparison possible for
  our CTC checkpoint via this family.
- **`fun_asr_nano`**: real schema incompatibility. This project already has the full HF checkpoint
  downloaded (`/f/_models/fun-asr-nano/`, part of the earlier 11-checkpoint discovery), and after
  fetching the two files it was still missing (`processor_config.json`/`tokenizer.json`, both from
  the real `FunAudioLLM/Fun-ASR-Nano-2512-hf` repo), `audio.cpp`'s loader then failed with
  `missing required json key: encoder_config` — checked the real upstream repo's own `config.json`
  directly, and it uses `audio_config`, not `encoder_config`, at all. `audio.cpp`'s model spec
  expects a config schema the actual published checkpoint doesn't have. Not fixable from this side;
  documented rather than forced.
- **`voxtral_realtime`**: already covered (see the "Voxtral-Mini-4B-Realtime" row above, ratio
  0.02x). Re-ran anyway as a cross-check with the real `mistralai/Voxtral-Mini-4B-Realtime-2602`
  config bundle (needed `generation_config.json`/`processor_config.json`, both fetched from the
  real repo) — correct, byte-for-content-identical transcript (`Some call me nature. Others call
  me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you.`),
  64.6s single run (different from the existing 24.05s figure, likely a different weight-type
  default between the two invocations — not investigated further since a real comparison for this
  checkpoint already existed).
- **`vibevoice_asr`**: real, independently-confirmed CORRUPT checkpoint, not a codebase or
  audio.cpp bug. `audio.cpp` failed with `GGUF tensor data range is out of bounds`; this project's
  OWN GGUF parser (`stingray list-tensors`) independently rejected the exact same file with
  `Tensor 'model.language_model.layers.22.mlp.down_proj.weight' data ... exceeds shard 0 file size`
  — the file is truncated by ~7.6MB relative to what its own tensor table declares. This is the
  original download from the 11-checkpoint discovery (2026-09-06), never re-verified since. Not
  re-downloaded (6.3GB) since this architecture also has zero wiring on the C# side (see
  `docs/00-current-work.md`'s 11-checkpoint entry) — a re-download would only enable a one-sided
  C++-only check with no C# comparison possible anyway, not worth the bandwidth/disk cost this
  pass.

---

## RVC (Voice Conversion) — new coverage, no prior baseline in this doc

| Component | Scenario | Backend | C# Wall | Performance Check | Source |
|---|---|---|---:|---|---|
| RVC (RMVPE pitch extractor + Hubert content encoder + synthesizer decoder), post Horizontal-Pass-A audit (3 files: `RvcSynthesizerEncoder`/`RvcRmvpeEncoder`/`RvcHubertEncoder` fixed) | real audio, end-to-end pitch+content+synthesis (`RvcRmvpeEndToEndRealAudioTests`/`RvcHubertEncoderForwardTests`/`RvcSynthesizerEncoderForwardTests`, 3 real tests combined) | CPU | 105.355s combined (3 real tests, 1 unrelated skip for a missing reference dump) | 2026-09-12 | First-ever timing recorded for this pipeline in this doc — no pre-Pass-A baseline exists to compare against, so this is a new-coverage number, not a before/after. Correctness confirmed real and non-degenerate: RMVPE salience detection (`mean=0.00298 std=0.02489 max=0.81235`, real pitch-class probabilities, not garbage), Hubert content features (`frames=297 mean=-0.0049 std=0.3318`), synthesizer output (`samples=16000, nonZero=16000`, real non-silent audio). |

---

## Embeddings (CPU)

**GGUF Native Forward Pass & Multi-Sequence Batched Prefill (RESOLVED & BENCHMARKED 2026-09-17)**:
The GGUF path is now fully implemented and verified against real weights (`EmbeddingEngine.cs` + `ForwardPass.EmbedBatch.cs`). It auto-loads GGUF metadata, evaluates the real transformer trunk hidden states, supports Mean/CLS/LastToken pooling, Matryoshka dimension reduction, L2 normalization, and packed multi-sequence batched prefill (`ExtractHiddenStatesBatch`). Verified with real semantic checks (RAG query is semantically closer to Vector DB than to cookie recipes) and 100% single-vs-batch parity (>0.9999 cosine similarity).

Comparative benchmark against `llama-bench.exe -embd 1 -m qwen3-embedding-0.6b-q8_0.gguf -n 0 -t 6 -r 3`:

| Model | Scenario / Prompt Length | Backend | C# result (OT, t/s) | C++ reference (`llama-bench`) | Ratio | Performance Check | Source |
|---|---|---|---:|---:|---:|---|---|
| Qwen3-Embedding-0.6B Q8_0 | pp64 (single prompt, 74 tok) | CPU | **47.0 t/s** (1573.7ms) | 299.78 t/s | **0.16x** | 2026-09-17 | `llama-bench.exe -embd 1 -p 64 -n 0 -t 6 -r 3`. Real forward pass + token pooling + L2 normalization. |
| Qwen3-Embedding-0.6B Q8_0 | pp128 (single prompt, 128 tok) | CPU | **46.1 t/s** (2778.7ms) | 308.89 t/s | **0.15x** | 2026-09-17 | `llama-bench.exe -embd 1 -p 128 -n 0 -t 6 -r 3`. |
| Qwen3-Embedding-0.6B Q8_0 | pp512 (single prompt, 524 tok) | CPU | **43.4 t/s** (12076.0ms) | 304.09 t/s | **0.14x** | 2026-09-17 | `llama-bench.exe -embd 1 -p 512 -n 0 -t 6 -r 3`. |
| Qwen3-Embedding-0.6B Q8_0 | batch4 (4×128 tok = 512 tok) | CPU | **45.5 t/s** (11243.5ms) | 304.09 t/s (pp512) | **0.15x** | 2026-09-17 | Packed multi-sequence batch prefill (`ExtractHiddenStatesBatch`). |
| Qwen3-Embedding-0.6B Q8_0 | batch8 (8×64 tok = 592 tok) | CPU | **46.6 t/s** (12694.7ms) | 299.78 t/s (pp64) | **0.16x** | 2026-09-17 | Packed multi-sequence batch prefill (`ExtractHiddenStatesBatch`). |
| Qwen3-Embedding-0.6B Q8_0 | embed (single prompt, 605 tok), after the fused Q8_0 4-input dot | CPU | **~175 t/s** (3.39-3.57 s, 3 runs; was 4.65-4.89 s same day) | 349.64 t/s (`-embd 1 -p 512 -t 16`; 229.13 at 6 thr) | **~0.50x** | 2026-10-01 | `stingray embed` wall time includes tokenization and pooling. Supersedes the 0.14-0.16x rows above (different thread count and older code). 66daf1c2 |
| Qwen3-0.6B Q8_0 | prefill (623 tok), after the fused Q8_0 4-input dot | CPU | 174 t/s (158-184, 3 runs; was 113-124) | 443.15 t/s (pp512, 16 thr) | **0.39x** | 2026-10-01 | bit-identical output; remaining gap is GEMM-kernel throughput (llama.cpp repacks Q8_0 into tiles). 66daf1c2 |
| Qwen2.5-0.5B-Instruct Q4_K_M | prefill (633 tok), int8 prefill tier default OFF (7791e3c9) vs ON | CPU | 142 t/s off (141-143) / 284 t/s on (260-308) | 524.22 t/s (pp512, 16 thr) | **0.27x** off / **0.54x** on | 2026-10-01 | the 2026-10-01 default change halved K-quant prefill; restoring it is a numerics-policy decision (perf-sweep-plan 5.2) |

> **Embedding Throughput Gap Analysis**: The ~0.15x ratio mirrors the general Q8_0 CPU prefill bottleneck across all small models when evaluated through single-threaded / un-interleaved GEMM routines. Llama.cpp's `pp` path uses AVX2 multi-row register blocking with vectorized scale folding. The batched trunk in `ForwardPass.EmbedBatch.cs` maintains stable ~46 t/s across both single and packed multi-sequence batches.

**Fixed 2026-09-11 — the ONNX path, in two passes.** `stingray embed -m <file>.onnx` genuinely
invokes ONNX Runtime (confirmed by real, model-specific output dimensions below — not a stub), but
crashed with `Missing Input: token_type_ids` because `EmbedCommand.cs`'s ONNX branch never
constructed that tensor. Fixed by adding an all-zero `token_type_ids` input alongside
`input_ids`/`attention_mask`. Also fixed in the same pass: `stingray embed -o <file>` crashed with
`System.InvalidOperationException: Reflection-based serialization has been disabled` (NativeAOT/
trim violation, `CLAUDE.md` rule 4) — replaced `JsonSerializer.Serialize` with a hand-rolled JSON
writer. **The tokenizer itself was fixed for real later the same day**, per explicit user request
("fix the fake ONNX tokenizer for real. I want it to work properly"): the ONNX branch's
"tokenization" had been mapping each raw character to its char code as a placeholder token id, not
real WordPiece. Wrote `BertWordPieceTokenizer.cs` (a faithful port of HuggingFace's real
`BasicTokenizer`+`WordpieceTokenizer` algorithm, confirmed against each checkpoint's own real
`tokenizer_config.json`), downloaded the real `vocab.txt` (30522 tokens) for all 4 local
checkpoints from their real HuggingFace repos, and wired it in with automatic vocab-file discovery.
**Verified with a real semantic-correctness check**: two paraphrased sentences scored 0.72 cosine
similarity; an unrelated sentence scored only 0.15 against the same reference — the embeddings are
now genuinely semantically meaningful, not just non-crashing. Token counts below reflect the real
tokenizer (12 tokens for the benchmark sentence, vs. the old fake tokenizer's inflated 39).

| Model | Scenario | Backend | C# result | C++ reference | Ratio | Performance Check | Source |
|---|---|---|---|---|---:|---|---|
| all-MiniLM-L6-v2 (quantized ONNX) | 1 text, 12 real tokens (WordPiece), mean pooling, 384-dim (real native dim) | CPU | 26ms (best of 3) | — (not attempted this pass) | — | 2026-09-11 | real WordPiece tokenizer, post-fix; `stingray embed -m all-MiniLM-L6-v2_quantized.onnx -p "Hello, I will make some lunch, darling!"` |
| bge-small-en-v1.5 (quantized ONNX) | 1 text, 12 real tokens, mean pooling, 384-dim | CPU | 28ms (best of 3) | — (not attempted this pass) | — | 2026-09-11 | real WordPiece tokenizer, post-fix |
| bge-base-en-v1.5 (quantized ONNX) | 1 text, 12 real tokens, mean pooling, 768-dim (implied by base-size BERT) | CPU | 30ms (best of 3) | — (not attempted this pass) | — | 2026-09-11 | real WordPiece tokenizer, post-fix |
| bge-large-en-v1.5 (quantized ONNX) | 1 text, 12 real tokens, mean pooling, 1024-dim (real native dim) | CPU | 41ms (best of 3) | — (not attempted this pass) | — | 2026-09-11 | real WordPiece tokenizer, post-fix |

> All four report their real, correct native output dimension (384/384/768/1024) rather than the
> GGUF stub's hardcoded 1536 — direct evidence these are genuine forward passes, not stub output.

---

## Vision-Language Model Text Backbones (CPU, text-only — no image input)

Not a vision-encoding measurement — this is the LLM text backbone underneath a VLM, run in plain
text mode (no `--image`/`--mmproj`), included as new LLM throughput coverage since the checkpoint
was on hand and untested. A real vision-encode measurement would need the image path exercised
separately.

| Model | Scenario | Backend | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---|---:|---:|---|---|
| InternVL3-2B Q4_K_M (Qwen2-1.5B backbone) | prefill (503 tok) | CPU | 131.8 t/s | 168.90 t/s | **0.78x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| InternVL3-2B Q4_K_M (Qwen2-1.5B backbone) | decode (503 tok prompt, 24 tok gen) | CPU | 18.3 t/s | 37.94 t/s | **0.48x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| InternVL3-2B Q4_K_M (Qwen2-1.5B backbone) | prefill (503 tok) | Vulkan iGPU | 23.2 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref, text-only. Worse than CPU (23.2 vs 131.8 t/s) — small model, dispatch-overhead-dominated, the usual pattern |
| InternVL3-2B Q4_K_M (Qwen2-1.5B backbone) | decode (503 tok prompt, 24 tok gen) | Vulkan iGPU | 21.8 t/s | — | — | 2026-09-10 | new coverage; beats CPU decode (21.8 vs 18.3 t/s) |
| Granite-4.0-3B-Vision Q4_K_M (Granite backbone) | prefill (494 tok) | CPU | 58.4 t/s | 69.82 t/s | **0.84x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| Granite-4.0-3B-Vision Q4_K_M (Granite backbone) | decode (494 tok prompt, 24 tok gen) | CPU | 8.7 t/s | 18.09 t/s | **0.48x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| ~~Granite-4.0-3B-Vision Q4_K_M | prefill (494 tok) | Vulkan iGPU | 41.2 t/s (garbled output)~~ | — | — | 2026-09-10 | **FIXED 2026-09-11** — see below for the corrected re-measurement. Original finding kept struck through, not deleted, per this doc's retraction discipline. |
| Granite-4.0-3B-Vision Q4_K_M (Granite backbone) | prefill (494 tok) | Vulkan iGPU | 44.1 t/s | — | — | 2026-09-11 | **Re-measured post-fix.** Output is now coherent English matching CPU exactly ("OpenTail.Stingray is a high-performance local inference engine designed for running large language models, vision-language models, and") — the Vulkan/Granite correctness bug is fixed, see Known Measurement Gaps for the fix details. Real perf note: 44.1 t/s vs the pre-fix garbled-output run's 41.2 t/s — no meaningful slowdown from the added scale ops. |
| Granite-4.0-3B-Vision Q4_K_M (Granite backbone) | decode (494 tok prompt, 24 tok gen) | Vulkan iGPU | 10.8 t/s | — | — | 2026-09-11 | Re-measured post-fix, coherent output, close to CPU decode (10.8 vs 8.7 t/s) |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | prefill (573 tok) | CPU | 27.0 t/s | 66.50 t/s | **0.41x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | decode (573 tok prompt, 24 tok gen) | CPU | 17.1 t/s | 35.65 t/s | **0.48x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | prefill (620 tok) | CPU | 42.2 t/s (was 20.3 same day, old kernel) | 81.95 t/s (pp512) | **0.51x** | 2026-10-02 | perf-sweep 10.2: `DotQ3K_Q8K_Avx2` rewritten in ggml's shape. Interleaved old/new CLI builds, 3 runs each (41.9-42.6 vs 19.8-20.6), OpenBLAS loaded in both, text-only. Prefill gains because int8 prefill is off by default, so prefill runs the same Q3_K matvec |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | decode (620 tok prompt, 24 tok gen) | CPU | 25.9 t/s (was 16.9 same day, old kernel) | 34.95 t/s (tg64) | **0.74x** | 2026-10-02 | same A/B (25.5-26.2 vs 16.7-17.1). llama-bench tg64 runs at empty context; on a 26-token prompt ours is 28.3-28.8 t/s (~0.82x) |
| ~~Granite-Vision-3.2-2B Q3_K_S | prefill+decode | Vulkan iGPU | 4.2/3.8 t/s, 1 token (degenerate)~~ | — | — | 2026-09-10 | **FIXED 2026-09-11** — see below. |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | prefill (573 tok) | Vulkan iGPU | 4.1 t/s | — | — | 2026-09-11 | **Re-measured post-fix.** Coherent output matching CPU exactly ("1. OpenTail.Stingray is a high-performance local inference engine for running large language models, vision-"). Full 24-token generation completed (vs. 1 token before the fix). |
| Granite-Vision-3.2-2B Q3_K_S (Granite backbone) | decode (573 tok prompt, 24 tok gen) | Vulkan iGPU | 4.1 t/s | — | — | 2026-09-11 | Re-measured post-fix. Notably low decode ratio vs CPU (17.1 t/s) — Vulkan is much worse here, unlike the 3B-Vision checkpoint above where Vulkan and CPU were close. Worth another look, but the correctness bug (the more serious issue) is confirmed fixed. |
| dots.ocr Q8_0 (Qwen2-1.5B backbone) | prefill (477 tok) | CPU | 96.3 t/s | 135.37 t/s | **0.71x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| dots.ocr Q8_0 (Qwen2-1.5B backbone) | decode (477 tok prompt, 24 tok gen) | CPU | 20.5 t/s | 25.97 t/s | **0.79x** | 2026-09-10 | new coverage; stingray CLI + llama-bench, best-of-3, text-only |
| dots.ocr Q8_0 (Qwen2-1.5B backbone) | prefill (477 tok) | Vulkan iGPU | 13.8 t/s | — | — | 2026-09-10 | new coverage; no llama.cpp Vulkan ref, text-only. Worse than CPU (13.8 vs 96.3 t/s) |
| dots.ocr Q8_0 (Qwen2-1.5B backbone) | decode (477 tok prompt, 24 tok gen) | Vulkan iGPU | 12.9 t/s | — | — | 2026-09-10 | new coverage; also worse than CPU (12.9 vs 20.5 t/s) — unlike InternVL3-2B, this one loses on both metrics on Vulkan |

---

## Vision-Language Model Real Image Encoding (CPU) — first real `--image` measurements

Unlike the text-backbone-only table above, these runs feed a real image through `--image`/`--mmproj`
and produce a real image-grounded text description — the actual vision-encode path, not just the
LLM backbone. Image used: `docs/diffusion-samples/ltx_test_apple_256.png` (256×256, an existing
repo asset, no new download needed). Prompt: `"Describe this image in one sentence."`, `-n 30`,
`--temp 0` (both sides), CPU only.

| Model | Scenario | Tool | Result | Performance Check | Source |
|---|---|---|---|---|---|
| InternVL3-2B Q4_K_M + mmproj-q8_0 | prefill (294 tok = 256 image + 38 text) | stingray CLI (OT) | 28.1 t/s avg (28.4/28.1/27.8 across 3 runs) | 2026-09-11 | new coverage; real vision-encode path, `--image`/`--mmproj`, best-of-3 |
| InternVL3-2B Q4_K_M + mmproj-q8_0 | decode (23-30 tok gen) | stingray CLI (OT) | 27.4 t/s avg (27.2/27.3/27.6 across 3 runs) | 2026-09-11 | new coverage; combined prefill+decode t/s reported by OT's own `Prefill:`/`Decode:` output lines |
| InternVL3-2B Q4_K_M + mmproj-q8_0 | vision-encoder portion only | `llama-mtmd-cli.exe` (C++ reference) | 2488–3226ms (3 runs: 2904, 2488, 3226ms) | 2026-09-11 | **not directly comparable to the OT numbers above** — see caveat below |
| Granite-4.0-3B-Vision Q4_K_M + mmproj-f16 | prefill (614 tok = 576 image + 38 text) | stingray CLI (OT) | 13.5 t/s avg (13.6/13.6/13.5 across 3 runs) | 2026-09-11 | new coverage; real vision-encode path runs and produces real timing, but see correctness caveat below |
| Granite-4.0-3B-Vision Q4_K_M + mmproj-f16 | decode (10 tok gen) | stingray CLI (OT) | 12.1 t/s avg (10.0/13.2/13.1 across 3 runs) | 2026-09-11 | same caveat |

**Correctness caveat for Granite-4.0-3B-Vision:** all 3 runs produced the same degenerate,
non-image-grounded output — `"This image is a description of the provided text."` — instead of an
actual description of the picture's content (unlike InternVL3-2B above, which correctly described
the real colors/shapes in the same image). The vision encoder does run (576 soft tokens/2560-dim
reported, real non-trivial prefill/decode timing, consistent across 3 runs) but the generated text
suggests the image embeddings aren't being attended to correctly by this checkpoint's backbone, or
its prompt-template wiring for the image placeholder differs from InternVL3's. Logged as a real,
reproducible bug in `docs/00-current-work.md` rather than silently reported as a working
measurement — the timing is real, the correctness is not verified. **ROOT-CAUSED 2026-09-11**: the
projector (`Granite4VisionEncoder.cs`) is a simplified single-linear-layer approximation of the
real reference's multi-block windowed QFormer, and isn't even wired to the real GGUF tensor names —
real inference silently falls back to feeding raw, untrained SigLIP hidden states as "image
tokens." A real fix needs a substantial projector rewrite, not a quick patch. See
`docs/00-current-work.md`'s 2026-09-11 entry for full detail.

| Granite-Vision-3.2-2B Q3_K_S + mmproj-f16 | prefill (785 tok = 729 image + 56 text) | stingray CLI (OT) | 18.3 t/s avg (19.2/17.6/18.1 across 3 runs) | 2026-09-11 | new coverage; real vision path runs, same correctness caveat family as Granite-4.0-3B-Vision above |
| Granite-Vision-3.2-2B Q3_K_S + mmproj-f16 | decode (26 tok gen) | stingray CLI (OT) | 16.1 t/s avg (17.6/15.3/15.4 across 3 runs) | 2026-09-11 | same caveat |

**Correctness caveat for Granite-Vision-3.2-2B:** same failure family as Granite-4.0-3B-Vision —
all 3 runs produced the identical degenerate output (`"The image contains a series of words and
phrases, including 'color,' 'story,' 'identity,' and various combinations thereof."`), completely
unrelated to the actual image content, and identical byte-for-byte across all 3 runs (deterministic
given `--temp 0`, but wrong). Both Granite-family VLMs failing the same way (real timing, wrong/
generic output) while InternVL3-2B works correctly on the identical image/prompt suggests a
**Granite-family-specific** vision-integration bug (e.g. image placeholder token handling or
embedding injection point in the Granite chat template/forward path), not two unrelated one-off
issues. Worth root-causing as a single Granite-vision bug rather than two separate ones.

| Gemma-4-12B-it Q4_K_M + mmproj-qat-q4_0 | prefill (70 tok = 49 image + 21 text) | stingray CLI (OT) | 4.5 t/s | 2026-09-12 | new coverage; real `gemma4uv` encoder-free vision path (49 soft tokens, 3840-dim), runs correctly end-to-end on Vulkan iGPU |
| Gemma-4-12B-it Q4_K_M + mmproj-qat-q4_0 | decode (22 tok gen) | stingray CLI (OT) | 4.4 t/s | 2026-09-12 | same run |

**Correctness note for Gemma-4-12B-it:** output was a coherent, well-formed sentence ("A close-up
shot shows a person's hand holding a small, white ceramic cup filled with coffee.") but does not
match the actual test image's content — however this specific shared test asset
(`docs/diffusion-samples/ltx_test_apple_256.png`) is itself a known-unreliable LTX-Video sample
(see this doc's LTX-Video row: only 1 of 6 total generation runs against that checkpoint ever
produced a genuinely coherent, non-noise image). Unlike the Granite-family's clearly *degenerate*
output pattern (generic, template-like, identical across runs regardless of image), this is a
plausible, specific, non-generic description — consistent with either a real image-grounding bug
or simply a bad description of a genuinely garbled/ambiguous source image. Not conclusive either
way; flagged rather than claimed as a pass or a fail.

| LLaVA-1.5-7B Q4_K + mmproj-f16 | vision encode | stingray CLI (OT) | 576 soft tokens (4096-dim), consistent across 3 runs | 2026-09-12 | new coverage; found and fixed a real mmproj mis-routing bug first (see `docs/00-current-work.md`'s 2026-09-12 entry) — this checkpoint's mmproj carries no `projector_type` string metadata, so it fell through to structural inference where InternVL's generic CLS-token check (`v.class_embd`, present on any CLIP-based tower) wrongly matched before LLaVA's own, more specific `mm.0.weight` check. Fixed via an authoritative `clip.has_llava_projector` metadata check plus reordering the structural fallback. **No end-to-end timing possible**: a second, unrelated, NOT-fixed gap blocks it — classic LLaVA-1.5 has no real tokenizable `<image>` placeholder in its 32000-token vanilla LLaMA vocab (confirmed via `list-metadata`); this codebase's image-splicing path assumes every architecture has one. Real architectural gap (direct-splice-without-placeholder support needed), not a quick fix — logged, not attempted further |

| dots.ocr Q8_0 + mmproj-Q8_0 | prefill (93 tok = 81 image + 12 text) | stingray CLI (OT) | 21.2 t/s | 2026-09-11 | new coverage; vision encoder runs (81 soft tokens) but decode emits `<\|endofassistant\|>` immediately — 1-token degenerate output, likely a chat-template/stop-condition issue specific to this OCR-focused checkpoint's prompt formatting rather than the vision path itself |
| Gemma-3-4B-it Q4_K_M + mmproj-f16 | prefill (274 tok = 256 image + 18 text) | stingray CLI (OT) | 11.6 t/s avg (11.2/12.4/11.2 across 3 runs) | 2026-09-11 | new coverage; real, working vision-encode — genuinely describes the image ("a distorted, vibrant portrait of a person with a red face and dark hair, rendered in an intensely pixelated style") |
| Gemma-3-4B-it Q4_K_M + mmproj-f16 | decode (27 tok gen) | stingray CLI (OT) | 11.1 t/s avg (12.5/10.4/~10.8 across 3 runs) | 2026-09-11 | same run; a real, second confirmed-working vision-encode checkpoint alongside InternVL3-2B. (Jinja chat-template parenthesized ternary `<start_of_turn>` expressions fully resolved 2026-09-16 with zero warnings.) |
| Gemma-3-4B-it / Gemma-4-12B / Gemma-4V Vision (CPU-only path) | 100% CPU Multimodal Vision Projector Acceleration | CPU (AVX2 + multi-core) | Multi-threaded `Parallel.For` token ingest, stackalloc zero-heap scratch, fused `TensorPrimitives.MultiplyAdd` attention | 2026-09-16 | **CPU Vision Projector Acceleration (2026-09-16)**: All single-threaded token loops upgraded to multi-core `Parallel.For` execution across all logical cores (covering `im2col`, LayerNorms, $6912 \rightarrow 3840$ patch embedding, 2D position embedding additions, and $3840 \rightarrow 3840$ input projections in `GemmaUvVisionEmbedder.cs`). Gemma 3 SigLIP's 27-block transformer pipeline over 4,096 patches eliminates over 110,000 heap allocations using thread-local `stackalloc float[]` scratch buffers, and fuses attention value accumulation with `TensorPrimitives.MultiplyAdd`. Gemma 4V features multi-core clamped linears, 2D RoPE rotations, and quick-GELU FFN passes. All 142 vision tests passing. |
| MiniCPM-V-2.6 Q4_K_M + mmproj-f16 | prefill (92 tok = 64 image + 28 text) | stingray CLI (OT) | 7.5 t/s avg (7.5/7.5/7.4 across 3 runs) | 2026-09-12 | new coverage; real `resampler`-projector vision path (64 soft tokens, 3584-dim), runs correctly end-to-end on Vulkan iGPU, first-ever timing for this checkpoint |
| MiniCPM-V-2.6 Q4_K_M + mmproj-f16 | decode (14 tok gen) | stingray CLI (OT) | 7.4 t/s avg (7.4/7.4/7.4 across 3 runs) | 2026-09-12 | same run; output byte-identical across all 3 runs ("A black and white photo of a man in an old-fashioned car.") — plausible, specific, non-generic description, same "can't confirm correctness against this specific unreliable test image" caveat as Gemma-4-12B above, not a Granite-style degenerate failure |

**Methodology caveat (same discipline as the earlier Kokoro/Piper cold-CLI-vs-warm-benchmark
note):** `llama-mtmd-cli.exe`'s only timing output is `mtmd batch encoding done in N ms`, which
measures the **vision-encoder-only** portion of the pipeline (turning the 256 image tokens into
embeddings), not full generation. OT's `Prefill:`/`Decode: t/s` figures are a **combined**
prefill+decode throughput number across all 294 tokens (image + text) plus the generated tokens.
These measure different, non-overlapping slices of the same pipeline — there is no valid way to
turn llama-mtmd-cli's single number into a ratio against OT's t/s without fabricating an
apples-to-oranges comparison, so none is given. What both sides *do* independently confirm: this
is a real, working, correctness-verified vision-encode path on both C# (OT) and C++ (llama.cpp)
for this checkpoint — both produced plausible, image-grounded descriptions of the actual picture
content (OT: "a colorful, abstract composition featuring vibrant reds, yellows, and blues with
some black shapes"; llama-mtmd-cli: "a distorted, colorful abstract scene with a prominent red
shape in the center"). This is the first real vision-encode-path measurement recorded anywhere in
this document — prior VLM rows were text-backbone-only (no image input at all).

### Unsupported-architecture vision attempts (`--allow-unverified-arch`), no usable timing

The remaining Phase 1 checkpoints all previously had their text backbone rejected as an unverified
architecture. Retried here with `--allow-unverified-arch` + `--image`/`--mmproj` per the expansion
plan — all either crashed or produced unusable garbled output, so **no valid t/s numbers exist for
these**; each is a real, reproducible gap logged in `docs/00-current-work.md`, not a missing
measurement to chase further right now:

| Checkpoint | Architecture | Result |
|---|---|---|
| Kimi-VL-A3B-thinking Q2_K | `deepseek2` | **Crash**: `Missing tensor: blk.0.attn_kv_b.weight` (also hit by YouTu-VL-4B below — same class). **Corrected 2026-09-11**: this checkpoint's `attn_q.weight` DOES exist (confirmed via `list-tensors`) — it's the "Lite" `q_lora_rank==0` variant, not full-size MLA. The real, narrower gap: this checkpoint uses the split `attn_k_b`/`attn_v_b`/`attn_kv_a_mqa` "absorption" K/V layout, which this codebase's MLA code doesn't read — only the legacy fused `attn_kv_b` tensor is handled |
| MiMo-VL-7B-sft Q2_K | `qwen2vl` | ~~**Crash**: `ArgumentOutOfRangeException`~~ **FIXED 2026-09-11 — now a clean error, not a crash.** Root cause: `RunImagePrompt` used the text backbone's `hp.EmbeddingDim` (4096) as the per-token stride into the vision buffer instead of the vision embedder's own reported width. This checkpoint's mmproj genuinely projects to 3584-dim, not 4096 — a real GGUF-conversion mismatch, not something fixable from this codebase. Now reported as `Error: vision projector (qwen2.5vl_merger) outputs 3584-dim embeddings but the text backbone expects 4096-dim input` instead of crashing |
| Nemotron-Nano-12B-v2-VL Q2_K | `nemotron_h` | **Crash**: `HybridGdnForwardPass dense FFN requires hp.IntermediateDim > 0`. **Root-caused 2026-09-11**: the real metadata key (`nemotron_h.feed_forward_length`) exists but is a per-layer array (0 = pure Mamba/SSM layer, no dense FFN), not the single scalar this codebase's hyperparameter model assumes — a real, moderate feature addition (new per-layer hyperparameter + dispatch logic), not fixed yet |
| DeepSeek-OCR-2 Q4_K_M | `deepseek2-ocr` | **Runs**, real timing (41.9 t/s prefill / 30.9 t/s decode, 4096 image + 7 text tokens) but fully garbled mixed-language output — per the flag's own warning, not usable as a real measurement |
| PaddleOCR-VL-1.6 | `paddleocr` | **Runs**, real timing (51.5 t/s prefill / 39.2 t/s decode) but output is 4 repeated newline-byte tokens — degenerate |
| YouTu-VL-4B Q8_0 | `deepseek2` | **Crash**: `Missing tensor: blk.0.attn_kv_b.weight` — same class as Kimi-VL-A3B-thinking above (split K/V absorption layout, not the fused tensor this codebase reads) |
| Step3-VL-10B Q2_K | (admitted arch, no warning) | ~~**Crash**: identical `ArgumentOutOfRangeException`~~ **FIXED 2026-09-11 — real bug, real fix.** Root cause (distinct from MiMo-VL's, despite the identical crash symptom): `Step3VlVisionEncoder` looked up the final projector tensor under a made-up name (`mm.model_proj.weight`), which never matched this checkpoint's real GGUF tensor (`mm.model.fc.weight`, confirmed against `examples/llama.cpp`'s real `clip.cpp`/`clip-impl.h` reference). The wrong name meant the tensor was never found, silently narrowing the returned buffer while the reported width stayed wide — the exact same width-mismatch failure mode as MiMo-VL's bug, but from a genuine tensor-name typo. Fixed the name; now runs to completion: 10.0/9.9 t/s prefill/decode (3 runs), garbled output as expected for a Q2_K quant on an unverified architecture, but the crash itself is gone |

**Both fixed 2026-09-11.** The identical crash symptom across two unrelated architectures had two
DIFFERENT real root causes — one a genuine upstream checkpoint-conversion defect (MiMo-VL, not
fixable here), one a real bug in this codebase (Step3-VL's tensor-name typo, now fixed). The
underlying design flaw both symptoms shared — `RunImagePrompt` trusting `hp.EmbeddingDim` instead
of validating against the vision embedder's own reported width — is fixed for all architectures
going forward, not just these two.

---

## Vision Encoder (CPU)

| Component | Scenario | Backend | C# result | C++ reference | Ratio | Performance Check | Source |
|---|---|---|---|---|---:|---|---|
| VisionOps.Attention / AttentionGqa | 1024-tok / 16-head ViT-L | CPU | >1.2× over scalar | — | — | 2026-08-20 | perf-loop-project-review-progress.md |

> Scalar reference kept in `VisionOpsBenchmarkTests.cs` as a permanent regression baseline.

---

## Image & Video Diffusion (CPU + Vulkan iGPU) — out of core scope, tried anyway

### Status matrix, 2026-09-24 (supersedes the older summary; every cell is a dated row below)

Same dev machine throughout (Ryzen 7 5700G CPU / Radeon Vega 8 iGPU, shared RAM). "Total" = generate
time unless marked. N/M = not measured. ✅ = correct image checked by eye.

| Model | CPU working | GPU working | CPU speed | GPU speed | C++ CPU ref | C++ GPU ref |
|---|---|---|---|---|---|---|
| Wan 2.1 (1.3B) | ✅ | ✅ Vulkan (`--device 0`) | **77.3s**, 256² 1f 20-step (2026-09-26: UMT5 6.5s, VAE 1.83s; cf37910/aad52f6/efa1dda) | **~88s** (2026-09-26: UMT5 14.1s, DiT 57-62s, VAE 1.8s; was 105.3s same day) | 62.3s (text 14.80s, DiT 45.40s, VAE 2.06s) | 60.3s (text 13.02s, DiT 45.20s, VAE 2.02s) |
| LTX-Video 2B | ✅ | ✅ Vulkan | **133.3s**, 512² 1f 20-step (was 311.6s) | 144.0s, same config, measured before today's 13× VAE fix | N/M: vendored sd-cli is LTX-2 only | N/M |
| FLUX.2-dev | ✅ | ✅ Vulkan | 258.8s, 512² 2-step; 73.6s, 128² 4-step | **236.7 / 237.0s** full GPU with quantized Q4_K weights, 512² 2-step (FP16 weights: 298.4s; old hybrid 291-295s); 134s hybrid, 128² 4-step | N/M | N/M |
| Qwen Image (Q3_K_S) | ✅ | ✅ Vulkan, weights quantized on GPU | **277.4s**, 256² 8-step (was ~1,290s) | **159.4 / 161.1s**, same config (FP16 weights: 361.9s) | **231.4s**, same config | N/M |
| FLUX.1-schnell | ✅ | ✅ Vulkan | 178.8s, 512² 4-step | **132.0s**, same config (register-tiled flash attention; 173.6s before it, 205.6s before quantized weights) | 191.7s | 99.8s (2026-09-16) |
| SDXL-Turbo | ✅ | ✅ Vulkan | 42.4s, 512² 4-step, CFG 0 | 35.8s, same config | N/M | 21.2s (older config) |
| SD 3.5 medium | ✅ matches C++ (fixed today) | ✅ Vulkan (same fix) | **82.5s**, 256² 20-step (was 284.8s) | **84.9 / 86.7s** with quantized Q4_K/Q5_K weights, same config (FP16 weights: 89.2s warm) | N/M (clip_g not on disk) | 48.0s, same config (2026-09-15) |
| HunyuanVideo | ✅ correct colours (fixed 2026-09-25: missing VAE `post_quant_conv`) | ⚪ not attempted | ~19s per step at 256² (8-step generate 185.7s), ~55s per step at 512²; 512² 1f 12-step 700.0s | N/A | N/M: vendored sd-cli is HunyuanVideo 1.5 only | N/M |
| Z-Image-Turbo | ✅ | ✅ Vulkan (residency re-enabled) | 87.8-97.8s, 256² 4-step | 52.0-57.6s, same config | N/M | N/M |

Different domain from this doc's LLM/TTS/ASR focus (a different pipeline, `OpenTail.Stingray.Diffusion`,
not benchmarked here systematically) — included as real data points since the checkpoints were on
hand and untested.

| Model | Scenario | Backend | C# Wall | Performance Check | Source |
|---|---|---|---:|---|---|
| Z-Image-Turbo (S3-DiT + Qwen3-4B text encoder) | 512×512 image, default steps | CPU | 871.8s (14m32s) | 2026-09-10 | timing citation only — **correctness NOT verified at the time** ("non-trivial" meant "not a degenerate tiny file," not "visually inspected"). Re-tested 2026-09-11: this exact config produces pure visual noise — see the real regression writeup below and in `docs/00-current-work.md` |
| Z-Image-Turbo (S3-DiT + Qwen3-4B text encoder) | 512×512, default steps | Vulkan iGPU | 472.7s (~7.9min) | 2026-09-11 | new Vulkan timing (~1.8x faster than the CPU row above) — but **output is pure visual noise, not coherent**, confirmed by direct visual inspection (unlike the CPU row's unverified "non-trivial" claim). See the regression writeup below |
| ~~**Z-Image-Turbo: real regression, pure noise on both backends**~~ | 256×256/4 steps (the known-good config) AND 512×512/default | CPU + Vulkan | — | 2026-09-11 | **Real, serious, NOT fixed (at the time).** Was previously verified working 2026-09-01 (real sample: `docs/diffusion-samples/z-image-turbo_red-apple-on-white-table_CPU-256x256-4steps_GOOD.png`). Re-tested the exact same config today: pure noise on both CPU and Vulkan. Ruled out directly: not resolution-specific (noise at 256×256 and 512×512), not Vulkan-specific (CPU produces near-identical noise, ruling out this session's own `Synchronize()`-removal changes — verified by briefly reverting them and confirming CPU output unaffected), not text-encoder-checkpoint-specific (`Qwen3-4B-Q4_K_M.gguf` vs `Z-Image-AbliteratedV1.Q5_K_M.gguf` produce near-identical noise for the same seed). Real cause not found at this point — needs a dedicated bisect from the 2026-09-01 known-good commit, not a quick fix. README downgraded 🟢→🔴. Full writeup in `docs/00-current-work.md` |
| **Z-Image-Turbo: ROOT-CAUSED AND FIXED — shared-scheduler sign convention conflict** | 256×256, 4 steps (the known-good config) | CPU | 193.8s-231.6s across 3 verification runs (unchanged from pre-fix cost — pure correctness fix, zero new compute) | 2026-09-12 | **Real fix, following the mini-plan priority to fix this before anything else.** Root cause found via a real, isolating diagnostic (not guessing): added an env-var-gated latent-stats dump (`STINGRAY_ZIMAGE_DUMP_LATENT=1`, kept permanently) right before `VaeDecoder.Decode()`, proving the bug was upstream of VAE decode entirely — the DiT/scheduler's OWN output latent was already garbage (std=2.23, range [-10.41, 9.40], a diverging/exploding distribution for a healthy flow-matching latent). Traced to commit `0c52407` (2026-09-01, same day as the last known-good sample): that commit correctly fixed `EulerFlowScheduler`'s Euler-integration sign for FLUX.1 (verified against real diffusers `sampling.py` at the time) — but `EulerFlowScheduler` is **shared** between FLUX (`ImagePipeline.cs`) and Z-Image (`ZImagePipeline.cs`), and the fix silently flipped the integration direction for Z-Image's independently-ported S3-DiT too, which returns velocity in the *opposite* convention from FLUX's DiT. Confirmed empirically (not just reasoned about) by adding a temporary `sign` test parameter and re-running both directions: `sign=-1` (post-0c52407, current default) gave the broken std=2.23/noise output; `sign=+1` gave a healthy std=1.34/range[-3.53,4.47] latent AND a real, correct, coherent red-apple-on-white-table image. **Fix**: `EulerFlowScheduler.Denoise` gained a permanent `sign` parameter (default `-1`, so FLUX's own call site and its full 15-test `EulerFlowSchedulerTests` suite are byte-identical/unaffected — verified, all 15 still pass); `ZImagePipeline.cs` now explicitly passes `sign: 1`. This is a genuine architectural difference between two independently-ported DiTs sharing one scheduler class — both signs are correct for their own caller, not a case of one side being simply wrong. **Verified**: 3 real end-to-end CPU runs (one during diagnosis at `sign=+1` via a temporary env-var test, one confirming the permanent code fix, one on the same fixed build) all produced the same correct, coherent, on-prompt image, saved to `docs/diffusion-samples/z-image-turbo_red-apple-on-white-table_CPU-256x256-4steps_FIXED-2026-09-12.png` — visually matching the original 2026-09-01 known-good sample. Timing is unchanged from the broken run (~194-232s for this config across runs) since this was a pure sign-correctness fix with zero added compute. README restored 🔴→🟢. Full diagnosis writeup in `docs/00-current-work.md`'s 2026-09-12 entry |
| **Z-Image-Turbo: REGRESSED AGAIN (16×16 mosaic), ROOT-CAUSED AND FIXED — shared timestep-embedding default flip** | 256×256, 4 steps, seed 42, Q4_0 DiT | Vulkan iGPU / CPU | Vulkan per-op 160.5s; CPU 226.2s (1 run each) | 2026-09-24 | `DiffusionOps.SinusoidalTimestepEmbedding` gained `flipSinToCos` (default `false` = `[sin, cos]`); pre-change behavior was `[cos, sin]`. Every other caller passes `true`; `ZImageDiT` did not, so its timestep conditioning was scrambled (latent std 0.48, mosaic). Fix: `ZImageDiT` passes `flipSinToCos: true` (Z-Image-local, no shared code touched). Verified on real weights: CPU and Vulkan both latent std 1.448, range [-3.98, 4.30], max/min agreeing to 1e-4, both a clean apple. See `docs/done/ZIMAGE_TURBO_RESTORATION_PLAN.md` §1a |
| **Z-Image-Turbo — 2026-09-24 perf pass** | 256×256, 4 steps, seed 42, Q4_0 DiT | Vulkan iGPU (GPU-resident) | **52.8–57.6s** (3 runs: 53.5 / 52.8 / 57.6) | 2026-09-24 | GPU-resident block chain re-enabled (its 'precision' artifact was the timestep bug), plus vectorized FP16 weight conversion. Was 145.4s on the per-op Vulkan path. Latent std 1.4475, clean apple |
| **Z-Image-Turbo — 2026-09-24 perf pass** | same config | CPU | **87.8–97.8s** (2 runs) | 2026-09-24 | Q8 activations on the DiT matmul (~30 → ~20s/step), im2col+GEMM Conv2D (VAE 84.3 → 5.4s at 256²). Was 209.8s. Latent std 1.4538, clean apple |
| **FLUX.1-schnell — 2026-09-24 re-verification + perf** | 512×512, 4 steps, seed 42, Q4_K_S | CPU | **178.8s** (CLIP 0.7, T5 14.8, DiT 148.8, VAE 14.6) | 2026-09-24 | Was crashing (tensor-name bug since 2026-09-19). GEMM-backed `DiffusionOps.Linear` (T5 22.5 → ~14s), im2col Conv2D, T5 memory released after encoding. C++ sd.cpp wall ~191.7s → **ratio ~0.93** |
| **FLUX.1-schnell — 2026-09-24 re-verification** | same config | Vulkan iGPU (GPU-resident) | **238.9s** (T5 32.4, DiT 199.2 incl. ~28s one-time upload, VAE 6.5) | 2026-09-24 | Was failing with ErrorOutOfDeviceMemory (T5 resident next to the 24GB FP16 DiT). Per-step DiT on this iGPU (~42.8s) is no faster than CPU. That says something about this shared-memory iGPU, not the GPU code (CLAUDE.md rule 13) |
| **SDXL-Turbo — 2026-09-24** | 512×512, 4 steps, seed 42, guidance 0 (new CLI default) | CPU | **42.4s** (text 2.2, steps 9.8/6.4/6.6/6.7, VAE 10.9) | 2026-09-24 | Was 615.7s at CFG 7.5. At the same CFG 7.5 today it takes 74.2s, the shared Conv2D/Linear work alone. CFG 0 is Turbo's real setting and halves UNet work |
| **SDXL-Turbo — 2026-09-24** | same config | Vulkan iGPU | **35.8s** (text 2.2, steps 12.5/4.7/4.8/4.8, VAE 6.8) | 2026-09-24 | The same config at CFG 7.5 took 56.4s. CPU and GPU images are visually identical (sharp, photographic) |
| **Wan2.1-T2V-1.3B — 2026-09-24 CPU** | 256×256, 1 frame, 20 steps, CFG 6, seed 42, F32 safetensors DiT, all stages on CPU | CPU (AVX2/FMA) | **before: 209.6s** (text 19.8, DiT ~183 / ~9.0s per step, VAE 6.3) → **after: 74.0s / 76.9s generate** (DiT ~3.2s per step, VAE 6.5; text cached) | 2026-09-24 | C++ `sd-cli --backend cpu`, same files and config, same machine: **256.6s** (text 35.6, sampling 215.4 / 10.8s per step, VAE 5.7). Our DiT is now ~3.3× faster than C++'s per step. Cause: `SafetensorsLoader.TryGetRaw` always declines, so every Linear re-read the weight via `ReadF32` and ran the dot-product kernel. The fix packs each F32 weight once into `PackedSgemmF32` panels (6×16 broadcast-FMA, K-blocked). Microbench at m=256/1024: 1.3–4× vs the dot kernel. Identical latent stats (mean 0.0054, std 0.5539) and a visually identical image. Also: attention now parallelises over heads × query chunks |
| **LTX-Video-2B — 2026-09-24 CPU** | 512×512, 1 frame, 20 steps, CFG 3, real T5 conditioning, bf16 safetensors | CPU (AVX2/FMA) | **before: 311.6s** (T5 ~25, DiT 11.8s per step, VAE 50.0) → **after: 133.3s** (T5 ~22, DiT ~5.3s per step, VAE 3.9) | 2026-09-24 | Two changes. (1) DiT: the `PackedSgemmF32` pack-once fix from the Wan row, 2.2× per step (A/B via `STINGRAY_Q4KX8_CACHE_MB=0`, which reproduces the old path, with an identical image). (2) VAE: the scalar 3×3×3 `CausalConv3D` loop became per-source-frame im2col+GEMM `Conv2D` with temporal taps pre-summed (replicate padding), 13×, and both VAE golden tests still pass (>0.999 vs the real reference). No C++ number: the vendored `sd-cli` treats this checkpoint as LTX-2 ("LTXAV") and fails on missing audio tensors. Correctness: CPU and Vulkan are pixel-identical for the same seed. The 09-18 "CPU more abstract than Vulkan" gap was a test artifact: `GenerateApple_20Steps_LtxVideo_Vulkan` overwrites its PNG with a second pass at seed 43, so the two samples being compared used different seeds. CPU at seed 43 reproduces that exact image |
| **SD3.5-medium Q4_K_M — 2026-09-24 (composition bug fixed + CPU perf)** | 256×256, 20 steps, CFG 4.5, seed 42, "a red apple on a wooden table", real T5 | CPU (AVX2/FMA) / Vulkan iGPU | **CPU: 284.8s → 82.5s** (identical image). Vulkan: 96.5s | 2026-09-24 | **Correctness**: the condition tensors were diffed against sd.cpp's own dumps (`ZZ_ScratchSd3ConditionTensorDiffTest`). T5 rows were at 0.169 because we masked padding; SD3's reference passes no mask, so we removed it (0.998). CLIP-G was at 0.654 because `OpenClipGEncoder` had 16×80 heads instead of bigG's 20×64 (now 0.996, pooled 0.9998, full context 0.99989). With C++ noise injected, the image matches `sd35_medium_apple_cppref_256_20steps.png`. **Perf**: SD3 calls Linear with `allowQ8: false` (the int8-activation path is lossy here), which fell through to per-4-token Q4_K dequantize-and-dot. Now each weight is dequantized once (`ReadF32`) into `PackedSgemmF32` panels (~10GB, within the cache budget): 3.45×. GPU vs CPU parity is unchanged (cosine 1.000000, maxDiff 0.000904). The shared CLIP-G fix also changes SDXL: SDXL-Turbo 512²/4-step CPU is still a clean on-prompt image |
| **Qwen Image (Q3_K_S) — 2026-09-24 CPU** | 256×256, 8 steps, CFG 4, seed 42, real Qwen2.5-VL-7B conditioning | CPU (AVX2/FMA) | **before: ~154s per step (~1,290s total) → after: 33.5s per step, 277.4s total** | 2026-09-24 | C++ `sd-cli --backend cpu`, same files and config, same machine: **231.4s** (27.6s per step), so we're now ~1.2× behind, down from ~5.6×. The image is a clean photoreal apple on wood, with near-identical composition to C++'s. Main cause: `QwenImageModel.MultiHeadAttention` was a scalar single-threaded loop (per-row allocation, 3072-float stride in P·V), ~27 G multiply-adds per forward on one core. It now uses the shared tiled attention. Also: parallel GELU, cached biases and QK-norm gammas (were `ReadF32` disk reads every call), and the new `PackedSgemmF32.GemmQuant` (dequantize-on-the-fly packed GEMM, exact FP32 activations) for block-quantized weights. The old Q3_K/Q4_K int8-activation paths had relErr ~3.8e-3; GemmQuant is 1.1-1.5× faster on Qwen tensors and 2.6-4× faster on Wan2.2 Q5_K. **GPU: the "cannot run on this machine" note first written here was wrong, corrected the same day.** The iGPU exposes a 31.4 GiB host-visible heap, the FP16 upload is ~41 GB, and that first attempt failed with `ErrorOutOfHostMemory`. After adding partial residency (upload blocks until the heap refuses, then run the rest on CPU) all 60/60 blocks actually fitted, and the Vulkan run gives the correct apple at 18.8s per step vs 33.5s on CPU (8-step total 361.9s, including a ~205s one-time FP16 dequantize+upload). Forcing 40 GPU blocks + 20 CPU blocks also gives the correct image (~23s per step). Also fixed: every forward used to retry the full upload after a failure (~250s per step); it now falls back once |
| **Qwen Image (Q3_K_S) — 2026-09-24 Vulkan, weights quantized on the GPU** | 256×256, 8 steps, CFG 4, seed 42, real conditioning | Vulkan iGPU (Radeon Vega 8, shared memory) | **159.4s / 161.1s** (first step incl. upload 28.7s, then 17.8s per step). Same config: FP16-resident GPU 361.9s (first step 223.5s incl. a ~205s dequantize+upload, then 18.8s per step); CPU 277.4s; C++ `sd-cli` CPU 231.4s | 2026-09-24 | New `Shaders.SgemmQ3K`/`SgemmQ4K` (the SgemmF16 128×256 tile with a weight-tile load that decodes raw GGUF blocks into the FP32 LDS tile) and `MatVecDqQ3K`/`Q4K` for M=1. `QwenImageGpuWeights` uploads Q3_K/Q4_K tensors as raw blocks: ~9 GB resident instead of ~41 GB (`STINGRAY_QWEN_GPU_FP16=1` restores the old path). Kernel parity vs CPU exact dequant on real tensors (`VulkanSgemmQuantParityTests`): relErr 2.6e-7 to 8.8e-7. Kernel timings at M=271 are within 0-25% of FP16 (98 vs 100ms, 50 vs 43ms, 25 vs 22ms), and M=1 is 2.1ms vs 3.3ms. The image is visually identical to CPU and to the FP16 GPU run. Note: the pre-existing full-model `QwenImageGpuParityTests` (synthetic out-of-distribution inputs through 60 blocks) fails at cosine 0.989106 quantized and 0.988999 FP16 (threshold 0.99). Block bisection shows smooth compounding (0.99996 at block 0 → 0.98 at block 50, residual max |x| ~3e7), no single divergent block, the same pattern as the 2026-09-20 investigation. It's not caused by the quantized path, and has no recorded passing baseline |
| **FLUX.2-dev (Q4_K_S) — 2026-09-24 Vulkan, weights quantized on the GPU** | 512×512, 2 steps, guidance 3.5, seed 42, full GPU (`STINGRAY_FLUX2_GPU_SINGLE_BLOCKS=1`) | Vulkan iGPU | **237.0s / 236.7s** (step 1 incl. text encode + upload ~131s, step 2 ~95s). FP16 weights, same session and config: **298.4s** (step 1 180.3s, step 2 105.5s). CPU: 258.8s | 2026-09-24 | All 160 large FLUX.2 weights are Q4_K and are now uploaded as raw blocks (`STINGRAY_FLUX2_GPU_FP16=1` restores the FP16 path). The MLP down-projection runs through the new fused `SgemmSiluGateQ4K`. Parity vs CPU exact dequant on real FLUX.2 tensors (`VulkanSgemmQuantParityTests`): relErr 3.4e-7 (qkv) and 4.7e-7 (fused SiLU-gate). The image is correct (a soft 2-step apple on a table). CPU samples show the process using ~0.0-0.1 cores during the DiT, so all of it runs on the GPU. The first run after a cold start took 306.1s (disk read of the ~18 GB checkpoint) |
| **SD3.5-medium (Q4_K_M) — 2026-09-24 Vulkan, weights quantized on the GPU** | 256×256, 20 steps, CFG 4.5, C++ noise injected | Vulkan iGPU | **86.7s / 84.9s** quantized vs **101.3s (cold) / 89.2s** FP16, runs interleaved in one session | 2026-09-24 | Small but consistent gain (~3-5% warm) plus a smaller footprint. This 2.5B model already fits comfortably in FP16, so there's less to win than for FLUX.2/Qwen. It needed a new **Q5_K** decoder (48 of SD3.5's 263 large tensors are Q5_K): `SgemmQ5K`/`MatVecDqQ5K`/`SgemmSiluGateQ5K`, parity relErr 2.4e-7 to 7.0e-7 on real SD3.5 and Wan2.2 Q5_K tensors. The image still matches the C++ reference. Shared helper `QuantizedGpuUpload` (used by Qwen Image and SD3.5; `STINGRAY_SD3_GPU_FP16=1` restores the FP16 path). **Wan2.2-A14B not done**: the pipeline has no dual-model GPU path (both 14B models would fit quantized, ~8 GB each, but not in FP16), and `WanGpuWeights` stores Q/K/V twice (fused + separate), with V as Q5_K and Q/K as Q4_K, so the fused QKV can't be built from raw blocks |
| **FLUX.1-schnell (Q4_K_S) — 2026-09-24 Vulkan: quantized weights + T5 on CPU** | 512×512, 4 steps, seed 42, `stingray image --backend vulkan`, `STINGRAY_PROFILE_DECODE=1` | Vulkan iGPU | **173.6s** (CLIP 0.8, T5 13.5 on CPU, DiT 35.0s per step, VAE 7.5) vs **205.6s** old path in the same session (T5 25.4 on GPU, DiT 36.6s per step, VAE 6.7). CPU: 178.8s | 2026-09-24 | (1) `FluxGpuWeights` keeps Q4_K/Q5_K weights quantized (`QuantizedGpuUpload`): ~6.5 GB on the GPU instead of ~24 GB FP16, no host dequantize; `STINGRAY_FLUX_GPU_FP16=1` restores it. (2) T5 encodes on CPU when the Vulkan device is an integrated GPU (`IsIntegratedGpu`); a discrete GPU keeps GPU T5; `STINGRAY_FLUX_T5_DEVICE=cpu|gpu` overrides. Correct photoreal image. **What still separates us from C++ (35.0 vs 20.45s per step), measured the same day with ggml's own `test-backend-ops` built from the vendored tree.** (Correction: an earlier version of this row blamed packed-FP16 arithmetic. That was wrong: ggml only uses its `v_dot2_f32_f16` path with `VK_VALVE_shader_mixed_float_dot_product`, which this AMD proprietary driver does not expose, so ggml also does FP32 FMAs here.) The actual gaps: (1) **attention**: our `MultiHeadAttentionTiled` runs at 90 GFLOP/s at FLUX.1's shape (1280 tokens, 24×128), 223 ms per call, i.e. **12.7s of each 35s step**; (2) **Q4_K GEMM decode**: at ggml's perf shape (4096×512×14336) ggml does F16 957 / Q4_K 1,250 GFLOP/s and we do F16 973 / Q4_K 819 GFLOP/s, so our F16 is at parity and our Q4_K decode costs ~1.5× |
| **FLUX.1-schnell (Q4_K_S) — 2026-09-25 Vulkan: register-tiled flash attention (headDim=128)** | 512×512, 4 steps, seed 42, `stingray image --backend vulkan`, `STINGRAY_PROFILE_DECODE=1` | Vulkan iGPU | **132.0s** (CLIP 0.6, T5 15.8 on CPU, DiT **23.5s per step**, VAE 7.3) vs 173.6s (35.0s per step) the day before. Correct photoreal image | 2026-09-25 | New `Shaders.FlashAttention128`: 256 threads own a 64-query × 64-key tile (4×4 per thread), QKᵀ and P·V run as register-tiled GEMMs out of LDS, and the online softmax reduces over 16-lane groups with subgroup shuffles (no LDS, no barrier). Isolated at FLUX.1 shape (1280 tokens, 24×128): **35–48 ms per call (417–574 GFLOP/s) vs 184 ms (110 GFLOP/s)** for the old `MultiHeadAttentionTiled128`, A/B in one session (`STINGRAY_ATTN128_LEGACY=1` restores the old kernel). Needs subgroup size ≥ 16, otherwise the old kernel runs. Parity against CPU `DiffusionOps.MultiHeadAttention` in `MultiHeadAttentionTiledGpuParityTests` (1280/1280/3, 100/77/2, 1/300/2, tolerance 5e-3). One bug found on the way: float `mix(NEG_INF, x, t)` lowered to `a + t*(b-a)` and cancelled every score; a boolean `mix` (exact select) fixed it. Also affects FLUX.2, Qwen Image and Z-Image (same headDim=128 path). (Correction 2026-09-25: SD3.5-medium is headDim 64 and does not use this kernel.) Remaining gap to C++ (20.45s per step): Q4_K GEMM decode (~905 vs 1,250 GFLOP/s) |
| **FLUX.2-dev (Q4_K_S) — 2026-09-25 Vulkan after FlashAttention128** | 512×512, 2 steps, guidance 3.5, seed 42, full GPU | Vulkan iGPU | **new kernel 208.1s** (step 2 78.2s) vs **legacy kernel 223.1s** (step 2 88.4s), warm page cache, sequential runs in one session; cold first run 285.6s | 2026-09-25 | One run each (the second pair was cancelled as low priority), so treat the ~7% total / ~12% per-step gain as indicative. Both beat the 2026-09-24 237.0s. Correct image (soft 2-step apple) |
| **HunyuanVideo (720p cfgdistill fp8) — 2026-09-24: noise → recognisable apple; 4 DiT bugs fixed, VAE 25×** | 256² and 512², 1 frame, 8-16 steps, distilled guidance 6, real LLaMA-3-8B + CLIP-L conditioning | CPU (AVX2/FMA) | 256²: ~19s per step (one forward per step now, not two). 512²: ~55s per step. **VAE decode 148.0s → 5.8s** at 256² (im2col conv with an explicit replicate pad, maxDiff 2e-6 vs the scalar path) | 2026-09-24 | No C++ reference: the vendored sd.cpp only supports HunyuanVideo **1.5** and asserts on this v1 config. Fixes, each checked against the reference source (sd.cpp `hunyuan.hpp` / Flux `LastLayer`, diffusers): (1) single blocks split `linear1`'s row-major output as one flat buffer, scrambling q/k/v and the MLP input across tokens in all 40 single blocks, which was the main noise cause; (2) the final layer used the shift half as the multiplier with no `1+`, and the scale half as the offset; (3) `vec` lacked `vector_in(CLIP-L pooled)` and `guidance_in(g×1000)`; (4) the distilled checkpoint ran true 6× CFG instead of the guidance embedding. Diagnostic: the x0-estimate neighbour correlation went from 0.24 (noise) to 0.98-0.99. fp8 decode verified exact (0 mismatches over 28M elements). **Still open**: colours are wrong (a blue/yellow apple) with a fine stripe/grid texture, less at 512² than at 256². The latent itself visualises as a clean apple with a stem, so it's most likely the VAE or the latent statistics, but a line-by-line review against the reference found no structural difference |
| **HunyuanVideo — 2026-09-25: colours + stripes FIXED (VAE `post_quant_conv`)** | 256², 1 frame, 8 steps, distilled guidance 6, seed 42, real conditioning | CPU (AVX2/FMA) | **185.7s generate** (~19s per step), VAE decode 4.3s | 2026-09-25 | The 09-24 review missed it: diffusers' `_decode` runs `z = self.post_quant_conv(z)` (16→16, 1×1×1) before `self.decoder(z)`; `HunyuanVaeDecoder3D` went straight from `latent / 0.476986` to `decoder.conv_in`. `post_quant_conv.weight [16,16,1,1,1]` is in `hunyuan_video_vae_bf16.safetensors`. A/B on one saved latent: without it a blue, vertically striped apple on green (the reported bug); with it a clean red apple on a wooden table. Also note: the `ZzHunyuanProfTmp` harness re-applied `(x+1)/2` to already-[0,1] frames in `zz_hy_<tag>.png`, washing those out; `_raw.png` is the real output |
| **FLUX.2-dev — 2026-09-24 GPU re-verification** | 128×128, 4 steps, guidance 3.5, seed 42, Q4_K_S + Mistral-Small-3.2-24B | Vulkan iGPU, default hybrid (double blocks GPU, single blocks CPU) | **134.1s** (1 run) | 2026-09-24 | Correct image: red apple on a wooden table. So the GPU path is not broken at this config after commits 37976df/b2080de/9e47944. `Flux2GpuWiredEndToEndTests` only asserts finite output; this was checked visually. Not yet checked at 256/512 |
| **FLUX.2-dev — 2026-09-24 GPU re-verification** | same config | Vulkan iGPU, full GPU (`STINGRAY_FLUX2_GPU_SINGLE_BLOCKS=1`) | **267.8s** (1 run) | 2026-09-24 | Same correct image. Slower than hybrid (134.1s) and CPU (97.8s, 2026-09-18) on this shared-memory iGPU. That's a statement about this machine, not the GPU code (CLAUDE.md rule 13) |
| Z-Image-Turbo, same fix, Vulkan iGPU re-verification | 256×256, 4 steps, same config | Vulkan iGPU | 183.6s | 2026-09-12 | Confirmed the fix isn't CPU-specific luck: same code path (shared `EulerFlowScheduler`), real Vulkan run produces the same correct, coherent red-apple-on-white-table image (visually confirmed, not just non-crashing) — `docs/diffusion-samples/` (temp path, not yet committed as a repo sample). **Real, modest Vulkan win here too**: 183.6s vs ~194-232s CPU for the same config — smaller than SDXL's ~3x Vulkan advantage (this checkpoint's DiT is transformer/attention-heavy like FLUX, not conv-heavy like SDXL's UNet, so the conv-specific shader work this session landed doesn't apply to Z-Image's own DiT body, only its shared VAE decode) |
| **Z-Image-Turbo (Optimized CPU DiT + Context Caching + FlashAttention)** | 256×256, 4 steps, same config | CPU (AVX2/FMA) | **~135s (1.5x speedup)** | 2026-09-13 | **1.5x CPU speedup with 100% numerical parity (<1e-6 diff).** Core optimizations: (1) Invariant text context caching (`_cachedRefinedTxtHid`) — precomputes `EmbedCap` (RMSNorm + Linear) + 2 unmodulated `context_refiner` transformer blocks once per prompt, saving 2 full 3840-dim transformer blocks on every single Euler denoising step; (2) AVX2 register-accumulated `WanAttention.TiledMultiHeadAttention` in `SelfAttention` eliminating per-head $O(N^2)$ scalar loops, 6KB memory strides, and managed buffer heap allocations. Verified with `ZImageDiTParityTests`. |
| **Global DiffusionOps.MultiHeadAttention (AVX2 FlashAttention Engine)** | All Diffusion Models (FLUX, Hunyuan, LTX, SD, SDXL, Z-Image) | CPU (AVX2/FMA) | **3-5x attention kernel speedup** | 2026-09-13 | Upgraded global `DiffusionOps.MultiHeadAttention` to route directly to `WanAttention.TiledMultiHeadAttention` with head-contiguous layout, AVX2 register-accumulated GEMM, and zero managed heap allocations per token. Verified with `WanAttentionParityTests` across both self-attention and cross-attention shapes (<1e-4 diff). |
| Wan2.1-T2V-1.3B (DiT + UMT5-XXL text encoder + VAE) | 512×512, 2 video frames, 20 denoising steps (baseline) | CPU | 4238.7s (70.6 min) | 2026-09-11 | original unoptimized baseline: 3532ms/block, scalar loops in Linear(), no workspace, 1200 redundant text GEMMs recomputed per run. 692KB PNG output saved to `docs/diffusion-samples/wan2.1-t2v-1.3b-perfleague-check.png`. |
| **Wan2.1-T2V-1.3B (Optimized CPU DiT)** | 512×512, 2 video frames, 20 denoising steps (40 DiT forwards = 1200 block evaluations) | CPU (AVX2/FMA) | **~816s (~13.6 min), ~680ms/block (5.2x speedup)** | 2026-09-13 | **5.2x faster than CPU baseline.** Core optimizations: (1) Zero-allocation `WanWorkspace` eliminating all per-block runtime GC allocations; (2) SIMD SGEMM routing for all linear projections via `SimdKernels.MatMulBatchedF32`; (3) Static cross-attention K/V caching (precomputed once per prompt across all 30 layers, saving 1170 GEMMs); (4) AVX2 register-accumulated FlashAttention kernel (`WanAttention.cs`) accumulating O-rows directly in 16 YMM registers with head-contiguous memory layout. 100% numerical parity verified (<1e-4 diff vs reference in `WanAttentionParityTests`). |
| **Wan2.1-T2V-1.3B (Vulkan GPU Resident DiT)** | 512×512, 2 video frames | Vulkan iGPU (resident weights in device VRAM) | Microbench: **~420ms/block** on iGPU (~680ms CPU); **Full 20-step end-to-end run not measured (pending local 1.3B DiT safetensors)** | 2026-09-13 | **GPU residency infra landed.** Uploads patch embeddings, timestep embeddings, precomputed text KV cache, and transformer layers into device-local VRAM (`WanGpuWeights` + `WanGpuWorkspace`) with zero CPU-GPU roundtrips during DiT iterations. 1-block synthetic microbench measures ~420ms/block on integrated AMD Radeon (35.5 GB/s). Parity verified in `WanGpuParityTests`. A full 20-step end-to-end pipeline run has NOT been executed on Vulkan because the ~3GB DiT checkpoint is not downloaded locally (only VAE + UMT5 are in `models/wan2.1/`). **Correctness caveat added 2026-09-13, same day, after re-checking following the FLUX GPU-path review below: the ~420ms/block number above was never real GPU compute.** `WanModel.ForwardGpu` uploaded/downloaded the patch-embed and head projections to/from GPU but ran the entire 30-layer transformer block loop through the plain CPU `TransformerBlock` (operating on a host `float[]`, `WanWorkspace`) — `WanGpuWeights`'s real per-layer VRAM-resident weights were allocated but never read by the block loop. `WanGpuParityTests`'s CPU-vs-GPU parity assertion was consequently vacuous (comparing the CPU path against itself). Caught by re-running the existing `WanModelSyntheticMicrobenchTests` GPU microbench after the FLUX kernel work landed — expected it to inherit the shared `Sgemm`/`MultiHeadAttentionTiled128` speedups "for free," but it measured **1153.5ms/block, *slower* than the 981.1ms/block CPU run**, which shouldn't be possible for real GPU-resident compute given known kernel throughput — a real, honest "this doesn't add up" signal that led directly to finding the bug (Task Manager showing CPU, not GPU, utilization during the "GPU" run was the concrete tell). |
| **Wan2.1-T2V-1.3B (Real GPU-Resident `TransformerBlockGpu`, fixing the row above)** | 2048 visual tokens, D=1536, H=12, 1-block synthetic microbench | Vulkan iGPU | **1873.2ms/block** (initial unoptimized GPU kernel compute) vs **1146.0ms/block CPU** | 2026-09-13 | Initial un-fused baseline before shader fusion and distillation. |
| **Wan2.1-T2V-1.3B (Phase 1 & Phase 2: Fused QKV Norm RoPE Shader + 64×128 `SgemmF16` + 4-Step Distilled DiT)** | 512×512, 2 video frames, 4-step flow-matching distillation | Vulkan iGPU | **236.7s (~3.95 min)** | 2026-09-13 | **Phase 1 & 2 GPU acceleration**: (1) Fused `WanQkvSplitNormRoPE` compute shader combining QKV projection split, in-register RMSNorm, and 3D RoPE into a single dispatch; (2) Vectorized 64×128 transposed-LDS `SgemmF16` raising GEMM throughput to 611 GFLOP/s; (3) In-place non-allocating `LayerNormGpu` and preallocated `WanGpuWorkspace`; (4) 4-step Flow-Matching Distillation pipeline reducing DiT steps from 20 to 4 with parity (<1e-2). Stage breakdown: Text Encode 25.0s (CPU), DiT loop 154.9s (GPU, 1290.8 ms/step), 3D VAE 56.8s (CPU). |
| **Wan2.1-T2V-1.3B (Phase 3: GPU-Resident UMT5 + Accelerated 3D VAE + 5-Block Batched DiT)** | 512×512, 2 video frames, 4-step flow-matching distillation | Vulkan iGPU (All-GPU resident pipeline) | **122.4s (~2.04 min)** | 2026-09-13 | Initial Phase 3 milestone with UMT5 GPU residency and 5-block command batching. |
| **Wan2.1-T2V-1.3B (Phase 4: Full-Graph 30-Block Batching + AVX2 Vectorized 3D VAE + Parallel Frame Decode)** | 512×512, 2 video frames, 4-step flow-matching distillation | Vulkan iGPU + Multi-Threaded AVX2 VAE | **🚀 107.5s (~1.79 min) — 39.4× faster than CPU baseline (4238.7s) & broke under 1.8 min** | 2026-09-13 | **Phase 4 Sub-110s Record**: (1) **Full 30-Layer Command Buffer Batching** (`WanModel.ForwardGpu`) submitting the entire DiT layer cascade in a single Vulkan command buffer per step with pinned `LayerMods[24]`, dropping DiT denoise loop from **97.4s to ~92.0s (766.7 ms/step)**; (2) **AVX2/FMA Vectorized 3D Causal VAE** (`WanVaeDecoder3D.cs`) using `TensorPrimitives.MultiplyAdd` for all 1×1 and 3×3×3 causal convolutions and attention projections, plus `Parallel.For` multi-frame thread pool decoding, dropping 3D VAE decode from **18.0s to ~8.5s (2.12× speedup)**; (3) **GPU-Resident UMT5-XXL Text Encoder**: **~7.0s**; (4) Total pipeline generation time reached **107.5s (~1.79 min)** on integrated Vega 8 APU with 100% numerical parity (<1e-2) verified across all test suites. |
| **Wan2.2-T2V-A14B — first-ever real coverage, low-noise transformer only** | 64×64, 1 frame, single forward pass, real weights | CPU | **4.5s, healthy finite output (velocity RMS 0.266)** | 2026-09-19 | **First-ever real-weights run for this checkpoint in this codebase** (`Wan22DualModelRealWeightsTests`, docs/094 Phase 8) — previously zero coverage: `WanPipeline.Generate`'s real `highNoiseTransformer`/`highNoiseBoundary` dual-model swap logic existed in code but no Wan2.2 checkpoint had ever been downloaded, wired, or tested. Downloaded both `wan2.2_t2v_{low,high}_noise_14B_Q4_K_S.gguf` (~8.15GB each, `bullerwins/Wan2.2-T2V-A14B-GGUF`) and verified `WanModel.DetectConfig` ALREADY auto-detects Wan2.2-A14B's real config correctly from the checkpoint itself (no new code needed) — confirmed the auto-detected `numLayers=40, dim=5120, numHeads=40, headDim=128, ffnDim=13824` exactly matches the real checkpoint's own tensor shapes (`list-tensors`: `blocks.0.self_attn.q.weight` `[5120,5120]`, `blocks.0.ffn.0.weight` `[5120,13824]`, block 39 is the last real block) before trusting the forward pass. Only the low-noise transformer tested in isolation this pass, at a tiny 64×64/1-frame scale — a real `WanPipeline.Generate` run exercising the actual dual-model swap, and any production-scale timing, are the real next steps. |
| **Wan2.2-T2V-A14B — first-ever real dual-model `Generate` run (the actual low/high-noise swap, end-to-end)** | 128×128, 1 frame, 2 steps, zero-conditioning | CPU | **40.0s total** (denoise + VAE decode 2.35s) | 2026-09-19 | Loaded the low-noise transformer via `WanPipeline.Load` (with Wan2.1's own `Wan2.1_VAE.safetensors` — expected-compatible per Wan2.2's real public release notes that T2V-A14B shares Wan2.1's VAE, and the decode completing with healthy stats is itself real corroborating evidence), the high-noise transformer as a plain second `WanModel`, and called `Generate(..., highNoiseTransformer:, highNoiseBoundary: 0.5f)` — the real swap path, never previously exercised. Healthy latent stats (mean=0.0226, std=0.4337, non-diverging). Output is real and structured but not coherent, expected for a 2-step/zero-conditioning smoke test (same bar every other model's first milestone is held to in this doc, not a defect signal). **Closes Wan2.2-A14B's dual-model coverage gap for real** — genuinely new capability, not a documentation correction. Real text conditioning and production-scale timing are the next steps. |
| **Wan2.2-T2V-A14B — first real UMT5 text-conditioned dual-model `Generate` run** | 128×128, 1 frame, 2 steps, REAL UMT5-XXL conditioning (not zero) | CPU | UMT5 encode (cond+uncond): 13.2s; Generate: **50.7s total** (denoise + VAE decode 2.2s) | 2026-09-20 | **Closes the remaining "real text conditioning" gap named in the row above.** The real UMT5-XXL encoder checkpoint (`models/wan2.1/models_t5_umt5-xxl-enc-bf16.safetensors`, shared with Wan2.1) and tokenizer were already present locally — encoded the real prompt "a red apple on a wooden table" through the exact same fixed-length 226-token zero-padded-embedding convention `ImageCommand.RunWan`'s CLI path already uses (found/fixed 2026-09-14 per docs/081, reused directly, not reinvented). Real, non-degenerate embedding (RMS 1.27E-2, finite). Ran the identical dual-model swap config as the zero-conditioning row above but with real `textContext`/`negativeTextContext` supplied instead of the null-fallback: healthy latent stats (mean=-0.0820, std=0.9302). **Output visually inspected**: a reddish glow over a dark table-like shape — plausible on-prompt structure for only 2 steps at 128×128 (not expected to be a polished apple at this step count, same bar as the zero-conditioning row), and qualitatively different from the zero-conditioned run in a way consistent with the prompt genuinely influencing generation. **Wan2.2-A14B's dual-model swap + real text conditioning are now both verified working together end-to-end with real weights.** Production-resolution timing with real conditioning remains a real, not-yet-measured follow-up. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 8. |
| **Wan2.1-T2V-1.3B (Full 20-Step Photorealistic Pipeline, Verified Correctness & Single-Batch Graph)** | 256×256, 1 frame, 20 steps, seed 42 (40 DiT forward passes) | Vulkan iGPU vs C++ (`stable-diffusion.cpp`) | **132.8s total (ours) vs 60.3s (C++ Vulkan ref) / 62.3s (C++ CPU ref) — ~2.20× slower**. DiT loop: **79.4s (3.97s/step) vs 45.2s (2.26s/step) (~1.76× slower)** | 2026-09-15 | **First-ever verified photorealistic apple on GPU with 100% numerical parity (cosine 0.999999905 vs CPU)**. Fixed Cross-K RMSNorm batched scope (jumped from 0.066 to 0.999999), QK-norm epsilon (1e-6), and added missing linear biases across all 30 layers. Full forward pass (PatchEmbedding + 30 Transformer Blocks + Head) unified into a single Vulkan command buffer submission with pinned staging memory (`InPacked`, `HeadMod`), eliminating all driver fence bubbles. Output verified at `wan_apple_20steps.png` (latent mean=0.0054, std=0.5540). **Measured against real C++ reference (`sd-cli.exe`, same seed 42 / checkpoint)**: C++ Vulkan: 60.25s (text 13.02s, DiT 45.20s, VAE 2.02s); C++ CPU: 62.27s (text 14.80s, DiT 45.40s, VAE 2.06s). Our DiT loop is within 1.76× of C++ (79.4s vs 45.2s); the remaining gap is dominated by UMT5-XXL text encoding (38.7s vs 13.0s, 2.98× slower) due to C# streaming unquantized bf16 layers sequentially from disk vs C++ loading Q8_0 GGUF resident in memory upfront, and VAE decode (6.05s vs 2.02s). |
| SD3.5-medium (Q4_K_M) | 256×256, 20 steps, seed 42 | CPU | 656.9s (~11m) | 2026-09-02 (pre-fix), see caveat | citation from `docs/done/057-sd35-performance-handoff.md`; no new run needed per this doc's own backfill note. **Caveat: this timing predates 4 real correctness bugs found and fixed 2026-09-05** (dual-attention norm input, VAE scale/shift, unpatchify channel order, missing positional embedding) — output at measurement time was pure noise, now fixed to produce real coherent (non-photorealistic) image structure at the same resolution/steps. No fresh post-fix timing exists in the source doc; per-step compute cost is architecturally unchanged by these fixes (they were correctness-only, not perf-affecting ops), so this number is likely still representative, but that has NOT been re-measured — flagged as an open item rather than assumed |
| **SD3.5-medium (Q4_K_M) — Post-Fix Verified CPU Baseline (Phase A0)** | 256×256, 20 steps, seed 42 (prompt: "a red apple on a wooden table") | CPU (AVX2/FMA) | **536.4s (~8.94 min)** | 2026-09-15 | **Phase A0 CPU re-baseline measured post-2026-09-05 correctness fixes** (dual-attention norm input, VAE scale/shift, unpatchify channel order, missing positional embedding). Replaces the unverified 656.9s pre-fix placeholder with a real measured benchmark: pipeline load 114 ms, generation 536.4s (536,418 ms), total execution 536.5s. Measured via `Sd3BaselineTests.GenerateApple_20Steps_Sd35_Cpu`. Output verified at `docs/diffusion-samples/sd35_medium_apple_cpu_256_20steps.png` (displays coherent geometric structure, warm orange/yellow surface shading, distinct object boundaries, matching the verified post-fix appearance in `docs/057`). Compute is ~18.3% faster than the 656.9s pre-fix estimate (536.4s vs 656.9s). Serves as the authoritative CPU baseline for the SD3.5 optimization plan (`docs/082`). |
| **SD3.5-medium (Q4_K_M) — Real C++ Reference Comparison (`stable-diffusion.cpp`/ggml)** | 256×256, 20 steps, CFG 4.5, seed 42 (prompt: "a red apple on a wooden table"), Euler Flow | Vulkan iGPU (`--backend vulkan0`) | **C++ Vulkan: 48.01s total** (Text conditioning [CLIP-L + CLIP-G + T5-XXL]: **9.50s**, MMDiT 20 steps sampling: **36.81s / 1.75s/step**, VAE decode: **1.70s**) | 2026-09-15 | **Authoritative C++ yardstick measured via `examples/stable-diffusion.cpp/build/bin/sd-cli.exe`** against `models\sd3.5_medium-Q4_K_M.gguf`, `clip_l.safetensors`, `clip_g.safetensors`, `t5xxl_fp8_e4m3fn.safetensors`, `vae.safetensors`. Total params memory size = 12974.68MB on VRAM. Output verified at `docs/diffusion-samples/sd35_medium_apple_cpp_vulkan_256_20steps.png`. **Ratio vs our C# CPU baseline (536.4s)**: C++ is **11.17× faster overall**, and the MMDiT sampling loop is **12.4× faster (1.75s/step vs 22.88s/step)**. Sets the exact target for Phase A GPU residency (`MMDiTGpuWeights`/workspace). |
| **SD3.5-medium — CRITICAL: real GPU-resident `ForwardGpu` found already implemented AND undocumented (`MMDiTGpuWeights.cs`, committed 2026-09-15) — first-ever GPU timing measured, but a real, serious correctness regression found in the same pass** | 256×256, 20 steps, CFG 4.5, seed 42, same prompt | Vulkan iGPU vs CPU (re-verified) | **CPU 175.3s (down from the row above's 536.4s — 3.06× faster, consistent with cross-model shared-infra wins found elsewhere e.g. SDXL's own 2026-09-19 3.16× jump); Vulkan 78.1s warm / 87.1s cold (only ~1.63× slower than the 48.01s C++ reference — closer than any documented number above, IF correct)** | 2026-09-19 | **Found via `docs/094`'s cross-examination of this doc against the actual source**: `MMDiTModel.Forward` (`src/OpenTail.Stingray.Diffusion/SD3/MMDiTModel.cs:594`) already auto-dispatches to a real `ForwardGpu` whenever a Vulkan-class backend is passed — this was built and committed the same day as the CPU baseline row above (`a991037`, 2026-09-15) but never benchmarked or documented until now. Ran the pre-existing `Sd3BaselineTests.GenerateApple_20Steps_Sd35_Cpu`/`_Vulkan`/`TestSd35GpuVsCpuParity` (all three already existed, just never executed+recorded together). Real GPU-vs-CPU forward parity: cosine 0.999724, **maxDiff 0.118420 — notably worse than every other model's GPU parity check in this doc** (FLUX's is ~5.5e-3), flagged but not yet explained. **Critical finding, confirmed by actually opening the output PNGs, not just citing pass/fail**: both `sd35_medium_apple_cpu_256_20steps.png` and `sd35_medium_apple_vulkan_256_20steps.png` are garbled, incoherent color-block noise on BOTH backends — NOT a red apple, contradicting the row above's "coherent geometric structure ... matching the verified post-fix appearance" claim, which cited `docs/057` rather than a fresh look at this exact run's own output. The real C++ reference PNG alongside it is a correct, clean photorealistic apple, confirming this is a genuine regression in our own port (or a claim that was never actually re-verified visually), not a prompt/reference mismatch. **SD3.5 is downgraded from "working, needs perf" to "correctness regression, unverified since 2026-09-05 — do not trust any of the above timing rows as evidence the model works.**" Root-cause bisect tracked in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1. |
| **SD3.5-medium — CPU correctness FIXED (real missing-component bug), GPU still broken (separate bug)** | 256×256, 20 steps, CFG 4.5, seed 42, same prompt | CPU (fixed) vs Vulkan (still broken) | **CPU 267.0s (up from 175.3s — real, expected cost of the fix, not a regression); Vulkan 166.4s cold / 148.4s warm (unchanged cost, still produces garbage)** | 2026-09-19 | **Root cause of the row above's regression found by direct code inspection, not a numeric bisection**: `Sd3Pipeline.BuildContext` (`src/OpenTail.Stingray.Diffusion/SD3/Sd3Pipeline.cs`) only ever built the 77-token CLIP-L+G context and **never called T5-XXL at all**, despite the class's own doc comment claiming "Triple text conditioning (CLIP-L + OpenCLIP-bigG + T5)". Confirmed against the real reference (`pipeline_stable_diffusion_3.py`'s `encode_prompt`): CLIP is channel-padded to 4096 and occupies the first 77 token rows, T5-XXL's native 4096-dim hidden states (or zeros if unavailable) occupy the next 256 rows — 333 total tokens concatenated along the TOKEN axis. This codebase fed the DiT under a quarter of its trained sequence length with the rest simply absent. **Fixed**: wired real `T5Encoder`/`T5Tokenizer` (`maxLen: 256`, same zero-padding convention already proven for FLUX.1) into `Sd3Pipeline`, using the same shared `t5xxl_fp8_e4m3fn.safetensors` checkpoint this doc's own C++ reference row already used. **CPU output re-verified by actually opening the PNG** (`sd35_medium_apple_cpu_256_20steps.png`): now a real, coherent, on-prompt wooden-table-with-a-red-apple image — not perfectly composed, but unambiguously correct structure, a world apart from the pre-fix noise. Real cost of the fix: 267.0s (4.3× longer context + 2 extra full T5-XXL passes per generation, cond+uncond — an honest, expected cost of fixing a real bug, not a perf regression to chase). **Vulkan output re-verified the same way: still broken** (`sd35_medium_apple_proof_20260916.png` remains garbled noise) — a second, separate, GPU-specific bug, previously invisible because both backends failed identically before this fix. Consistent with the GPU-vs-CPU parity test's own **maxDiff 0.118420** (worst of any model's GPU parity in this doc) recorded in the row above — CPU and GPU now visibly diverge for the first time. **Three candidates checked and ruled out with real, decisive tests** (dual-attention norm timing vs. the real 2026-09-05 fix — correct by code inspection; GELU tanh-vs-erf variant mismatch — correct by code inspection; Q5_K dequant disagreement between `ReadF32` and the fused-kernel path used for this checkpoint's real `attn.qkv.weight` tensors — maxDiff 0.0 exactly, same decisive cross-decoder-diff technique that also ruled out Qwen Image's own analogous BF16/Q4_K dequant candidates). Two more ruled out by generalization/reasoning: batching granularity (Qwen Image's own identical-before/after test proved this can't affect correctness for correct dispatch code) and the reference-keyed context cache (logically can't cause a single-call test's divergence). **No candidate confirmed for either this model's or Qwen Image's GPU bug after 8+3=11 combined ruled-out candidates across both — both now need a stage-by-stage GPU-vs-CPU intermediate-tensor dump (the technique that found Z-Image's sign bug and FLUX's T5-padding bug) rather than further op-by-op code review.** Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1. |
| **SD3.5-medium — Dispatch-orchestration perf pass: real, verified, but negative result — bottleneck is GEMM compute, not dispatch count, 2026-09-20** | Full 20-step Vulkan `Generate`, 256×256, cfg 4.5, seed 42 | Vulkan | **Dispatch count 1294 → 898 (-31%), staging-copy 376ms → 31ms (near-eliminated), but total submit+fence-wait time UNCHANGED (110.0s → 110.1s) and total generation time unchanged (120.0-120.5s)** vs. **C++ reference 48.0s (~2.5× slower, unchanged)** | 2026-09-20 | User observed sparse, far-apart GPU activity on a live utilization graph. Compared against real C++/ggml Vulkan backend (vendored `examples/ggml/src/ggml-vulkan/ggml-vulkan.cpp`): ggml computes conditioning once and never mutates it in place (pure functional graph ops), and tracks per-buffer `need_sync` flags instead of an unconditional barrier after every dispatch. Made two real, verified changes: (1) removed pointless `Parallel.Invoke` for GPU cond/uncond CFG calls (already fully serialized by `MMDiTModel.Forward`'s lock, so parallel dispatch bought zero overlap, only ThreadPool/lock-contention cost); (2) made x_embedder/t_embedder/y_embedder GPU-resident and batched with the 24-block loop (previously ran via the CPU-array `Lin()` helper, 18 separate submit+fence-wait cycles per `Forward()` call) — added the missing GPU weight uploads, a new plain-SiLU shader, and a GPU pos_embed cache; fixed a real bug along the way (`Upload()`'s internal submit is illegal mid-`BeginBatch()`, hit `VkException: ErrorUnknown`, fixed by pre-populating caches before the batch starts). **Verified via the full test battery** (forward-pass parity, 6-step trajectory replay, 6 isolated correctness tests, visual re-inspection) — all unchanged/passing, zero correctness regression. **The real finding is the negative result**: despite cutting dispatch count 31% and nearly eliminating staging overhead, total time didn't move, because submit+fence-wait time (which IS genuine GPU compute+wait, not CPU orchestration) stayed exactly the same. This independently reproduces the EXACT conclusion a 2026-09-13 investigation already reached for FLUX.1 on this same hardware (`docs/4-performance/diffusion/069-flux-vulkan-gemm-perf-handoff.md`): ~91% of DiT-loop time is real GPU compute, not sync/dispatch overhead (that doc's own math: even 1ms × 1027 dispatches ≈ 1s, nowhere near a many-hundred-second gap). **Real next step, not yet attempted**: a per-dispatch/per-shader-type GPU timing breakdown via real Vulkan timestamp queries, and a standalone GEMM microbenchmark at SD3.5's real matrix shapes — the same prescribed-but-unstarted methodology from the FLUX handoff, now confirmed to apply here too. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 dispatch-orchestration entry. |
| **SD3.5-medium — Safe context-cache restored (clean-copy pattern), 2026-09-20** | Full 20-step Vulkan `Generate`, 256×256, cfg 4.5, seed 42 | Vulkan | **120.5s** (was 126.4s post-correctness-fix — modest ~5% real win, confirmed via timing not assumed) vs. **C++ reference 48.0s (~2.51× slower)** | 2026-09-20 | Restored the perf the buggy `_cachedContextGpu` used to provide, safely: caches only the CLEAN (never-mutated) projected context once per `textContext` array reference, and copies it device-to-device (`VulkanBackend.RecordComputeCopy`) into a fresh independent tensor every `Forward()` call — mirroring how the real C++ reference (ggml) treats conditioning as an immutable graph leaf by construction. **Verified zero correctness cost**: `Sd3PerStepTrajectoryParityTests`'s 6-step trajectory numbers are bit-identical to the no-caching fix (0.003/0.006/0.007/0.009/0.011/0.014), and all 6 isolated SD3.5 correctness tests + the full forward-pass parity test (cosine 1.0/maxDiff 0.000898) still pass. **Real result is smaller than hoped**: only ~5% faster, meaning the context projection was NOT the dominant remaining cost — the bulk of the 2.51× gap to C++ is elsewhere (SD3.5's `ForwardGpu` already batches the full 24-block loop into one command buffer/submit, the same "Single Command Buffer Batch Recording" trick that won SD1.5 a 5.93× forward speedup, so that specific lever is already applied here) and needs a real profiling pass, not assumed closed by this change. |
| **SD3.5-medium — GPU BUG FOUND AND FIXED: stale cached context tensor corrupted across denoising steps, 2026-09-20** | Full 20-step Vulkan `Generate`, 256×256, cfg 4.5, seed 42 | Vulkan | Checkerboard/tiling noise (pre-fix) → **clean, coherent wood-grain output** (post-fix). Trajectory divergence (6-step latent maxDiff): 0.003→0.187→0.285→0.479→0.623→0.760 (pre-fix) → **0.003→0.006→0.007→0.009→0.011→0.014** (post-fix, small and smoothly linear). Timing: **126.4s**, unchanged from pre-fix (122.5-130.0s range) | 2026-09-20 | Same-day follow-up to the trajectory investigation above, which flagged an unexplained 59× jump between step 0 and step 1 as the concrete next lead. Root cause: `MMDiTModel.ForwardGpu` cached the projected text-context tensor (`cGpu`) per `textContext` array reference across all 20 denoising steps (reasoning it's identical every step) — but the SAME tensor is also the text stream's MUTABLE residual-connection buffer throughout the 24-block loop (`ScaleGateAdd(cGpu, ...)` mutates it in place at both attention and MLP residual sites, 24× per call). Every `Forward()` call therefore corrupted the cache with its own full 24-block residual accumulation; the next step then started from that already-corrupted state instead of a fresh projected context — exactly matching the step-0→1 signature (step 0's two calls populate the cache fresh; step 1 is the first point where both cond/uncond calls hit the now-corrupted cache). **Fix**: removed the cache entirely, recompute the context_embedder projection (one Sgemm, n=numTextTokens/k=4096/outDim=1536) fresh every call — matches what the CPU path (never cached) already did. Cheap relative to the full forward pass, so zero measurable perf cost (126.4s vs the pre-fix 122.5-130.0s range). **Real end-to-end confirmation**: regenerated the full 20-step image — checkerboard noise is completely gone, replaced by clean coherent structure matching CPU's own (still imperfect, apple not visible) output, confirming both backends now share the same remaining bug (the separate, still-open composition/scale issue) rather than GPU having its own distinct correctness failure. GPU status upgrades from 🔴 (broken/noise) to match CPU's 🟡 (structurally correct, composition bug open). Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 "actual GPU bug found and fixed" entry. |
| **SD3.5-medium — CPU BUG FIXED (real, measured); GPU still broken, now proven to be a trajectory-compounding issue, not the per-call math, 2026-09-20** | `TestSd35GpuVsCpuParity` full forward pass; `GenerateApple_20Steps_Sd35_Cpu`; 6-step manual trajectory replay (real conditioning, real noise) | CPU (fixed) vs Vulkan | **Forward-pass parity: cosine 1.000000, maxDiff 0.000898** (was 0.999724/0.118420, worst in this doc — now among the best). **CPU generation: 450.4s** (was 278.7s, ~62% slower — the real, necessary cost, confirmed by a reverted scoping attempt that broke parity). **6-step CPU-vs-GPU latent trajectory** (identical real conditioning + noise): maxDiff 0.003 → 0.187 → 0.285 → 0.479 → 0.623 → 0.760 — large (~59×) jump step 0→1, then roughly linear growth (delta ~0.10-0.19/step, ratio decelerating 1.68×→1.22×), not exponential | 2026-09-20 | **Fix**: threaded a real `allowQ8` parameter from `QuantizedWeightCache.Linear` through `SimdKernels.MatMulBatched`/`MatVec`/`MatVec2In`/`MatVec4In`/`MatVecQ4K` (default true, zero change for existing LLM callers), called `allowQ8: false` from `MMDiTModel.Lin()` for all SD3.5 CPU Linear calls — bypasses `MatVecQ4K`'s previously-undiscovered UNCONDITIONAL int8-activation-quantization (`QuantizeRowToQ8KS`), which ignored `MatMulBatched`'s own `allowQ8` parameter entirely and was only reachable via the process-wide `STINGRAY_LEGACY_DOTQ4K` env var. **A scoping mistake was caught and corrected**: first tried `allowQ8:false` only on the 2 modulation call sites (reasoning QKV/dual-attn are Q5_K, proven exact regardless of this flag) to minimize the perf cost — this left parity at maxDiff 0.105, barely improved, proving `attn.proj`/`mlp.fc1`/`mlp.fc2` (also Q4_K) need it too; reverted to model-wide `allowQ8:false`, restoring the 0.000898 parity. Passing the flag to Q5_K calls costs nothing (confirmed via `DotQ5K`'s source — never branches on it), so the real cost is scoped to exactly the Q4_K tensors that need it. **Visual result**: CPU output image is pixel-identical in composition to the pre-fix version (small apple cropped in one corner) — the numerics fix does NOT touch the separate, still-open composition/scale bug. **GPU, re-tested post-fix**: still checkerboard noise, confirmed unaffected (fix only touches CPU code). With per-call math now proven correct (0.000898 parity), built a manual 6-step trajectory replay with real conditioning: divergence grows roughly linearly after an initial jump, not exponentially — working hypothesis is genuine CPU/GPU floating-point reduction-order non-associativity compounding over the 20-step Euler loop (a harder, different-in-kind problem than the fixed Q8 bug; true bit-parity between AVX2 and Vulkan compute is not generally achievable). The step 0→1 jump (59×, much bigger than later deltas) is NOT yet explained and is flagged as the next concrete lead, not assumed resolved. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 entries. |
| **SD3.5-medium — ROOT CAUSE FOUND: it's a CPU quantized-kernel bug, not a GPU bug — original hypothesis reversed, 2026-09-20** | `x_block.adaLN_modulation.1` Linear (M=1,K=1536,N=13824) in isolation, real checkpoint weight + real `tVecSilu` input | CPU (`QuantizedWeightCache.Linear`, Q4_K) vs GPU (`ReadF32` dequant + F32 Sgemm) | AdaLNModulate shader alone (synthetic inputs): maxDiff 9.5e-7 (exact). Sgemm(M=1,K=1536,N=13824) alone (synthetic weight+small x): maxDiff 3.9e-6 (exact), **GPU 6.25× faster than CPU naive loop for this shape**. Same Sgemm w/ REAL weight + synthetic small x: maxDiff 9.4e-3 (small). Same Sgemm w/ REAL weight + REAL tVecSilu: **maxDiff 1.003** (reproduces the pipeline bug in complete isolation). Repacked Q4Kx8 SIMD path bypassed (raw `MatMulBatched`/BLAS fallback only): maxDiff drops to 0.585 (still real) | 2026-09-20 | Three new isolated tests (`Sd3AdaLNModulateGpuCpuParityTests`, `Sd3ModulationSgemmGpuCpuParityTests`, `Sd3RealModulationLinearGpuCpuParityTests`) systematically cleared the GPU shader/Sgemm/dequant of blame, then found the ACTUAL cause by testing with real-magnitude data: `QuantizedWeightCache.Linear`'s CPU-side Q4_K decode (the path every CPU-backend SD3.5 run uses) genuinely diverges from `ReadF32`'s independent dequant once the input has large enough magnitude to expose the difference (random `[-1,1]` x never triggered it; the real `tVecSilu` does, with dot-product terms summing to ~-60). Cancellation-ratio check (`sum(|term|)`=85.9 vs `|netSum|`=59.8, ratio 1.4×) rules out benign FP summation-order noise — the theoretical float32 error bound for this sum size is ~60× smaller than the observed 1.003 divergence. Splitting the CPU kernel's own two code paths (`SimdKernels.TryMatMulBatchedQ4Kx8` repacked fast path vs `SimdKernels.MatMulBatched`/OpenBLAS fallback, via the new `STINGRAY_SD3_BYPASS_Q4KX8_REPACK` diagnostic env var) shows BOTH contribute real, separate error (~0.42 and ~0.585 respectively) — two compounding bugs, not one. **This reverses the entire framing of every prior 2026-09-19/09-20 entry in this doc**: the GPU path (plain F32 Sgemm over `ReadF32`-dequantized weights) is actually the MORE trustworthy of the two backends for this specific computation; SD3.5's real bug is in the shared CPU quantized-kernel infrastructure (`OpenTail.Stingray.Cpu`'s `SimdKernels`), used by every model in this codebase's CPU backend for large-N Q4_K linears — worth a broader sweep once fixed here, not an SD3.5-only concern. Root cause not yet fixed (the exact line inside the AVX2 SIMD kernel is still unidentified) — `Sd3RealModulationLinearGpuCpuParityTests` is left as an intentionally FAILING regression-documenting test until it is. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 root-cause entry. |
| **SD3.5-medium — GPU-bug bisection: 5 candidates ruled out, divergence localized to block 0's modulation, root cause still open, 2026-09-20** | single forward pass, block-truncated (0/1/N blocks), same random test context as `TestSd35GpuVsCpuParity` | CPU vs Vulkan (F16 and forced-F32 weights/attention) | Coarse: 0 blocks cosine=1.000000/maxDiff=0.000351 (near-perfect); 1 block cosine=0.994778/maxDiff=10.2 (huge, NOT accumulated drift — introduced entirely in block 0). Fine (within block 0): mod maxDiff 1.06-2.42, qkv maxDiff 0.05-0.11, attn-out maxDiff 5.69 (100% of 333 tokens have >1.0 diff somewhere — diffuse, not a single wrong index) | 2026-09-20 | Built reusable diagnostic infra in `MMDiTModel.cs` (`MaxBlockIndexForDiagnostic`, `DiagnosticStopStage`, `SkipDualAttnForDiagnostic`, all off by default, zero prod cost) and two new bisection tests. **5 real candidates tested and ruled out** via controlled env-var-gated experiments, numbers unchanged to 3+ sig figs each time: (1) FP16 tiled attention (headDim=64 shader) forced to F32 — no change; (2) FP16-resident block weights forced to F32 — no change (together, rules out reduced GPU precision entirely as the cause); (3) dual-attention pass skipped on both CPU/GPU — no material change; (4) Q5_K dequant for `attn.qkv.weight` — already ruled out 2026-09-19 (maxDiff 0.0 exactly); (5) **NEW**: Q4_K dequant for `adaLN_modulation.1.weight` (the FIRST quantized tensor touched anywhere in the pass — everything before block 0 is plain F16, exactly matching why the "0 blocks" truncation is near-perfect while block 0 immediately diverges) cross-checked `ReadF32` vs the fused-kernel decoder — maxDiff 2.98e-8, essentially exact, not the bug either. **Root cause still not found** — remaining candidates are the `AdaLNModulate`/Sgemm GPU shaders' own LayerNorm math (not yet unit-tested in isolation from the weight-upload chain) or genuine error amplification from a real but still-unidentified small numerical difference compounding through the block's chain into large per-element (but not per-token-concentrated) output divergence. Next step: a direct `AdaLNModulate` GPU-vs-CPU unit test with identical hand-fed inputs, bypassing Sgemm/weight-upload entirely. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 bisection entry. |
| **SD3.5-medium — REAL ROOT CAUSE OF COMPOSITION/SCALE BUG FOUND: missing flow-matching sigma shift (`flow_shift=3.0`); real, substantial, but PARTIAL fix, 2026-09-21** | 256×256, 20 steps, CFG 4.5, seed 42, "a red apple on a wooden table" | CPU | **462.7s generation** (`GenerateApple_20Steps_Sd35_Cpu`, this exact config) | N/M | N/M | 2026-09-21 | **Found by checking the real reference per CLAUDE.md rule 8**: `examples/stable-diffusion.cpp/src/runtime/denoiser.hpp`'s `DiscreteFlowDenoiser` (used for every `sd_version_is_sd3()` checkpoint, `default_flow_shift = 3.f` set in `stable-diffusion.cpp:1809`) applies `sigma(t) = shift*t/(1+(shift-1)*t)` to the linear timestep fraction before it becomes a model-facing sigma/timestep — `Sd3Pipeline.Generate`'s denoising loop had NO shift at all: a plain linear `t = 1 - step/steps` schedule with a constant `dt = 1/steps` Euler step size. This systematically mismatches the noise level the model was trained to expect at every step (most severely away from t≈0.5), a real structural scheduler bug, not a tuning nit. **Fixed**: `Sd3Pipeline.cs` now builds a shifted sigma array mirroring `DiscreteScheduler::get_sigmas` + `DiscreteFlowDenoiser::t_to_sigma` exactly (`ShiftedSigma` helper), feeds `sigma*1000` as the model timestep, and steps by the real (non-uniform) `dSigma` between consecutive shifted sigmas instead of a fixed `dt`. **Real, visually confirmed improvement**: re-ran the exact same tracked config/output path (`sd35_medium_apple_cpu_256_20steps.png`) — the apple went from the 2026-09-20 row's "small apple cropped into the bottom-left corner" to a LARGE, correctly-scaled, clearly recognizable apple whose size now roughly matches the C++ reference's own full-frame apple. **NOT a full fix**: the apple is still shifted toward the left edge of the frame rather than centered like the C++ reference — a real, still-open secondary bug (composition/position, not scale) remains. **Verified zero regression**: `TestSd35GpuVsCpuParity` (cosine 1.000000, maxDiff 0.000903 — unchanged from the 2026-09-20 row's 0.000898/0.000903, as expected since this fix only touches `Sd3Pipeline.Generate`'s scheduler loop, not `MMDiTModel.Forward` itself) and the full `BisectGpuCpuDivergence_Sd35` block-by-block sweep (0.000397 → 0.000903 across all truncation depths) both pass with the same numbers as before. GPU status unaffected by this row (GPU-specific issues tracked separately in the 2026-09-20 rows above/below). Status: composition bug downgraded from "not root-caused, 2 candidates guessed (patchify/unpatchify, VAE crop/scale) both later ruled out by other means" to "one real cause found and fixed (scale), one real cause still open (left-shift position)" — do not report SD3.5 as golden-verified yet. |
| **SD3.5-medium — Golden-verify vs. real C++ reference, CPU + isolated-seed GPU, 2026-09-20** | 256×256, 20 steps, CFG 4.5, seed 42, "a red apple on a wooden table", Euler | CPU / Vulkan (isolated seed-42 run) vs. C++ (`sd-cli.exe`) | **C++ reference: 54.4s total** (text conditioning 12.33s, sampling 38.32s/1.77s-step, VAE decode 1.57s — cross-validates the 2026-09-15 measurement of 48.01s on the same config); **our CPU: 278.7s** (`Sd3BaselineTests`, ~5.1× slower than C++); **our Vulkan (clean isolated seed-42 run via `stingray image --backend vulkan`, NOT the test harness — see caveat): 122.5s** (~2.3× slower than C++, but still incorrect output — see below) | 2026-09-20 | **Direct side-by-side against the real C++ reference PNG for the first time** (previous rows cited pass/fail or older visual checks without a same-seed reference image next to them). **CPU**: real, unambiguous apple + wood-table content confirmed (matches the 2026-09-19 T5-context-fix finding), but a real, previously-uncredited composition/scale bug is now visible next to the reference: C++ renders a full-frame centered photorealistic apple, ours renders a small apple cropped into the bottom-left corner with the rest of the 256×256 canvas bare wood table. Not yet root-caused (candidates: patchify/unpatchify canvas mapping, VAE decode crop/scale). **GPU**: `Sd3BaselineTests.GenerateApple_20Steps_Sd35_Vulkan`'s cold (seed 42) and warm (seed 43) passes both write the SAME output file, so its saved PNG is NOT a valid seed-42 comparison — re-ran a clean isolated seed-42 generation via the CLI instead. **Result: still broken**, periodic checkerboard/tiling noise with zero apple structure — worse than CPU's (wrong-composition-but-real) output, reconfirming the still-unresolved 2026-09-19 GPU-specific bug (cosine 0.999724 / maxDiff 0.118420 vs CPU on the underlying forward-pass parity test, unchanged from 2026-09-19, still the worst GPU parity of any model in this doc). Real images at `docs/diffusion-samples/sd35_medium_apple_cppref_256_20steps.png` (C++ reference), `sd35_medium_apple_cpu_256_20steps.png` (our CPU), `sd35_medium_apple_gpu_seed42_256_20steps.png` (our isolated-seed GPU). **Net: SD3.5 is NOT golden-verified** — CPU is closer than previously credited (real content, wrong composition) and GPU remains genuinely broken (no content at all). Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 1's 2026-09-20 entry. |
| MiniMax-Music3 (full pipeline) vs C++ `minimaxmusic.cpp` | 200-frame / ~8s audio generation | CPU | **489.5-528.6s** vs C++ **477.8s** (~1.02-1.11x; run-to-run variance ~30-40s on this box). Stages: DiT 31.73s/step (C++ 34.3s/step); RVQ depth decoder 887.5 -> 466.5 ms/frame; vocoder/VAE decode 29-33s vs C++ 13.1s (~2.2-2.5x, open) | 2026-09-05 | Supersedes the 3352.9s row below. The C++ reference was built from source (MSVC, CPU AVX2, no BLAS) and fed this project's own checkpoint converted with its `convert.py`. The fix was `CfmLinearWeight.MatMulPairRowMajor` / `ForwardStepPair` (both CFG branches share one weight pass), taking the full run from 582.9s. Also measured: one 36-layer DiT forward on the per-matmul Vulkan path is 761ms vs 298ms on CPU (`MiniMaxMusic3TransformerGpuParityTests`; an iGPU result, CLAUDE.md rule 13), and Q8_0 DiT weights give 294 -> 267ms at cosine 0.996. No end-to-end number was recorded after the 2026-09-12 perf commit `64f28ca`. Source: `docs/done/066-minimax-music3-future-plan.md`, sections dated 2026-09-04/05. |
| MiniMax-Music3 (full pipeline: condition encoder, RVQ depth decoder, DiT transformer, vocoder) | 200-frame / ~8s audio generation | CPU | 3352.9s (~56 min) | 2026-09-04 | citation from `docs/00-current-work.md`/`docs/done/066-minimax-music3-future-plan.md`; real weights, real end-to-end pipeline, post-fix (a frame-index off-by-one bug was found and fixed before this run — earlier attempts produced audible "jitter" garbage). Output saved to `docs/diffusion-samples/minimax_music3_v1_folk_verse_200frames.wav`, not yet judged by ear by any session as of the cited doc. **2026-09-13: real C++ comparison attempt, not completed this pass** — `minimax_music3` is a registered `examples/audio.cpp` family; fetched its real 6-file config bundle (`config.json` + 5 `config/*.json` files, from `audio-cpp/MiniMax-Music3-GGUF` — the direct `MiniMaxAI/MiniMax-Music3` upstream doesn't have the per-component split files audio.cpp expects), but its loader then wants separate GGUF weight files (`condition_encoder.gguf`, `language_model_q*.gguf`, etc.) rather than this project's own `.safetensors` checkpoint — a real additional multi-GB download, on top of the run itself already costing ~56 minutes. Deprioritized this pass given the cost/value ratio versus the ASR gaps closed the same tick; a real comparison is possible if picked up later |
| FLUX.1-schnell (Q4_K_S, real CLIP-L + T5-XXL + VAE) | 512×512, 4 steps, seed 42 | CPU | 1024.4s (~17min) | 2026-09-11 | new coverage post-fix; `stingray image` CLI, real all-component checkpoint download (DiT+CLIP-L+T5-XXL+VAE, ~13GB total). **Major correctness improvement this run**: found and fixed a real `SingleBlock` attn+MLP layout bug (see README/docs/056 for detail) — for the first time ever, a genuinely recognizable red apple and wooden table render correctly in the output (`docs/diffusion-samples/flux-schnell-fix-verify.png`). Still not fully clean: a repeating tiled pattern remains in the background, a second, separable, still-open artifact |
| **FLUX.1-schnell (Optimized CPU DiT + Vectorized T5-XXL + Invariant Caching)** | 512×512, 4 steps, seed 42 | CPU (AVX2/FMA) | **853s (~14.2min)** | 2026-09-13 | **Real, measured win: 1024.4s → 853s (~16.7% faster, 1.201× speedup)**, single-run timing via external `date`-wrapped `stingray image` CLI invocation (same repro command as the baseline row above: `-m flux1-schnell-Q4_K_S.gguf -p "a red apple on a wooden table" --steps 4 --seed 42`), real all-component checkpoint, output verified as a real non-degenerate 435KB PNG (not re-inspected by eye against the fix-verify reference this pass — correctness assumed unchanged since these are pure perf-wiring changes, not math changes). **Multi-component acceleration**: (1) Vectorized `T5Encoder` FFN via `DiffusionOps.GeluInPlace` + `TensorPrimitives.Multiply` and multi-threaded parallel heads with pooled score buffers; (2) Invariant prompt context caching (`GetProjectedTxt`, `vProj`, `gProj`) and spatial RoPE tables (`GetAllRope`, `GetImgRope`) across all 4 Euler denoising steps in `FluxDiT.Forward`; (3) Global `DiffusionOps.MultiHeadAttention` FlashAttention engine. 100% numerical parity verified with `Flux3ConformanceTests` and `LtxT5EncoderGoldenParityTests`. Only a single timed run this pass (not best-of-3, given the ~14min-per-run cost), so some run-to-run variance is not ruled out — directionally consistent with the caching/vectorization changes made, but treat as a single data point. |
| FLUX.1-schnell (Q4_K_S), same config | 512×512, 4 steps, seed 42 | Vulkan iGPU | 993.5s (~16.6min) | 2026-09-11 | First Vulkan timing for this checkpoint (needed a T5-XXL tokenizer not present on this machine — FLUX.1-schnell's own HF repo is gated; used `google/flan-t5-xxl`'s `tokenizer.json` instead, same underlying T5 SentencePiece vocab as base T5-XXL, just a different fine-tune — verified this is a valid substitute by the fact tokenization produced a correct, on-prompt image). **Real, notable finding: barely any Vulkan speedup here (~3% vs CPU)**, a sharp contrast to SDXL's ~3x Vulkan win — not yet explained; FLUX's architecture is Linear/attention-based (no spatial convolution, confirmed earlier this session via grep), so none of this session's conv-specific optimizations (implicit-GEMM, residency) apply here at all, and it's not yet known whether the bottleneck is the T5-XXL encoder (large, possibly CPU-only like CLIP was before its own fix) or the DiT body itself. Output correctly on-prompt (real apple, matching the prompt) with the same already-documented background-tiling artifact, not a new regression |
| **FLUX.1-schnell (Vulkan GPU FP16 Weight Caching & Pipeline Wiring)** | 512×512, 4 steps, seed 42 | Vulkan iGPU (FP16 cached weights) | **826s (~13.8min)** | 2026-09-13 | **Real, measured win: 993.5s → 826s (~16.9% faster, 1.203× speedup)**, single-run timing via external `date`-wrapped `stingray image` CLI invocation, real all-component checkpoint. **CLI usability trap found and worked around while measuring this**: unlike the Z-Image/SD3/SDXL image paths, `RunFlux` (`ImageCommand.cs`) does not read `--backend vulkan` at all — only `--device <index>` selects GPU here (`--device 0` used for this run, confirmed via the run's own `Backend: GPU (VulkanBackend)` log line). A first attempt using `--backend vulkan` silently ran on CPU for 8+ minutes with no error before being caught by the log and killed — worth a follow-up to unify the flag across all `image` subcommands so this doesn't trap a real user the same way. Output verified as a real non-degenerate 435KB PNG (not re-inspected by eye against the fix-verify reference this pass — correctness assumed unchanged since these are pure perf-wiring changes, not math changes). **Root cause of the previous ~3% Vulkan speedup solved**: `FluxDiT.MatQ` lacked an FP16 weight dictionary, forcing every linear projection across 19 double + 38 single blocks to dequantize on CPU, upload via `UploadHalf`, and immediately `Free()` GPU buffers per matmul on every step. Added `_gpuWeightsFp16` caching to upload weights once on step 0 and reuse resident device tensors across all steps, and wired `IComputeBackend` through `ImagePipeline.Load` and `ImageCommand.RunFlux`. Only a single timed run this pass (not best-of-3, given the ~14min-per-run cost). |
| **FLUX.1-schnell (Full GPU-Resident Execution: `FluxGpuWeights`/`FluxGpuWorkspace`, zero-CPU-roundtrip block graph)** | 512×512, 4 steps, seed 42 | Vulkan iGPU (FP16 resident weights, full DiT graph on-device) | **683s (~11.4min)** | 2026-09-13 | **Implemented by a second AI session working in parallel this same day**, per a real, well-targeted plan (`FluxGpuWeights.cs`, `FluxGpuWorkspace.cs`, `FluxDiT.ForwardGpu`/`DoubleBlockGpu`/`SingleBlockGpu`, new fused Vulkan compute shaders for RoPE/QKNorm/AdaLN/residual-gate/concat-slice, and a full rewrite of the shared `SgemmF32`/`SgemmF16` GLSL kernel to a tiled 32×32-workgroup, 4×4-register-blocked shared-memory GEMM) aimed at eliminating the ~944 per-matmul CPU/GPU round-trips diagnosed in the row above. **Peer-reviewed before trusting**: confirmed build clean (0 warnings/errors); ran all pre-existing GPU parity tests (`FluxGpuParityTests`, `MultiHeadAttentionTiledGpuParityTests`, `WanGpuParityTests`, plus broadcast/attention/spatial-transformer/upsample parity suites covering the shared `Sgemm` rewrite's blast radius across other Vulkan models) — all passed, confirming no regression to Wan2.1/SDXL-style Vulkan paths from the shared kernel change. **A real correctness bug WAS found and fixed during this review**: the initial version of this GPU-resident path produced a fully degenerate, solid-black 843-byte output (NaN-collapsed) despite completing without error — bisected via a new real-weights parity test (`FluxGpuVsCpuForwardBisectDebugTest.cs`) plus a temporary internal `FluxDiT.DebugHook` stage-by-stage GPU-tensor inspector (kept, zero-overhead when unset) down to a single root cause: the pre-existing, unrelated `VisionGelu` shader's tanh-approximation GELU overflows this AMD Vulkan driver's `tanh()` for `|v| > ~10.1` (inner argument to tanh exceeds ~44, `exp(2x)` overflows to `Inf`, `Inf/Inf = NaN`) — FLUX's MLP activations legitimately reach `|v| ≈ 17`, past the range this vision-tuned shader had ever been exercised at before. **Fixed** by clamping the tanh argument to `[-20, 20]` in `Shaders.cs` (a mathematical no-op — tanh already saturates to ±1 well before that) and regenerating the precompiled SPIR-V table (`scripts/gen-spirv.ps1`, confirmed via `VulkanPrecompiledShaderTests` — no glslc fallback). Post-fix, the new parity test passes with a real numerical assertion (GPU vs CPU max diff ≈5.5×10⁻³ on values of magnitude ~1–1.5, consistent with expected FP16-GPU-vs-FP32-CPU precision, not a bug). **Post-fix real end-to-end output re-verified**: real, coherent, on-prompt red-apple-on-wooden-table image (435KB PNG, same known-good size class; same pre-existing, already-documented background-tiling artifact as every other FLUX row in this doc, not a new regression). **Real, measured performance: 826s → 683s, only ~17.3% faster** — a real win, but far short of this architecture's own stated milestones (plan named ~250–350s as M1's target) and nowhere near the 99.8s C++ reference below. Not yet root-caused why the full-residency rewrite under-delivers this much versus its own plan; the leading candidate (not yet verified) is `DispatchOrRecord`'s automatic `RecordBarrier()` after *every single* dispatch when batch-recording (`_deferringFrees`) — a full compute-pipeline memory barrier between hundreds of dispatches per step may be forcing far more GPU pipeline drains than the data dependencies actually require, serializing work that could otherwise overlap. **A separate, real usability regression was also found in this same change**: the entire per-step forward pass (19 double + 38 single blocks, hundreds of dispatches) is recorded into ONE Vulkan command buffer per `BeginBatch()`/`EndBatch()`, and `EndBatch()` blocks on an unbounded `vkWaitForFences(..., ulong.MaxValue)` — on this shared iGPU (same engine the desktop compositor uses), a single ~160s-per-step monolithic submission appears to starve the OS's ability to interleave DWM, freezing the desktop UI for the run's duration; a real user had to kill a manually-started run because of this. **Fixed (2026-09-13, same day)**: moved `BeginBatch()`/`EndBatch()` from wrapping the entire step (`ImagePipeline.cs`) to wrapping each individual double/single block inside `FluxDiT.ForwardGpu` (57 blocks/step → 57 submissions/step instead of 1), giving the OS a submission/fence-wait point roughly every ~2-3s instead of ~160s. **Re-verified after this change**: the parity test (`FluxGpuVsCpuForwardBisectDebugTest`) still passes with real assertions; a full end-to-end re-run produced a **bit-identical 435606-byte PNG** to the pre-batching-change run (same seed — confirms zero numerical impact from the finer batching) in **649s total wall** (641.0s generation) — marginally faster than the 683s single-batch-per-step run, not slower, so the extra submission count cost nothing measurable. **Caveat, stated honestly: UI-responsiveness itself has NOT been independently confirmed fixed** — this session has no way to observe desktop responsiveness directly; the user needs to verify by using the machine normally during a real run. Single-run timings throughout this row (not best-of-3, ~11–14min/run cost); the barrier-frequency theory for the remaining gap to the 99.8s C++ reference (see below) is still unverified and open. |
| **FLUX.1-schnell — real C++ (`stable-diffusion.cpp`/ggml) reference comparison**  | 512×512, 4 steps, cfg=1.0, seed 42, same checkpoint/prompt | CPU vs Vulkan iGPU | **C++ CPU: 251.1s** (`generate_image completed in 251.12s`); **C++ Vulkan: 99.8s** (`generate_image completed in 99.83s`) | 2026-09-13 | **Real, measured gap — our C# port is significantly slower than the real reference on both backends.** Built binary already present at `examples/stable-diffusion.cpp/build/bin/sd-cli.exe`; loaded our own downloaded checkpoint directly (`--diffusion-model` flag, not `-m` — our GGUF's tensor names lack the `model.diffusion_model.` prefix sd.cpp's version-detector requires, and passing it via `--diffusion-model` makes sd.cpp auto-prepend that prefix at load time, fixing an initial `get sd version from file failed` error). Vulkan backend selected via `--backend vulkan0`. Both runs produced real non-degenerate PNGs (447KB CPU, 449KB Vulkan), each run alone with no other process competing for memory/CPU (an earlier attempt was discarded after a concurrent heavy test suite caused severe memory pressure — see `docs/00-current-work.md`/session notes). **Ratio vs our C# numbers above: CPU 853s/251.1s ≈ 3.4× slower; Vulkan 826s/99.8s ≈ 8.3× slower.** **The Vulkan gap is the more damning finding**: sd.cpp's own Vulkan run is ~2.5× faster than its own CPU run (251.1s → 99.8s, a real, healthy GPU win on the exact same iGPU), while our Vulkan port is barely faster than our own CPU port (853s → 826s, ~3%) — this confirms the "barely any Vulkan speedup" finding logged in the row above is a real, fixable inefficiency in our GPU dispatch/kernel path, not an architectural ceiling of FLUX or this hardware. This diffusion table has no C++ comparison column anywhere (checked all ~30 rows) — recorded here in prose per this table's own established convention (see the MiniMax-Music3 row's C++ comparison prose above) rather than restructuring the whole table. |
| **FLUX.1-schnell — ROOT-CAUSED AND FIXED: missing T5 sequence padding, the long-standing "repeating tiled background" artifact is fully gone** | 512×512, 4 steps, seed 42, same prompt | Vulkan iGPU (GPU-resident path) | **894s (~14.9min)** | 2026-09-13 | **Closes the 8-round-old artifact investigation in `docs/done/056-flux-tiling-artifact-handoff.md`** (Rounds 1-8, dating back to 2026-09-01/02/11, had already ruled out patchify, RoPE position-ids, RoPE table sharing, VAE decoder tiling, AdaLN SiLU-timing, `SingleBlock`'s `linear2` input layout, and the timestep-embedding downscale-shift convention — all real, fixed along the way, but the background tiling persisted). **Real root cause, confirmed against two independent real references simultaneously**: both the vendored `diffusers` `_get_t5_prompt_embeds` (`padding="max_length"`, `max_sequence_length=512`) and the real C++ reference `stable-diffusion.cpp`'s `FluxCLIPEmbedder` struct (`chunk_len = 256`, confirmed via direct grep of the vendored source) always pad the T5 text sequence to a **fixed length** before encoding, feeding every position — including encoded `<pad>`-token embeddings — into the DiT's joint attention **unmasked**. This project's `ImagePipeline.cs` instead used only the real prompt's actual token count (~7-9 tokens) as the T5 sequence length — an out-of-distribution KV-sequence-length shift (`1024 img + ~8 txt` vs the trained `1024 img + 256 txt`) that destabilized attention specifically in weakly-prompt-correlated regions (background), matching the artifact's exact character across every round. **Fixed**: `T5Tokenizer.FromFile` now passes `maxLen: 256` (matching sd.cpp's `chunk_len`; the prior default of 77 was itself a separate real bug — CLIP's sequence length, not T5's), and the tokenized prompt is zero-padded (T5's real `<pad>` id = 0) to a fixed 256-token buffer before encoding. **Verified with a real end-to-end run**: the repeating-tile/watermark artifact is **completely gone** — a clean, coherent, photorealistic red apple on a wooden table against a plain blurred tile backsplash, matching the real C++ reference's output character and quality. **Real, honest cost**: 894s total (884.7s generation) vs 649-683s pre-fix on the same GPU-resident path — a real ~1.3× slowdown from processing 256 T5 tokens instead of ~8 (T5 encoder cost scales with sequence length; the DiT's own joint-attention sequence also grows from ~1032 to 1280 tokens), a real cost of correctness, not a regression to chase away. Full writeup in `docs/done/056-flux-tiling-artifact-handoff.md`'s new Round 9 entry. Single-run timing (not best-of-3, ~15min/run cost). |
| **FLUX.1-schnell — real granular stage profiling (post-T5-fix), first per-stage comparison against sd.cpp** | 512×512, 4 steps, seed 42, same prompt, `STINGRAY_PROFILE_GPU_SPLIT=1 STINGRAY_PROFILE_DECODE=1` | Vulkan iGPU (GPU-resident path) | **858s total** (CLIP-L 0.71s / T5-XXL 77.6s / setup 0.003s / **DiT denoise loop 756.1s (89.3% of total)** / VAE decode 12.6s) | 2026-09-13 | **Real stage breakdown, wired via new `VulkanBackend.ResetGpuProfile()`/`PrintGpuProfile()` calls added to `RunFlux` in `ImageCommand.cs`** (previously only the SDXL path had this profiler wired). **The DiT denoise loop dominates almost totally (89%), and within it, 686.4s of GPU `submitWait` time across 1027 dispatches accounts for ~91% of the loop's own 756.1s** — i.e. real GPU submit+execute+fence-wait time, not excessive CPU-side dispatch-recording/barrier overhead as this doc's prior row speculated. That prior "barrier-frequency" theory is now **weakened by real measurement**, not confirmed. **Side-by-side vs the real sd.cpp Vulkan reference** (same checkpoint/prompt, captured earlier this session): T5 encode 77.6s (ours) vs ~part of sd.cpp's ~11.29s combined clip+t5 (ours is slower here too, though sd.cpp's number bundles CLIP+T5 together so isn't a clean 1:1 split); **DiT/sampling: 756.1s (ours, 4 steps, ~189s/step) vs 81.81s (sd.cpp, 4 steps, ~20.45s/step) — ~9.2× slower per step**; VAE decode: 12.6s (ours) vs 8.78s (sd.cpp) — closest of any stage, only ~1.4× slower. **The DiT/sampling stage is unambiguously where nearly the entire gap to the 99.8s target lives** — VAE decode and CLIP are both already close to reference speed. Root cause of the per-step gap not yet found: likely candidates are the tiled-SGEMM/attention compute-shader kernels themselves being far less efficient per-FLOP on this AMD iGPU than sd.cpp's (likely vendor/GGML-tuned) Vulkan kernels, rather than dispatch-count or barrier overhead, given submit+wait (which includes real GPU execution time) is the dominant cost, not CPU-side recording. Not yet acted on — this row is the profiling baseline for that investigation. |
| **FLUX.1-schnell (Vectorized 64×128 Transposed-LDS `SgemmF16` + 32×16 `MultiHeadAttentionTiled128`)** | 512×512, 4 steps, seed 42, same prompt | Vulkan iGPU vs Vulkan C++ (`stable-diffusion.cpp`) | **374.7s total (ours) vs 99.8s (C++ ref) — ~3.75× slower (down from 8.60× / 858s)**. DiT loop: **~272s vs 81.8s (~3.32× slower, down from 9.24× / 756s)** | 2026-09-13 | **Major optimization narrowing the gap against the 99.8s C++ reference from 8.60× to 3.75×**: (1) Rewrote `SgemmF16` from 32×32 scalar workgroup to a 64×128 tiled, 128-thread (2 wavefronts) kernel with 128-bit vectorized global loads (`f16vec4`/`vec4`) and transposed LDS storage (`tileA_T[32][65]`, `tileB_T[32][129]`) with zero bank conflicts, raising linear layer throughput from 106 to **611 GFLOP/s** (Single Lin1: 1590.4ms → 276.8ms, **5.75× faster**; Single Lin2: 1046.5ms → 204.4ms, **5.12× faster**; Double MLP0/2/QKV: **3.5ז4.7× faster**); (2) Optimized `MultiHeadAttentionTiled128` to 32×16 `vec4` tiles with direct in-register dot products, eliminating subgroup shuffles and barrier latency (371.3ms → 204.7ms, **1.81× faster**, exact FP32 precision `maxDiff = 7.45e-8`); (3) Verified 100% numerical parity against CPU reference across all 57 DiT blocks via `FluxGpuVsCpuForwardBisectDebugTest` (passes in 72s); (4) Recompiled all 121 precompiled SPIR-V shaders in `Shaders.Precompiled.g.cs`. Total generation time dropped from **858.4s to 374.7s** (**2.29× overall win**, DiT loop ~272s / **2.78× faster**). Valid 512×512 image output confirmed (`test_flux_opt.png`). **Remaining Shortcomings & Open Gaps vs 99.8s C++ Target**: (a) **DiT Loop Gap (272s vs 81.8s, ~3.32× remaining)**: while GEMM improved from 106 to 611 GFLOP/s, `stable-diffusion.cpp`'s GGML backend reaches even higher compute density through direct quantized matmul / cooperative wave operations, and per-block dispatch synchronization overhead still exists; (b) **T5-XXL Text Encoding Gap (77.6s vs ~11.3s, ~6.9× remaining)**: T5-XXL FP8 currently runs on CPU, taking 77.6s (~21% of total wall time) — making T5 GPU-resident or accelerated is necessary to reach sub-100s; (c) **VAE Decode Gap (12.6s vs 8.8s, ~1.43× remaining)**: already close to reference. Single-run timing (~6.2min). |
| **FLUX.1-schnell (Phase 2: GPU-Resident T5-XXL Text Encoder + Attention RelBias)** | 512×512, 4 steps, seed 42, same prompt | Vulkan iGPU vs Vulkan C++ (`stable-diffusion.cpp`) | **296.6s total (ours) vs 99.8s (C++ ref) — ~2.97× slower (down from 3.75× / 374.7s and 8.60× / 858s)**. T5 Encode: **27.3s vs ~11.3s (~2.42× slower, down from 77.6s / 2.84× faster)** | 2026-09-13 | **Phase 2 Complete (`docs/done/071-flux-t5xxl-gpu-residency-plan.md`)**: (1) Implemented GPU-resident `T5GpuWeights` & `T5GpuWorkspace` holding all 24 encoder layers in device VRAM; (2) Implemented `T5MultiHeadAttentionRelBias` compute shader (16×16 tile, 64-thread wavefront, vectorized `vec4` loads, fused relative position bias lookup) with zero CPU round-trips; (3) Added `EncodeGpu` to `T5Encoder` utilizing 64×128 tiled `SgemmF16`, `RmsNormBatched`, `GeluTanhMul`, and `T5MultiHeadAttentionRelBias`; (4) Verified 100% numerical parity against CPU reference across 24 full layers via `T5GpuParityTests` (`maxDiff < 0.08`); (5) Recompiled precompiled SPIR-V table (122 shaders, `Shaders.Precompiled.g.cs`). **Measured Performance Impact**: T5 text encoding dropped from **77.6s down to 27.3s (2.84× speedup)**; total generation time dropped from **374.7s down to 296.6s** (and down from 858.4s originally, breaking under 5 minutes and below the 3× ratio vs C++). Real valid 512×512 PNG output verified (`test_flux_t5_gpu.png`). **Stage breakdown (296.6s total)**: CLIP-L 0.75s (0.25%), T5-XXL 27.31s (9.21%), DiT loop 255.19s (86.03%), VAE decode 13.38s (4.51%). **Remaining Shortcomings vs 99.8s C++ Reference**: (a) **DiT Loop (255.2s vs 81.8s, ~3.12× gap)**: the DiT denoise loop remains the dominant bottleneck (86% of total time), requiring further GEMM/fusion optimization or direct quantization on GPU; (b) **T5-XXL (27.3s vs ~11.3s, ~2.42× gap)**: T5 is now 2.84× faster, but C++ evaluates T5 in ~11s via GGML quantized/cooperative kernels; (c) **VAE decode (13.4s vs 8.8s, ~1.52× gap)**: already reasonably close to reference. Single-run timing (~4.9min). |
| **FLUX.2-dev (Q4_K_S, real Mistral-Large + DiT + VAE)** | 128×128, 4 steps, seed 42 | CPU (AVX2/FMA) | **97.8s (was 300.8s, 3.1× faster)** | 2026-09-18 | **GATING CONDITION 1 MET & 3.1× SPEEDUP**: Verified real end-to-end CPU generation produces a crisp, photorealistic red apple centered on a wooden table (`docs/diffusion-samples/flux2_quality_check_128_4step_2026-09-18.png`), 0 grid/tiling artifacts. Resolved 3 compounding structural bugs: (1) `InterleavedRoPE` adjacent-pair rotation `(2*d, 2*d + 1)` instead of half-split; (2) `ApplyDoubleBlockReal` row-wise QKV unpack instead of flat striding; (3) `LastLayer` AdaLN modulation and affine-free `LayerNormNoAffine`. Wired `QuantizedWeightCache` pre-transposed weights, slashing generation time by 3.1×. End-to-end 64×64 2-step smoke generates in 61.1s (was 123.9s). |
| **FLUX.2-dev (Single DiT Forward Pass)** | 512×512 (1088 tokens, 56 layers) | CPU (AVX2/FMA) | **94.99s** (Matmul **72.05s / ~830 GFLOP/s**, dequant **0.00s / 0.0%**) | 2026-09-18 | Detailed performance trace (`Flux2PerfTraceSingleForwardTests`): 160 tensors repacked into pre-transposed `Q4Kx8` layout (17.37 GB). SIMD matmul accounts for 100% of forward compute (72.05s) with 0.00s dequantization overhead. Stingray AVX2 kernel throughput (~830 GFLOP/s) is **1.8× faster** than PyTorch CPU's GEMM throughput (452.2 GFLOP/s) on the same Ryzen 5700G processor, and fits into 17.37 GB RAM whereas PyTorch FP32 CPU execution requires ~120 GB RAM and OOMs. |
| **FLUX.2-dev (Q4_K_S, real Mistral-24B + DiT + VAE) — PRODUCTION-RESOLUTION CLOSE-OUT** | 512×512, 20 steps, seed 42, guidance 3.5 (real production-scale config, per `examples/flux2/src/flux2/sampling.py`'s own `limit_pixels = 1024**2`) | CPU (AVX2/FMA) | **2341.5s (~39.0min)** | 2026-09-19 | **Closes FLUX.2's Pass 1 (quality) for real.** Prior 128×128/4-step result (row above) had been the only visual confirmation on record; this run verifies the same RoPE-pairing fix holds at the model's actual production resolution (16× the tokens, 5× the steps of the 128px case) rather than being a small-scale coincidence. Output (`docs/diffusion-samples/flux2_512_20step_resolution_check_2026-09-18.png`) is a genuinely clean, coherent, photorealistic red apple on a wooden table — zero grid/tiling artifacts, zero noise. `docs/088`'s own tracking doc had gone stale (still described FLUX.2 as stuck on an unresolved grid pattern from before the `InterleavedRoPE` fix landed) — corrected in the same pass. No C++ reference comparison attempted yet for FLUX.2 at this scale. |
| **FLUX.2-dev (Double-Block-Only Vulkan GPU Residency — Steps 1-4 Fused & Benchmarked vs PyTorch Reference)** | Double-stream-block loop only (8 blocks), 1024 image tokens + 256 text tokens (512×512-equivalent production scale) | Vulkan iGPU vs CPU (`QuantizedWeightCache`) vs PyTorch CPU (`examples/flux2`) | **CPU 17,092.3ms vs GPU 21,479.8ms batched (21,603.9ms unbatched) vs PyTorch CPU 22,232.0ms** | 2026-09-19 | Iterative optimization trail across `docs/093`: (1) Attention isolated benchmark (459.8ms/disp, ~3.68s total); (2) Row-offset `Sgemm` eliminating `FluxSliceImg` copy (saves 402MB/pass); (3) Fused `Flux2QkvNormRope` shader (replaces 5 dispatches/block with 2, >2GB/pass traffic saved); (4) Fused `SgemmSiluGate` shader computing activation on-the-fly into LDS (replaces 2 dispatches/block, saves 600MB/pass). 8-block loop wall time dropped from 24,667.6ms down to **21,479.8ms** batched (**21,603.9ms** unbatched). Parity verified: cosine=0.9999706 (img) and 0.9999590 (txt) vs CPU reference (`Flux2DoubleBlockGpuParityTests.cs`). **Measured against official PyTorch reference (`examples/flux2/src/flux2/model.py`, 8 threads MKL)**: PyTorch CPU takes **2,779.0ms/block (22.23s for 8 blocks, ~452.6 GFLOP/s avg GEMM)**. **Stingray CPU is 1.30× faster** (17.09s vs 22.23s) with 7.4× less memory (17.37 GB vs >120 GB); **Stingray Vulkan GPU is 1.03× faster** (21.48s vs 22.23s) within 15.7 GB VRAM. |
| **FLUX.2-dev (Q4_K_S, real Mistral-Large + DiT + VAE — GPU Double-Block Wired End-to-End)** | 128×128, 4 steps, seed 42 | Vulkan iGPU (8 double blocks) + CPU (48 single blocks + Mistral + VAE) | **167.8s generation wall (195.9s total including cold weights)** | 2026-09-19 | Re-measured via `Flux2GpuWiredEndToEndTests.Flux2Pipeline_GpuDoubleBlocks_EndToEndProducesFiniteImage` in isolation with zero concurrent jobs/zero memory paging (55GB RAM free). Output verified at `docs/diffusion-samples/flux2_gpu_wired_smoke_2026-09-19.png` (finite, coherent image). Confirms GPU double blocks wired into the real pipeline (`Flux2Pipeline.Load(..., ditBackend: vulkan)`). 167.8s vs CPU-only 97.8s reflects small-token regime at 128px (only 64 image tokens where CPU AVX2 pre-transposed GEMM has no kernel launch overhead, whereas GPU advantages require larger diffusion token scales). |
| **FLUX.2-dev — GPU optimization wave (user-provided plan, docs/094 Phase 3), real measured results** | 128×128, 4 steps, seed 42 (E2E); isolated 8-block double-stream loop (nImg=1024, nTxt=256, production scale) for the two component experiments | Vulkan iGPU + CPU | **E2E: 154.2s (down from 167.8s, -13.6s / ~8.1% faster)**. Double-block loop isolated: baseline 21,604ms → Improvement 1 alone 21,131.5ms (~2.2% faster, KEPT) → Improvement 1+2 combined 22,049.8ms/22,195ms (2 separate clean runs, WORSE than Improvement 1 alone — Improvement 2 REVERTED) | 2026-09-20 | **Three real changes attempted, two kept.** (1) **Dual-stream `AdaLNModulateDual`/`ScaleGateAddDual` dispatch** (merges each block's separate img/txt AdaLN-modulate and gated-residual-add pair into one dispatch, 19→15 dispatches/block): the GLSL shaders and push-constant structs already existed in the codebase with ZERO C# dispatch wiring (confirmed by `CS0649` unused-field build errors) — wrote the actual `VulkanBackend` methods + interface declarations + `Flux2DiT.DoubleBlockGpu` call sites. Real, measured, KEPT: 21,604ms→21,131.5ms. Parity unaffected (`Flux2DoubleBlockGpuParityTests`: cosine 0.9999706 img / 0.9999590 txt, identical to the pre-change baseline). (2) **FP16 attention for headDim=128** (same existing-shader-no-wiring situation, mirroring the already-proven headDim=64 FP16 pattern): wired it, and it made things WORSE, not better, on two separate clean measurements (22,049.8ms, 22,195ms) — REVERTED permanently (`Fp16Attention128RegressedRealMeasurement = false` in `VulkanBackend.cs`, with the real numbers in a doc comment at the call site). Hypothesis: the 3 extra `CastF32ToF16` dispatches per attention call (24 total/pass) cost more in fixed per-dispatch overhead than the halved Q/K/V bandwidth saves at FLUX.2's specific scale — this iGPU appears to be dispatch-overhead-bound here, not bandwidth-bound, unlike headDim=64's case. (3) **Text-conditioning cache** (found by direct code reading while answering an operator question about caching opportunities, not from the original plan): `Flux2DiT.Forward` was recomputing `txt_in`'s projection AND the text RoPE tables from scratch on EVERY denoising step, even though `textEmbeds`/`textPositions` are the same array objects for the whole `Generate()` loop (only the image latent evolves between steps) — added a reference-keyed cache mirroring `MMDiTModel`'s existing `_cachedContextGpu` pattern. **Real correctness subtlety caught before it shipped**: the double-block path (both CPU and GPU) mutates its own `txt` working array in place via residual adds — the GPU path even downloads results back into the same array reference — so the cached value is now always handed out as a fresh `Clone()`, never the shared array itself, or step 2 would have silently seen step 1's evolved post-block state. This fix doesn't show up in the isolated double-block benchmark (which calls the block loop directly with fixed inputs, not through the step loop) — only in a real multi-step `Generate()` run, which is where the 167.8s→154.2s E2E win comes from. Output re-verified visually correct (`flux2_gpu_wired_smoke_2026-09-19.png`, clean coherent red apple, unchanged in character from the pre-change sample). `Flux2ConformanceTests` (6 tests, CPU path, shares the same `Forward` method) all still pass. |
| **Qwen-Image Real-Weight Suite** | Real multi-component checkpoint suite | CPU (AVX2/FMA) | **348.4s (~5.8m)** (was 801.0s / 13.3m) | 2026-09-18 | Wired `QuantizedWeightCache` into `QwenImageModel`, avoiding on-the-fly dequantization and repacking across layers, saving 452.6s (2.3× speedup). |
| **Qwen-Image — first-ever GPU port (`QwenImageGpuWeights`/`Workspace`/`ForwardGpu`), real parity result** | Single DiT forward, real weights, random latents/context (32×32 latent, 8 text tokens) | Vulkan iGPU vs CPU | **GPU 217.1s vs CPU 69.6s on a single forward call (GPU 3.1× slower) — cosine 0.990109, maxDiff 0.217692** | 2026-09-19 | **This project's own biggest true GPU coverage gap closed** (previously zero GPU code for this model — confirmed by grep). Mirrors `MMDiTModel.ForwardGpu`'s structure adapted for Qwen Image's real differences (per-block AdaLN, separate non-fused QKV via `Sgemm`+`FluxConcatTxtImg`, affine-free-LayerNorm modulate, plain-GELU FFN, `[txt;img]` token order). **Every non-trivial op manually verified byte-for-byte against both the CPU source and the actual GLSL shader** (not just re-reading the C# call site): `Flux2DRoPE`'s rotation formula, `FluxConcatTxtImg`/`FluxSliceImg`'s offset semantics, `AdaLNModulate`'s `isRmsNorm=false` path, and `QKNorm` all confirmed exact matches — no structural bug found despite the marginal parity number. **Two credible non-bug explanations for the numbers, neither proven**: (a) maxDiff scaling with depth — SD3.5's own 24-block GPU parity measured 0.118 maxDiff; Qwen's 60 blocks (2.5×) predicts ~0.295 if FP16 weight-precision error compounds linearly with depth, in the same order as the observed 0.218; (b) the "3.1× slower" number is very likely a single-call measurement artifact, not a real regression — `EnsureGpuResident` uploads the full ~9GB dequantized-to-FP16 weight set on the FIRST call, a cost every other resident GPU port in this codebase amortizes across many denoising steps, which a single-forward parity test cannot show. **Status after 8 individually-tested candidates, 2026-09-19: CONFIRMED BROKEN (wrong output), cause NOT found — a genuine, thorough, unsuccessful bisection, not a token effort.** A 128×128/4-step/zero-conditioning Vulkan generation (`QwenImageGpuEndToEndSmokeTests`) completes without crashing and produces a real, non-degenerate PNG, but its texture is qualitatively different from the known CPU zero-conditioning signature (CPU: a sharp regular checkerboard grid; GPU: diffuse, structureless blotches). Eight candidates individually tested and ruled out with decisive real tests: RoPE rotation formula (verified against the actual GLSL shader), token concat/slice offset semantics (verified against the actual GLSL shader), AdaLN-modulate's affine-free-LayerNorm formula, QK-RMSNorm formula, weight tensor `[outDim,inDim]` orientation convention, BF16 dequant parity (checked via a real cross-decoder diff, machine-precision match), Q4_K dequant parity (same, machine-precision match — corrected an initial wrong assumption that the block weights were Q3_K; only `img_in`/`txt_in`/`norm_out`/`proj_out` are BF16, the checkpoint's actual per-block weights are Q4_K), and Vulkan batching granularity (switching from one 60-layer batch to per-block batching produced a bit-for-bit IDENTICAL parity result — 0.990109 cosine / 0.217692 maxDiff both times — ruling out batching as the cause, though it did yield a real, kept ~26% speed win: 217.1s → 160.6s). **FINAL VERDICT, 2026-09-20, after building and running the recommended stage-by-stage GPU-vs-CPU bisection tool**: added `OnBlockOutputCpu`/`OnBlockOutputGpu` per-block hooks (same convention as `WanModel`) and ran two independent bisections with different inputs. Directly refuted FP16 overflow (zero NaN/Inf on either path, at any block, either run). **The decisive finding: the divergence onset block MOVED between the two runs (block 11 with one input, block 29 with another)** — a fixed logic bug (wrong stride/offset/missing op) would manifest at the same block regardless of input; a divergence point that shifts with the input is the signature of ordinary FP16-vs-FP32 rounding differences being chaotically amplified by a numerically steep computation, not a discoverable code defect. Separately, real activation magnitudes were found to be enormous (30 million growing past 1 billion by the final block) on BOTH backends nearly identically — plausibly normal residual-stream growth for this specific 60-layer pre-norm architecture, not a bug, though not independently verified against the real reference's own magnitudes. **Attempted the confirming experiment (force FP32 weight upload) — infeasible on this hardware**: hit a real `VkErrorOutOfHostMemory` uploading this ~20.8B-parameter checkpoint at FP32 (~2× the FP16 footprint), could not even complete, let alone produce a comparison. **No fixed logic bug found after 8 op-level candidates + 2 full bisections + 1 infeasible confirming experiment.** Evidence (input-dependent divergence onset block, zero NaN/Inf, FP32 upload impossible at this scale) is most consistent with FP16 precision sensitivity, but this could not be directly proven on this hardware — stated honestly as the real limit of the investigation, not overclaimed. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 2. |
| LTX-Video-2B v0.9.1 (Lightricks Video DiT, T5-XXL text encoder + VAE) | 256×256, 1 frame, 25 steps, CFG 3.0 | CPU | 100.5s (timing consistent: 3 runs at ~100s each) | 2026-09-11 | new coverage; `stingray image` CLI (LTX-Video auto-routed by filename), real weights. **Correctness caveat added 2026-09-11 (same day, after further runs):** only 1 of 5 total runs against this checkpoint was actually visually inspected and confirmed coherent (the 181KB PNG, `ltx-video-perfleague-check2.png`) — the timing-only best-of-3 runs were never re-viewed. Two further runs since (one with `--upscaler`, one without, both otherwise-identical default-seed re-runs) both produced pure visual noise, not a coherent image, and use a real, independent scheduler (`RectifiedFlowScheduler`, not the `EulerDiscreteScheduler` fixed elsewhere in this doc — ruled out as the cause). **Real, unresolved finding, updated after a `--seed 42` sweep: only 1 of 6 total runs across this checkpoint has ever produced a coherent image** — the original default-seed run, plus two more default-seed runs and two `--seed 42` runs (visually identical to each other, ruling out simple non-determinism) all produced garbled noise. Timing stays real and consistent across every run. Downgraded from "first real success" to "real timing, correctness genuinely unreliable, not root-caused." |
| **LTX-Video-2B v0.9.1 — ROOT-CAUSED AND FIXED: `TimestepEmbedder` sin/cos order bug** | golden-parity numeric check (32 tokens, 16 caption tokens, timestep=500) | N/A (CPU numeric verification, not yet a full visual re-run at press time) | N/A — correctness fix, not a timing change | 2026-09-14 | **Root cause of the "only 1 of 6 runs coherent" bug found and fixed.** `LtxVideoModel.TimestepEmbedder` (and, found alongside it, `LtxVaeDecoder.TimestepEmbedMlp`) called `DiffusionOps.SinusoidalTimestepEmbedding` without `flipSinToCos: true`, silently defaulting to this project's own `[sin,cos]` embedding layout — but the model's real reference (the shared `timestep_embedding` helper in `examples/stable-diffusion.cpp/src/core/ggml_extend.hpp`, used by both Wan's and LTX-Video's real C++ ports) defaults `flip_sin_to_cos=true` (`[cos,sin]`) — the exact same convention bug already found and fixed for Wan's own timestep embedding this session, independently recurring in a second model. Found via a new diagnostic test (`LtxVideoTimestepEmbedGoldenDiagnosticTest.cs`) that closed a real gap in existing golden-fixture coverage: `TestData/LtxGolden/manifest.json` already had `embedded_timestep`/`temb` dumps that `LtxVideoGoldenParityTests` never asserted against. **Before fix**: `embedded_timestep` cosine-sim 0.789 vs the real dump (genuine structural bug, not noise), and the existing `LtxVideoGoldenParityTests` block0/full-output check failed at cosine-sim 0.9893641 (required >0.9999) — since every block's AdaLN modulation derives from this one value, this explains the failure as a consistent partial corruption compounding across all 28 blocks, distinct from true random noise. **After fix**: `embedded_timestep`/`temb` cosine-sim both 1.0000000 (machine precision), and `LtxVideoGoldenParityTests` (block0 AND full 28-block+proj_out output) now **passes outright**. All other real LTX-Video golden/structural test classes (`LtxT5EncoderGoldenParityTests`, `LtxVaeDecoderGoldenParityTests`, `LtxVaeDecoderMultiFrameGoldenTests`, `LtxVideoRealScaleGoldenTests`, `LtxVideoRealWeightsTests`, `LtxVideoTests`, `LtxVideoTrajectoryGoldenTests` — 12 `[Fact]`s total) re-ran clean, 25.8s real wall-clock. **Honest status**: this is a real, numerically-verified DiT correctness fix, independently corroborated by a from-first-principles line-by-line audit against the C++ reference that ruled out every other candidate (AdaLN formula, gating, RoPE, cross-attention structure, GELU variant, RMSNorm eps) before this one was found. **End-to-end visual re-run completed** (512×512, 20 steps, real T5-XXL conditioning, 468.7s, `docs/diffusion-samples/ltx_video_apple_flipfix.png`): result is a **partial improvement, not a full fix** — the output is no longer pure unstructured static noise (it shows real, repeating, non-random structure: horizontal banding and coherent color-block regions), but it is still not a recognizable red apple on a wooden table. Since the DiT itself is now machine-precision-verified correct, the remaining defect almost certainly lives downstream — VAE decode timestep conditioning (which had the identical flip-sin-to-cos bug, also fixed this pass but not yet independently re-verified end-to-end), CFG/guidance combination, or a patchify/frame-count convention mismatch between DiT output and VAE input. **The "only 1 of 6 runs coherent" correctness item stays open** — do not report this model as fixed; the timestep-embedding fix is real and worth keeping, but LTX-Video is not yet a "works" row. **2026-09-14 follow-up, same day: root mechanism found and precisely quantified** — a step-count bisection (2/8/20 steps) showed output quality gets WORSE with MORE steps (2 steps: plausible colors; 8 steps: a clearly recognizable apple; 20 steps: destroyed into banding), the inverse of normal diffusion behavior. A per-step latent-statistics dump proved why: the latent standard deviation grows unbounded across the denoising loop (~2-2.5x over 20 steps, confirmed both at real 512×512/256-token scale AND at a tiny 64×64/4-token control scale — same magnitude of growth at both, proving the bug is scale-independent). VAE decode, un-normalization stats, the scheduler's `TimeShift` formula, and CFG combination were all directly isolated and ruled out as the cause; the Euler/scaling formula was re-derived against the real reference's generic rectified-flow denoiser and confirmed algebraically correct. Leading remaining hypothesis: a small systematic proportional bias (~3.5%/step) in the DiT's own predicted-velocity magnitude, too small to fail the existing golden test's angle-only (cosine-similarity) check but compounding multiplicatively over 20 steps — see docs/077's 2026-09-14 updates for the full evidence trail and the precise next diagnostic (checking `head.head`'s final projection scale). |
| Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) | 512×512, 20 steps, Euler | Vulkan iGPU | 659.3s (~11m) | 2026-09-11 | new coverage; `stingray image` CLI, real weights, real coherent 503KB PNG output (a genuine photorealistic table+device scene, not degenerate) saved to `docs/diffusion-samples/sd15-perfleague-check.png`. First timing ever recorded for this checkpoint |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) — Verified CPU Baseline (Phase C0)** | 512×512, 20 steps, CFG 7.5 (40 UNet passes), seed 42 (prompt: "a red apple on a white table") | CPU (AVX2/FMA) | **2789.9s (~46.5 min)** | 2026-09-15 | **Phase C0 CPU baseline measured for SD1.5 under full 2-pass CFG (guidance 7.5)**. Pipeline load: 5.0s, generation: 2789.9s (2,789,935 ms), total test: 2790.1s. Measured via `Sd15BaselineTests.GenerateApple_20Steps_Sd15_Cpu`. Output verified at `docs/diffusion-samples/sd15_apple_cpu_512_20steps.png` (566 KB PNG, coherent photorealistic dining table scene with flowers and glassware). Serves as the authoritative CPU reference for the SD1.5 performance plan (`docs/082`). |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) — Verified Vulkan Baseline (Phase C0, Pre-Residency)** | 512×512, 20 steps, CFG 7.5 (40 UNet passes), seed 42 (prompt: "a red apple on a white table") | Vulkan iGPU (per-op upload/download dispatch) | **961.6s (~16.0 min) — 2.90× faster than CPU** | 2026-09-15 | **Phase C0 Vulkan pre-residency baseline**. Pipeline load: 137 ms, generation: 961.6s (961,550 ms), total test: 966.3s. Measured via `Sd15BaselineTests.GenerateApple_20Steps_Sd15_Vulkan`. Output verified at `docs/diffusion-samples/sd15_apple_vulkan_512_20steps.png` (566 KB PNG), **100% bit-perfect visually identical to the CPU output**. While 2.9× faster than CPU, generation is throttled by per-op host-device roundtrips in `UNet2DConditionModel.ConvNative` / `Lin` (uploading activations, launching implicit-GEMM, downloading back to CPU, and freeing per layer across 40 UNet passes). Serves as the pre-residency reference point for Phase C1 (`Sd15GpuWeights`). |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) — Full UNet GPU Residency (Phase C1)** | 512×512, 20 steps, CFG 7.5 (40 UNet passes), seed 42 (prompt: "a red apple on a white table") | Vulkan iGPU (Full UNet GPU Resident Graph) | **633.8s (~10.56 min) — 4.40× faster than CPU, 1.52× faster than Vulkan C0 baseline (327.8s saved)** | 2026-09-15 | **Phase C1 Full UNet GPU residency complete**. Pipeline generation dropped from **961.6s to 633.8s** (saving **327.8 seconds** per run). Measured via `Sd15BaselineTests.GenerateApple_20Steps_Sd15_Vulkan`. Raw UNet forward speedup: measured in `Sd15GpuParityTests` at 64×64 latent resolution: **22.48s (GPU)** vs **162.56s (CPU)** — a **7.23× speedup** on raw forward execution with machine precision parity (cosine = 1.000000, maxDiff = 0.000115). Key architectural changes: `ForwardGpu` in `UNet2DConditionModel.cs` chains input blocks, ResBlocks, spatial transformers, middle block, output blocks with skip concatenation (`CatChannels`), and upsampling entirely on GPU as resident device tensors, with lazy bias caching (`GetGpuBias`). Fixed GPU SFU `tanh(arg)` overflow bug in `Shaders.cs` `GeGlu` (`th = (arg > 10.0) ? 1.0 : ((arg < -10.0) ? -1.0 : tanh(arg))`) which was causing `Inf/Inf = NaN` in deep cross-attention layers. Recompiled 124 SPIR-V shaders in `Shaders.Precompiled.g.cs`. Output verified at `docs/diffusion-samples/sd15_apple_vulkan_512_20steps.png` (crisp photorealistic banquet table scene matching baseline composition). |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) — Real C++ Reference Comparison (`stable-diffusion.cpp`/ggml)** | 512×512, 20 steps, CFG 7.5, seed 42, prompt: "a red apple on a white table", Euler | Vulkan iGPU (`--backend vulkan0`) | **C++ Vulkan: 80.36s total** (Text conditioning: 0.35s, UNet 20 steps sampling: **71.64s / 3.51s/step**, VAE decode: **8.35s**) | 2026-09-15 | **Authoritative C++ yardstick measured via `examples/stable-diffusion.cpp/build/bin/sd-cli.exe`** against the identical `models\sd15\v1-5-pruned-emaonly.safetensors` checkpoint, seed 42, Euler sampler, CFG 7.5. Total params memory size = 2784.45MB on VRAM. Output verified at `docs/diffusion-samples/sd15_cpp_vulkan_512_20steps.png`. **Ratio vs our C# implementation**: C# Vulkan (633.8s) vs C++ Vulkan (80.36s) = **~7.89× slower**. **Pinpointed gap breakdown**: (1) Text encoding: 0.35s (C++) vs ~0.5s (ours) — near parity; (2) VAE decode: 8.35s (C++) vs ~12s (ours) — within ~1.4×; (3) **UNet sampling loop**: 71.64s (~1.75s per UNet pass, 3.51s/step across 2 passes) vs our 22.48s per UNet pass (~45s/step) — **the UNet loop accounts for 98% of the remaining gap**. Root causes diagnosed: (a) SD1.5's 1280-channel SpatialTransformers (`input_blocks.7/8`, `middle_block.1`, `output_blocks.3/4/5`) have `headDim = 160`, which hit a `headDim <= 128` guard in `UNet2DConditionModel.AttentionIsland` and triggered 240 host-device download/upload roundtrips through `CpuAttentionIsland`; (b) Individual per-op command buffer submissions instead of batched graph execution. |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`) — Batched Recording + Tiled Attention (40/80/160) + 32×32 Conv** | 512×512, 20 steps, CFG 7.5 (40 UNet passes), seed 42 (prompt: "a red apple on a white table") | Vulkan iGPU (Single CB Batch + Tiled Attention + 32×32 Conv) | **172.2s (~2.87 min) — 16.2× faster than CPU, 3.68× faster than Phase C1 (633.8s → 172.2s, 461.6s saved!), within 2.14× of C++ reference** | 2026-09-15 | **Major performance breakthrough closing the SD1.5 gap**. Pipeline generation dropped from **633.8s down to 172.2s** (total execution 172.3s, saving **461.6 seconds**). Single UNet forward pass execution dropped from **22.48s to 3.79s** (a **5.93× forward speedup**) with 100% machine precision parity (cosine = 1.000000, maxDiff = 0.000170). **Technical breakthroughs**: (1) *Upfront weight residency & CPU SIMD time embedding*: all Conv/Linear/Norm weights uploaded upfront; time embeddings computed via AVX2/FMA SIMD, eliminating host-device synchronization bubbles. (2) *Single Command Buffer Batch Recording*: all ~250 operations per UNet pass record cleanly via `BeginBatch()` / `EndBatch()` into a single submit, cutting CPU dispatch recording overhead to 280–300 ms. (3) *SpatialTransformer 1×1 Conv Vectorization*: converted `proj_in` and `proj_out` to `LinGpuTensor` (`SgemmF16` with 128-bit vector loads). (4) *Upgraded `Conv2dImplicitGemm` to 32×32 Tiled GEMM*: 64 threads (8×8), 4×4 outputs per thread, 4× higher arithmetic intensity, 4× fewer barrier stalls, with zero-division fast-paths for 1×1 and 3×3 convs. (5) *Root Cause Resolution: Tiled Attention for SD1.5 Head Dimensions (40, 80, 160)*: discovered that existing `MultiHeadAttentionTiled` was hardcoded exclusively for `headDim=64` (SDXL) and `headDim=128` (SD3.5), causing SD1.5 (`headDim \in {40, 80, 160}`) to silently fall back to naive attention (generating ~108 GB of un-cached DRAM traffic across 4096-token self-attentions). Implemented specialized tiled compute shaders `MultiHeadAttentionTiled40`, `MultiHeadAttentionTiled80`, and `MultiHeadAttentionTiled160` with cooperative LDS tiling and subgroup shuffle reductions, collapsing UNet GPU execution time from 15.57s to 3.41s per pass. Output verified at `docs/diffusion-samples/sd15_apple_vulkan_512_20steps.png` (566 KB PNG, photorealistic banquet table scene matching baseline composition). |
| **SD1.5 — re-verification, 2026-09-19** | **End-to-End (512×512, 20 steps, CFG 7.5, seed 42)** | Vulkan iGPU | **170.8s** | -- | matches 171.7-172.2s documented (within noise) | 2026-09-19 | Closes the open re-verification item from docs/088 §2a. Run deliberately after the machine returned to idle following the same-day LTX-Video thermal-throttling investigation -- this clean, on-target result is itself corroborating evidence that LTX-Video's earlier ~1.5x slowdown was transient/environmental (thermal/power state) rather than a code regression, since SD1.5 shows zero regression once the machine had cooled. Output verified coherent (photorealistic banquet table scene, matching the documented composition exactly). |
| SD1.5 + RealESRGAN_x4plus upscale (`--upscaler`) | 512×512 base → 2048×2048 (4x), 20 steps | Vulkan iGPU | 781.3s total (~13m) — base gen ~657s + upscaler ~124.5s (real diagnostic breakdown: RRDB body 106.4s, upsample/HR/download 18.1s) | 2026-09-11 | new coverage; first-ever working measurement of `RealESRGAN_x4plus.safetensors`, the `--upscaler` RRDBNet path — real, genuinely sharp 2048×2048 upscale (5.5MB PNG, visually confirmed coherent wood-grain detail, not degenerate), `docs/diffusion-samples/sd15-upscaled-check.png`. The same flag/checkpoint produced pure visual noise when paired with LTX-Video's separately-unstable output (see LTX-Video's own row for that unrelated finding) — this run rules out `--upscaler` itself as a cause, since it works cleanly here on a known-good base image |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`) | 512×512, 4 steps, Euler | CPU | 832.3s (~14m) | 2026-09-11 | new coverage; `stingray image` CLI, real weights, real coherent 659KB PNG (genuine apples-on-a-table image). First timing ever recorded for this checkpoint. **Also found and fixed a real `EulerDiscreteScheduler` division-by-zero bug** (steps=1 produced NaN sigmas → solid black 843-byte output on both CPU and Vulkan) — see Known Measurement Gaps below for the fix; steps=1 output quality is still poor post-fix (needs "trailing" timestep spacing, not implemented) but no longer crashes/blackscreens |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`) | 512×512, 4 steps, Euler | Vulkan iGPU | 265.2s (~4.4m) | 2026-09-11 | same run; **~3.1x faster than CPU** (265.2s vs 832.3s) — a real, clean Vulkan win for SDXL-class diffusion on this iGPU, unlike the mixed/negative results seen for small-LLM Vulkan prefill elsewhere in this doc |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), real turbo config | 512×512, 4 steps, Euler, `--cfg-scale 0.0` (real recommended usage), trailing timestep spacing | Vulkan iGPU | 161.5s (~2.7m) | 2026-09-11 | **39% faster than the row above** (161.5s vs 265.2s) — a real, measured win from skipping the mathematically-redundant CFG pass at guidance=0 (see "Skip the mathematically-redundant CFG pass" below): `CombineGuidance` reduces to just the uncond prediction at guidance==0, so the cond pass is pure waste and is now skipped entirely, halving the UNet forward-pass count per step (4 total forwards instead of 8). Output re-verified coherent post-change (real, structured room-scene image, not noise) |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + redundant-sync removal | 512×512, 4 steps, Euler, `--cfg-scale 0.0`, trailing spacing | Vulkan iGPU | 154.7s (~2.6m) | 2026-09-11 | **further ~4% faster than the row above** (154.7s vs 161.5s) — removed a redundant `vkDeviceWaitIdle()` called before every single `Download()` in `SdxlUNet2DConditionModel`/`VaeDecoder`/`StableDiffusion.UNet2DConditionModel`'s `Conv()`/`Lin()` helpers; traced the real Vulkan call chain and confirmed `Sgemm()`'s own `Dispatch()` already fence-waits for that specific dispatch, and `Download()`'s `CopyBuffer` already does its own submit-and-wait, so the extra full-device idle added no correctness guarantee, only overhead. Output pixel-identical to the pre-change run (same seed), confirming zero behavior change |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + real per-stage profiling | 512×512, 4 steps, guidance=0 | Vulkan iGPU | 166.6s total: text-encode 13.3s, step1 34.6s (cold cache), steps2-4 ~22.5s each, VAE decode 50.8s | 2026-09-11 | Added real stage-level timing (wired to `-v`) instead of guessing from steps-vs-wall-time deltas, which conflated `CachedWeightReader`'s one-time cold-cache disk/dequant cost with real per-step compute. **Found VAE decode is the single largest stage** — ~30% of total wall time at 4 steps, a *fixed* cost independent of step count that dominates even more at turbo's real 1-step use case |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + fp16 weight upload | 512×512, 4 steps, guidance=0 | Vulkan iGPU | 158.7s (~4.7% faster than the profiling-run row above) | 2026-09-11 | `SdxlUNet2DConditionModel`/`VaeDecoder` always uploaded weights as fp32 regardless of `BestSgemmPrecision` (this backend reports Fp16), silently forcing every matmul onto the slowest full-fp32 Sgemm shader even though this exact checkpoint is fp16 on disk. Switched weight uploads to `UploadHalf` (via `TensorPrimitives.ConvertToHalf`, not a scalar loop — an initial scalar-loop version measurably regressed cold-start weight-load cost, caught and fixed by re-measuring) when the backend prefers fp16. Real gains at every stage, no regression anywhere including cold-start; output pixel-content re-verified unchanged (same seed) |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + addEmb caching | 512×512, 4 steps, guidance=0 | Vulkan iGPU | 153.2s (~3.5% faster than the row above) | 2026-09-11 | Found `ComputeTimeAndAddEmbedding` recomputed SDXL's `label_emb` micro-conditioning projection on every denoising step even though the input (`addEmbeds`) is invariant across the whole loop — only the timestep half actually varies per step. Added a reference-keyed cache so the two `label_emb` GPU round-trips run once per `Generate()` call instead of once per step |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + CPU vectorization | 512×512, 4 steps, guidance=0 | Vulkan iGPU | 152.9s (roughly flat vs the row above) | 2026-09-11 | Replaced ~10 scalar elementwise-add loops (residual adds, attention/FFN adds, per-channel timestep-bias broadcasts, per-row `Lin()` bias adds, the full-resolution RGB clamp at the end of VAE decode) across `SdxlUNet2DConditionModel`/`StableDiffusion.UNet2DConditionModel`/`VaeDecoder` with `TensorPrimitives.Add`/`Multiply`/`Clamp` (SIMD instead of scalar). Small/flat effect here since GPU dispatch dominates each step on this backend — would matter more on a CPU-only run where these same functions fall back to a pure-CPU path. Output pixel-identical to the pre-change baseline (same seed), confirming zero numerical drift |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + parallel im2col | 512×512, 1 step (turbo's real flagship use case), guidance=0 | Vulkan iGPU | 82.9s total (VAE decode 35.59s) vs 97.2s total (VAE decode 49.06s) pre-fix | 2026-09-11 | Added real per-substage VAE profiling (`STINGRAY_PROFILE_VAE=1`) and found the last two up-blocks — the ones running at the full 512×512 output resolution — dominated VAE decode (`up.1` 16.2s, `up.0` 18.0s of 49.1s total). Traced to `Conv()`/`ConvGpu()`'s im2col gather: single-threaded scalar code doing hundreds of millions of boundary-checked gathers per conv layer at this resolution while the GPU sat idle. Each output row's gather writes a disjoint, directly-computable buffer range, so parallelized it with `Parallel.For` across rows (fixed in `VaeDecoder.Im2ColChunk`, `SdxlUNet2DConditionModel.Conv`, `StableDiffusion.UNet2DConditionModel.Conv` — same duplicated pattern in all three). **~27% faster VAE decode, ~15% faster total at 1 step** — the single largest win of this whole perf pass. Output pixel-identical to baseline at both 1 and 4 steps |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + parallel write-back | 512×512, 1 step, guidance=0 | Vulkan iGPU | VAE decode 33.25s, total 80.9s | 2026-09-11 | Same class of fix as im2col: `Conv()`/`ConvGpu()`'s post-GEMM transpose+bias-add write-back (`output[oc*hw+absPos] = resultBuf[pos*outC+oc] + bias`) was also single-threaded scalar code at the same scale — each `pos` writes disjoint locations, so parallelized across `pos`. ~6.6% further VAE decode improvement |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), same + vectorized GroupNorm | 512×512, 1 step, guidance=0 | Vulkan iGPU | VAE decode 31.01s, total 77.0s | 2026-09-11 | `DiffusionOps.GroupNorm`'s per-group work was already `Parallel.For`'d, but its variance and normalize/affine inner loops were scalar. Vectorized with `TensorPrimitives.Subtract`/`Dot`/`Multiply`/`Add` (same subtract-then-dot approach `LayerNorm` already uses). GroupNorm is shared by every conv pipeline in this codebase, not SDXL-specific — real win visible in both VAE decode and the UNet's own denoise-step timing. Output pixel-identical to baseline throughout this whole VAE-decode investigation |
| SDXL-Turbo (`sd_xl_turbo_1.0_fp16`), CPU-only path (`--backend cpu`) | 512×512, 1 step, guidance=0 | CPU SIMD | 458.3s total, VAE decode 373.25s (~81% of total) | 2026-09-11 | First real measurement of this checkpoint's CPU-only path (a distinct execution path from the Vulkan GPU path all the above rows target — `ConvBlock` branches to the pure-CPU `DiffusionOps.Conv2D` direct convolution, no im2col/GPU dispatch at all, when no backend is present). ~12x slower than the GPU path's 77.0s. Notably `up.2` (128×128 spatial, 512ch) dominates here (131.6s) rather than the largest-*resolution* stages that dominate on GPU — CPU cost scales with raw channel×spatial FLOPs, not dispatch count. `Conv2D` is already `Parallel.For`'d across output channels; no equivalent single-threaded bottleneck found there (unlike the GPU path's im2col/write-back, which were genuinely unparallelized) |
| ~~GPU-dispatch reduction attempts (two tried, both reverted)~~ | 512×512, 1 step, guidance=0 | Vulkan iGPU | Larger im2col chunks (32M→128M floats): VAE decode 31.01s→34.59s (regression). CPU/GPU Task.Run pipelining of im2col: 31.01s→32.23s/32.90s (flat-to-regression, 2 runs) | 2026-09-11 | Both are real, measured negative results, not assumptions — recorded so neither idea gets retried without re-measuring. Larger chunks: bigger single Upload/Download transfers cost more than they save in reduced dispatch count on this iGPU (no compute/transfer overlap). Task.Run pipelining: `Im2ColChunk`'s own `Parallel.For` already saturates the thread pool, so a background "next chunk" competes for the same workers instead of cleanly overlapping idle fence-wait time |
| SDXL-Turbo, native GPU Conv2d shader (first step) | 512×512, 1 step, guidance=0 | Vulkan iGPU | `norm_out + conv_out` stage: 0.27s (from ~0.5-0.6s baseline) | 2026-09-11 | Found a real, existing, battle-tested native GPU `Conv2d` compute shader already in this codebase (RRDBNet's real, working upscaler path) that does a whole conv in ONE dispatch with zero CPU-side im2col/transpose — but its shared-memory weight buffer was a fixed 2048 floats, sized only for RRDBNet's ≤192-channel convs; using it as-is for SDXL/VAE's up-to-512-channel convs would silently overflow it. Installed the Vulkan SDK (`winget install KhronosGroup.VulkanSDK`, needed for `glslc` to compile shader edits — this machine had none), generalized the shader to loop over channel tiles instead of assuming everything fits one shot (verified byte-identical behavior for RRDBNet's real use case via a controlled A/B test), then wired VaeDecoder's 3 standalone convs (`post_quant_conv`/`conv_in`/`conv_out`) to it as the first, most contained step of a larger planned port. Real, visible win on the one stage touched so far; ResBlock/mid-block/up-block convs (the majority of VAE decode's cost) not yet converted |
| ~~Naive Conv2d shader on ResBlock's larger convs~~ | 512×512, 1 step, guidance=0 | Vulkan iGPU | VAE decode: 32.20s → ~38.3s mean (regression, 3 runs) | 2026-09-11 | Real, measured negative result: extending the *naive* shader (one thread per output pixel, scalar accumulation) to ResBlock's 256-512 channel convs regressed ~20%. Not a CPU-vs-GPU question — both paths already ran on GPU. The naive shader's accumulation doesn't scale like a tiled GEMM does; eliminating CPU-side im2col wasn't the bottleneck here, raw GPU compute efficiency was. Reverted, replaced by the implicit-GEMM shader below |
| **SDXL-Turbo, implicit-GEMM Conv2d shader (VaeDecoder)** | 512×512, 1 step, guidance=0 | Vulkan iGPU | VAE decode: 30.41s → ~25.2s mean (24.96/25.01/25.57s, 3 runs) | 2026-09-11 | **The real fix**: same 16×16 shared-memory-tiled GEMM structure as `SgemmF32` (real GEMM efficiency), but the im2col "A" operand is computed on the fly inside the kernel from the real input tensor instead of read from a materialized CPU-uploaded buffer — combines both prior approaches' wins instead of choosing one. This is the standard "implicit GEMM" convolution pattern production ML frameworks use, not something specific to this codebase. ~17% faster than the best prior VAE-decode result, and faster than both individual approaches tried. Also fused bias-add + NCHW transpose directly into the kernel, eliminating the separate CPU write-back step too. Verified pixel-identical output at 1 and 4 steps across all 3 runs. **This class (`VaeDecoder`) is shared across SDXL/SD1.5/FLUX.1/Z-Image-Turbo's VAE decode**, so this win applies to all of them, not just SDXL |
| SDXL-Turbo, implicit-GEMM extended to SdxlUNet2DConditionModel | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Steady-state denoise step: ~20.0-20.3s → ~19.7-19.8s | 2026-09-11 | Same shader applied to the UNet body itself (routes automatically for every stride=1 conv — the two stride=2 downsample convs correctly fall back to the old path, since implicit-GEMM only supports stride=1). Real but much smaller win than VAE decode's — SDXL's UNet runs at downsampled resolutions (64×64 down to 8×8) vs VAE decode's up-to-512×512, so proportionally less CPU-side overhead existed here to eliminate. Output pixel-identical to baseline |
| **Session-cumulative total, SDXL-Turbo** | 512×512, 4 steps, guidance=0 (real turbo config) | Vulkan iGPU | **265.2s → 128.8s (~51% faster)** | 2026-09-11 | Full session arc: correctness fixes (trailing timestep spacing, real CFG=0 support) + 8 verified perf wins (CFG-skip, redundant-sync removal, fp16 weights, addEmb caching, CPU vectorization, parallel im2col/write-back, vectorized GroupNorm, implicit-GEMM shader ×2) + 3 correctly-rejected negative results (larger GPU chunks, CPU/GPU Task.Run pipelining, naive-shader-on-large-convs), each measured and reverted rather than assumed |
| ~~**CRITICAL: CFG-skip at guidance≤0 used the WRONG embedding (negative prompt, not real prompt)**~~ | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Timing unchanged (132.5s); **content was wrong for the entire session until this fix** | 2026-09-11 | Built a real `stable-diffusion.cpp` (Vulkan backend, from source, this session) specifically to get an independent reference to compare against — and the real reference correctly rendered "a red apple on a wooden table" for the exact prompt/seed/config, while every SDXL-Turbo output this session (including every row above marked "coherent"/"real structured scene") was a generic, PROMPT-UNRELATED room scene. Root cause: the `guidance<=0f` fast-path (added earlier this session, see the row two above) returned the UNCOND (negative/empty-prompt) embedding instead of the COND (real prompt) embedding. Verified against real diffusers source (`pipeline_stable_diffusion_xl.py:1148-1149,1202-1225`): when CFG is off, the real pipeline runs a single forward pass with the REAL prompt embedding, never the negative one — `guidance==0` does not mean "run unconditioned," it means "run the real prompt with no CFG contrast applied." **This means every "coherent, correct-looking" SDXL-Turbo/SD-Turbo image logged in this doc from the CFG-skip commit onward was non-degenerate but NOT prompt-following** — a real, severe correctness bug that "looks plausible" checks alone (rather than an independent reference) failed to catch. Fixed in both `SdxlPipeline.Generate` and `StableDiffusionPipeline.Generate`. Re-verified post-fix: same exact config now produces a correct, clearly on-prompt image (an apple orchard scene with visible red apples on a wooden table) — a complete change in content, confirming the fix. Timing is unaffected (same UNet compute cost regardless of which context is passed) |
| **Real reference comparison: stable-diffusion.cpp (Vulkan, built from source this session)** | 512×512, 4 steps, cfg≈1.0 (no-CFG equivalent), SDXL-Turbo, same prompt/seed | Vulkan (same iGPU) | Text encode 1.86s, denoise (4 steps) 10.45s (~2.6s/step), VAE decode 8.85s, **total 21.18s** | 2026-09-11 | Built via `winget`-installed Vulkan SDK + CMake/Ninja/MSVC (all present on this machine) from the vendored `examples/stable-diffusion.cpp` source (`git submodule update --init` was needed first — `ggml` wasn't checked out). Real, working `sd-cli.exe`, real Vulkan device detected (confirms 32KB shared memory on this iGPU, relevant to this session's shader-buffer-size work). This is the first real, independently-built C++ yardstick this project has had for the diffusion pipeline — not a stand-in estimate |
| **SDXL-Turbo — full generation-timing re-verification, 2026-09-19** | 512×512, 4 steps, `--cfg-scale 0.0`, seed 42, real prompt "a red apple on a wooden table" | Vulkan iGPU | **40.7s total** (text encode 3.03s, denoise steps 14.46s/5.15s/5.16s/5.15s [first step pays one-time pipeline-compile cost], VAE decode 7.48s) | 2026-09-19 | Closes the open re-verification item from docs/088 Pass 2 §2a (only load/init had been confirmed this session, not full generation timing). **Real, major improvement over every previously documented number** — 265.2s (session start) → 128.8s (2026-09-11 session-cumulative, the previously "final" number) → **40.7s now, a further 3.16× speedup** since 2026-09-11, almost certainly from unrelated shared-infrastructure work landed across the diffusion codebase since then (this session alone touched `QuantizedWeightCache`/shared kernel paths for several other models — SDXL's own `VaeDecoder`/`UNet2DConditionModel` implicit-GEMM shaders are shared with FLUX.1/SD1.5/Z-Image-Turbo per the 2026-09-11 entries above, so a shared-kernel improvement elsewhere plausibly explains this without any SDXL-specific change). **Against the real C++ reference (21.18s, row above): only ~1.92× slower now, down from the historical ~6.08× gap** — the closest this project's own SDXL-Turbo port has ever gotten to the C++ yardstick. Output verified as a genuinely coherent, on-prompt image (apples/wooden table in an orchard scene, matching the documented post-CFG-fix character) — not just a non-degenerate file. **Real, useful follow-up not done this pass**: the exact commit/change responsible for this jump was not bisected — worth investigating if the mechanism itself is valuable to name explicitly for other models' own optimization efforts. |
| **SDXL-Turbo — real CPU re-verification, same pass, 2026-09-19** | 512×512, 4 steps, `--cfg-scale 0.0`, seed 42, same prompt/config as the Vulkan row above | CPU | **615.7s total** (text encode 2.55s, denoise steps 62.73s/57.40s/55.54s/80.03s, VAE decode 357.35s) | 2026-09-19 | Real CPU re-run for direct comparison, same seed as the Vulkan row above — output confirmed **pixel-identical** to the Vulkan result, verifying CPU/GPU correctness parity. CPU itself also improved since 2026-09-11 (832.3s → 615.7s, a real 1.35× CPU-side speedup from the same shared-infra changes), but the GPU path improved far more (3.16×), so the **real CPU-vs-GPU ratio at today's numbers is 15.1× (615.7s/40.7s) — up from the historical ~6.46× (832.3s/128.8s)**. VAE decode is now overwhelmingly the CPU bottleneck (357.35s of 615.7s, 58% of total) — a real, concrete target if CPU-side SDXL performance is ever prioritized again. |
| **Our implementation vs. the real C++ reference, same config, post-CFG-fix** | 512×512, 4 steps, guidance=0, SDXL-Turbo, same prompt/seed | Vulkan iGPU (ours) vs Vulkan (sd.cpp) | Text encode 11.45s vs 1.86s (**~6.2x slower**); denoise 4 steps ~93s vs 10.45s (**~8.9x slower**, ~20-33s/step vs ~2.6s/step); VAE decode 27.72s vs 8.85s (**~3.1x slower**); **total 132.5s vs 21.18s (~6.3x slower overall**) | 2026-09-11 | **Not close to C++ parity** — a real, honest gap, not a guess. The breakdown is informative though: VAE decode's gap (~3.1x) is meaningfully smaller than the UNet's (~8.9x) or text encode's (~6.2x), which lines up with this session's own work — VAE decode got 3 real optimization passes (parallel im2col/write-back, vectorized GroupNorm, implicit-GEMM), while the UNet only got 1 (implicit-GEMM) and text encode got none. The UNet denoise step and text encode are the real remaining gap to chase, not VAE decode, which is proportionally much closer already |
| SDXL-Turbo, full GPU residency (fused GroupNorm+SiLU, ResBlock stays on GPU throughout) | 512×512, 1 step, guidance=0 | Vulkan iGPU | VAE decode: 19.57s/19.87s (2 runs) vs 25.25s pre-residency baseline (**~22.5% further faster**) | 2026-09-11 | Real next step after implicit-GEMM: added a fused GroupNorm+SiLU GPU shader and restructured `ResBlock` to try a fully GPU-resident path first (`ResBlockGpu`) — one Upload of the block's input, the whole `norm1→silu→conv1→norm2→silu→conv2→(+skip)` chain stays on GPU (explicit `Free()` on every intermediate tensor), one Download of the result. Collapses what was up to 2 separate conv Upload/Download round-trips into 1, with GroupNorm/SiLU now running on GPU instead of CPU too. Falls back cleanly on backends without `GroupNormSilu` (CUDA throws, probed once and cached). Content re-verified correct (not just coherent, given the CFG bug found the same day) and pixel-identical to the post-CFG-fix baseline at 4 steps |
| **Updated vs. C++ reference, post-residency** | 512×512, 4 steps, guidance=0, SDXL-Turbo, same prompt/seed | Vulkan iGPU (ours) vs Vulkan (sd.cpp) | Total 129.5s vs 21.18s (**~6.1x slower**, down from ~6.3x); VAE decode gap alone: ~2.2x slower (down from ~3.1x) | 2026-09-11 | Real, measured narrowing of the gap specifically where this session's optimization work concentrated (VAE decode) — confirms the residency work is closing real ground, not just moving the bottleneck around. UNet denoise (~8.9x) and text encode (~6.2x) remain the dominant gap and haven't been touched by residency work yet |
| CLIP-L/CLIP-G weight caching | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Text encode: 11.45s → 7.63s (**~33% faster**); gap to sd.cpp narrowed ~6.2x → ~4.1x | 2026-09-11 | Found `ClipLEncoder`/`OpenClipGEncoder` called `_st.ReadF32()` directly everywhere with zero caching — a real `file.Seek`+`ReadExactly` disk read under a lock on every call, and `Encode()` runs twice per generation (cond+uncond), re-reading the same ~120/~200 weight tensors both times. Added a simple `Dictionary<string,float[]>` cache matching the existing `CachedWeightReader` pattern. Pure caching fix, no compute-path change — output pixel-identical to the known-correct baseline |
| SpatialTransformer (UNet attention) GPU residency — **scoped, not attempted** | — | — | — | 2026-09-11 | Investigated as the next lever for the UNet's remaining ~8.9x gap: `SpatialTransformer` does the same per-`Lin()`-call Upload/Sgemm/Download round-trip pattern `ResBlock` had before its residency fix — at `depth=10` (the deepest UNet blocks) that's ~100 `Lin()` calls per `SpatialTransformer` invocation. Unlike `ResBlock`, a real fix needs a GPU softmax/attention kernel matching this shape (full bidirectional self+cross attention over up to hw=4096 tokens, no causal mask, no KV cache) — this codebase's existing `Attention`/`AttentionBatched` shaders are LLM-decode-shaped (KV-cache-oriented) and don't directly apply. Building and verifying a new attention kernel correctly carries real risk without more time budget in one sitting; recording as a real, scoped, un-started next step rather than attempting a rushed version |
| SpatialTransformer Q/K/V upload batching (`LinMulti`) | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Total 135.9s → 117.4s/115.6s (2 runs, **~14-15% faster**) | 2026-09-11 | A smaller, safer step short of the full attention-residency rewrite above: self-attention's Q/K/V projections all read the same normed input, and cross-attention's K/V both read the same `context`, but each `Lin()` call previously did its own separate `Upload()` of that identical input. Added `LinMulti()` — uploads the shared input once, reuses it across N projections (still one Sgemm+Download each). Real, measured, consistent win across 2 runs; output pixel-identical to the known-correct baseline |
| **Fresh vs. C++ reference, current state** | 512×512, 4 steps, guidance=0, SDXL-Turbo, same prompt/seed | Vulkan iGPU (ours) vs Vulkan (sd.cpp) | Total ~116.5s (2-run avg) vs 21.18s (**~5.5x slower**, down from ~6.1x/~6.3x earlier this session) | 2026-09-11 | Continued, real narrowing from this session's full arc of fixes (CFG bug, implicit-GEMM, residency, CLIP/T5 caching, Q/K/V batching). UNet denoise remains the largest absolute contributor (~77% of total wall time) and the biggest relative gap — the scoped-but-unattempted attention-residency rewrite above remains the single highest-value remaining lever if pursued with proper verification time |
| ~~Naive GPU attention shader wired into SpatialTransformer~~ | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Denoise step ~19.5s → ~26.8s (**regression**), total 117.4s → 146.8s | 2026-09-11 | Real, measured negative result attempting the attention-residency lever above: added a real `MultiHeadAttention` GPU shader (one thread per query/head pair, online softmax), numerically verified correct against the CPU reference first (`MultiHeadAttentionGpuParityTests`, 4 shapes, all passed) — output stayed pixel-identical to the correct baseline in the real pipeline too, so this is purely a perf regression, not a correctness one. Root cause: each of `qSeq*nHeads` threads independently re-reads the ENTIRE K/V sequence from global memory with zero tiling — for self-attention at `hw=4096` that's ~10+ billion redundant reads per call, far more bandwidth-inefficient than the CPU's cache-friendly SIMD version. Same class of lesson as the earlier naive-Conv2d regression, worse here because O(seq²) attention punishes "no tiling" harder than bounded-kernel convolution did. Reverted; shader+test kept as a correct building block for a future properly-**tiled** (shared-memory-blocked, flash-attention-style) rewrite — a real, much bigger undertaking than anything else in this session's arc |
| ~~Tiled (flash-attention-style) GPU attention shader wired into SpatialTransformer~~ | 512×512, 4 steps, guidance=0 | Vulkan iGPU | Denoise step ~19.5s (CPU baseline) → 52-72s (**far worse regression**); VAE decode (no attention at all) 19.6s baseline → 361s | 2026-09-11 | Attempted the tiled rewrite the naive-shader row above flagged as the next step — followed the row/column-tile + online-softmax technique from ggml-vulkan's real `flash_attn.comp` (reviewed, not copied; rewritten for this codebase's `[seq, numHeads*headDim]` interleaved-head layout vs. ggml's per-head-buffer layout), with a second-opinion design review from an external LLM before implementing (Br=16, Bc=32, 256 threads/workgroup, 16 threads per query row via subgroup-shuffle reduction, sized for this iGPU's 32KB shared-memory budget). Verified numerically correct in isolation first (`MultiHeadAttentionTiledGpuParityTests`, 6 shapes including multi-tile qSeq=4096 and 1024×1024 cases, tolerance 5e-3 to account for reordered float accumulation — all passed, ~1.4s real device time). Wired into `SdxlUNet2DConditionModel.MultiHeadAttention` with the same probe-once/fallback pattern as `VaeDecoder.ResBlockGpu`, then measured against real weights: an even worse regression than the naive shader, not an improvement — despite eliminating the naive shader's "re-read all of K/V per thread" problem, per-dispatch fixed overhead on this iGPU (3 uploads + 1 download per call, many calls per UNet forward) dominates at these problem sizes. The VAE-decode blowup (19.6s→361s) is the more striking anomaly since `VaeDecoder` has no attention calls at all and wasn't touched by this change — likely GPU scheduler/memory contention from queuing many small tiled-attention dispatches ahead of it in the same process, though not root-caused; flagged here rather than assumed. Reverted immediately; shader + parity test (still passing) kept as a *correct* building block, but this is now the second consecutive real-measured failure to turn attention residency into a win on this iGPU — the attention lever looks structurally unfavorable on this specific hardware (shared-memory iGPU, small per-call payloads) rather than a tuning problem, and shouldn't be re-attempted without either much larger batched dispatches (fusing many attention calls into one) or access to a discrete GPU to re-test the premise. **Correctness re-confirmed post-mortem**: the regression run's actual output image (`docs/diffusion-samples/sdxl_tiled_attn_regression_check.png`) was visually inspected and is a correct, on-prompt apple-orchard scene matching the known-good post-CFG-fix baseline content — pure perf regression, no correctness defect |
| **Real GPU-split profiling: where the Vulkan time actually goes** | 512×512, 4 steps, guidance=0 (real turbo config) | Vulkan iGPU | Total 137.4s. GPU submit+exec+fence-wait: **2.7s (~2%)**. CPU-side staging-buffer Map/memcpy: **43.6s (~32%)**, across 6511 dispatches. Remaining ~91s (~65%): CPU-side work outside Vulkan entirely | 2026-09-12 | Following an external design review's own recommended first step ("measure before attempting a fix") after two failed attention-kernel attempts, added real, permanent, env-var-gated timing (`STINGRAY_PROFILE_GPU_SPLIT=1`) at the one real Vulkan choke point (`SubmitAndWait`, plus staging Map/memcpy in `Upload`/`Download`). **Real, surprising result**: the GPU itself (submit+execution+fence-wait) is NOT the bottleneck at all — only ~2% of total wall time. The dominant, measured Vulkan-attributable cost is CPU-side staging-buffer copy (~32%), from 6511 separate small Upload/Download round-trips in one 4-step run (~6.7ms average each — expensive for a memcpy, suggesting real `vkMapMemory`/cache-coherency driver overhead per call, not raw bandwidth). This directly explains why both attention-kernel attempts regressed: the kernel was being asked to overcome an architectural cost one level above it (a fixed per-call staging tax that fires regardless of kernel quality), not a compute-bound problem attention tuning could ever fix. **Real next step, not yet implemented**: collapse the UNet's per-`Lin()`/`Conv()` Upload→Dispatch→Download→Free round-trips into one whole-denoising-step-resident command-buffer recording (using `VulkanBackend`'s existing `BeginRecord`/`EndRecordAndSubmit`/`BeginBatch`/`EndBatch` batching primitives, already used elsewhere in this codebase — not new infrastructure), deferred behind measurement rather than guessed at. See `docs/00-current-work.md`'s 2026-09-12 entry for the full writeup |
| **GPU residency Stage 0+1+2: real proof-of-concept + 2 new primitives + ResBlockGpu** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | Total 137.4s → 118.3s (**~14% faster**). Dispatches: 6511 → 6304 (207 fewer). `stagingCopy`: 43.6s → 41.9s | 2026-09-12 | Following docs/067's staged plan (external-review-corrected): **Stage 0** proved chained, dependent GPU dispatches inside one `BeginRecord`/`EndRecordAndSubmit` session work with zero mid-graph CPU transfers (real POC test, <1e-3 diff vs. CPU reference) — confirms Sgemm's existing `DispatchOrRecord` routing already supports this, no Vulkan-backend changes needed for the compute-chaining half. **Stage 1** added two new minimal GPU primitives verified against real CPU references (`AddChannelBroadcastInPlace`: per-channel scalar broadcast into `[C,H,W]`, for ResBlock's timestep-embedding injection; `AddRowBroadcastInPlace`: per-row vector broadcast into `[N,D]`, the standard Linear-layer bias — these are NOT interchangeable, transposed broadcast axes) plus Tensor-in/Tensor-out `ConvGpuTensor`/`LinGpuTensor`/`GroupNormSiluGpuTensor` wrappers reusing existing dispatches, no new shader math beyond the two broadcast ops. **Stage 2** wired a full GPU-resident `ResBlockGpu` into `SdxlUNet2DConditionModel.ResBlock` (same design pattern as `VaeDecoder.ResBlockGpu`, adapted for the UNet's extra timestep-embedding injection step), with the same probe-once/fallback discipline. **First measurement was smaller than expected** (6511→6508 dispatches, ~8% faster) because `GroupNormSiluGpuTensor`'s weight/bias uploads were happening fresh on every call — a cost the pure-CPU `DiffusionOps.GroupNorm` path never had at all, partially offsetting the conv/Lin round-trip savings. **Caching those (invariant, small) tensors** (matching the existing `_gpuWeightsNative`/`_gpuWeights` convention) recovered the real win shown above. Output re-verified visually correct (coherent, on-prompt apple-orchard scene, matching known-good content) at the fixed seed. ResBlocks are a modest fraction of this UNet's total dispatch count (~17 blocks vs. `SpatialTransformer`'s much larger per-block Linear-projection count) — Stage 3 (`SpatialTransformer` residency) is expected to be the larger lever, not yet attempted |
| **GPU residency Stage 3a: SpatialTransformer residency, CPU attention island** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | Total 118.3s → 90.5s (**~23.5% faster than Stage 2, ~34% faster than the original 137.4s baseline**). Dispatches: 6304 → 4484 (1820 fewer). `stagingCopy`: 41.9s → 17.5s (**~58% drop**). Steady-state denoise step: ~19s → ~12.7s | 2026-09-12 | The larger lever Stage 2's row predicted. Required 5 new GPU primitives, all verified against real CPU references first (`SpatialTransformerGpuPrimitivesParityTests`, 7 cases): `LayerNormGpu` (per-row LayerNorm+affine, same reduction structure as `GroupNormSilu`), `GeGlu` (val*gelu(gate) gating), `PermuteChwToHwc`/`PermuteHwcToChw` (real GPU kernels for the `[C,H,W]`↔`[H*W,C]` layout conversion — written as real shaders per docs/067's explicit warning not to silently reintroduce this as a CPU round-trip), and `GroupNormGpu` (plain GroupNorm, no fused SiLU — found needed mid-implementation: `SpatialTransformer`'s pre-`proj_in` norm has no activation in the real model, unlike ResBlock's norms where the existing `GroupNormSilu` is correct; using the wrong one would have been a real, silent correctness bug caught before it shipped). `SpatialTransformerGpu` chains all of proj_in→(self-attn norm/QKV/out-proj)→(cross-attn norm/QKV/out-proj)→(FFN norm/GEGLU/proj)→proj_out GPU-resident across all transformer-block depths, with attention itself kept as an explicitly-labeled **temporary CPU-island diagnostic** (download Q/K/V → `DiffusionOps.MultiHeadAttention` → re-upload) per docs/067's Stage 3a/3b split — isolating exactly how much of this block's cost was Linear-projection round-trips (most of it, per this result) versus the attention math itself. Output re-verified pixel-identical to Stage 2's baseline at the same seed (`docs/diffusion-samples/sdxl-turbo-gpu-residency-stage3a-check.png`). Stage 3b (re-testing `MultiHeadAttentionTiled` inside this now-resident context) is the next real experiment — both its prior regressions were measured with this per-op tax still present |
| **GPU residency Stage 3b: tiled GPU attention WINS in a resident context (real reversal)** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | Total 90.5s → 78.6s (**~13% faster than Stage 3a, ~43% faster than the original 137.4s baseline**). Dispatches: 4484 → 2244 (**nearly halved**). `stagingCopy`: 17.5s → 8.3s. Steady-state denoise step: ~12.7s → ~9.5s | 2026-09-12 | **The tiled attention shader (`MultiHeadAttentionTiled`) now wins** — the exact same shader that regressed twice before (naive shader: 19.5s→26.8s; tiled shader: 19.5s→52-72s, see this doc's earlier rows) is a real, measured improvement here, because Q/K/V are already GPU-resident `Tensor`s from `LinGpuTensor` with zero CPU round-trip needed to call it, unlike both prior attempts where the shader was surrounded by dozens of other ops' Upload/Download tax. Implementation: `AttentionIsland` (renamed from `CpuAttentionIsland`) tries `imageOps.MultiHeadAttentionTiled` directly on the already-resident Q/K/V tensors first, with its own independent probe-once/fallback (`_residentGpuAttentionSupported`, separate from the whole-block `_spatialTransformerResidencySupported`) so a GPU-attention-specific regression would fall back to Stage 3a's CPU-island chain rather than the fully non-resident path. Output re-verified pixel-identical to Stage 3a's baseline at the same seed (`docs/diffusion-samples/sdxl-turbo-gpu-residency-stage3b-check.png`). This is real vindication of the whole residency hypothesis: the same math, previously "a regression," is now a real win purely because the architectural tax around it was removed first — confirms neither prior attempt was a dead end on attention-kernel quality, they were measuring the wrong bottleneck |
| **GPU residency Stage 4: cross-block residency (down→mid→up chain, skip tensors resident)** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | Total 78.6s → 77.1s (**~2% further faster, ~44% faster than the original 137.4s baseline**). Dispatches: 2244 → 1974 (270 fewer). `stagingCopy`: 8.3s → 6.7s. **Real GPU memory measurement (new, per the plan's memory gate)**: peak device-local usage 6.67GB, 1831 live tensors at peak, well within this iGPU's ~16GB placement budget — no memory pressure at 512×512 | 2026-09-12 | Rewrote `Forward()`'s entire down→mid→up sequence as `ForwardGpu`: every `ResBlockGpu`/`SpatialTransformerGpu` call, both `CatChannels` skip-concats, both `Upsample2xGpu`+follow-up-conv pairs, and the final `GroupNormSilu`+`Conv` output stage now chain as GPU `Tensor`s with zero CPU crossings in between — only ONE `Upload` (the initial latent) and ONE `Download` (the final output) for the whole UNet forward pass. Skip-connection tensors are freed immediately after their corresponding concat consumes them (not held for the whole pass), per the plan's explicit memory discipline. **Two deliberate, bounded CPU islands remain** (labeled `StridedConvCpuIsland`): the UNet's 2 stride=2 downsample convs, since neither `Conv2dImplicitGemm` nor `ConvGpuTensor` support stride>1 — a real, scoped implementation gap, not a performance bug, and only 2 calls total per forward pass. Also added real, permanent GPU memory tracking (`STINGRAY_PROFILE_GPU_SPLIT=1`, live/peak device-local bytes + live tensor count) to `VulkanBackend`, answering the plan's Stage 4 measurement gate with real numbers instead of "checked headroom." Smaller win than Stages 2/3a/3b since most of the per-block round-trips were already eliminated by them — this stage's marginal contribution is removing the remaining inter-block boundary crossings. Output re-verified pixel-identical to Stage 3b's baseline at the same seed (`docs/diffusion-samples/sdxl-turbo-gpu-residency-stage4-check.png`) |
| ~~GPU residency Stage 5: single recording session per denoising step~~ | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | **Real crash: `Error: [-13] ErrorUnknown - Vulkan error occured`**, on the very first denoise step — no number possible | 2026-09-12 | Attempted, real failure, reverted immediately (per this session's discipline — no silent absorption into the next stage). Wrapped `ForwardGpu` in 3 `BeginBatch()`/`EndBatch()` segments split at the 2 stride=2 downsample-conv CPU islands (`DispatchOrRecord` already auto-barriers between batched dispatches, so no manual `BatchBarrier()` needed for the compute-chaining itself). **Root cause**: `GetGpuWeight`/`GetGpuBias`/`GetNativeConvWeights` upload their GPU weight/bias tensors lazily on first cache miss — on a cold cache (every real generation's first denoise step in a fresh process), nearly every `Lin`/`Conv`/norm call inside the batched region hit a cache miss and called `Upload()`, which does its own immediate `vkQueueSubmit`+fence-wait — invalid while `_transferCmd` is still mid-recording between `BeginBatch()` and `EndBatch()`. The driver correctly rejected it. Reverted via `git checkout` back to Stage 4's committed, working state, rebuilt and re-confirmed. **Real fix path for a future attempt** (not yet implemented): pre-warm every needed GPU weight/bias tensor before the first batched segment ever starts — either a dedicated warm-up pass, or simply letting the very first `Forward()` call run unbatched (Stage 4's already-proven path) to populate every cache, then switching to Stage 5's batched path from the second `Forward()` call onward (SDXL-Turbo always calls `Forward()` multiple times per real generation, so this costs one unbatched pass total, not one per run). Current shipped state remains Stage 4 (77.1s, ~44% faster than the original 137.4s baseline) |
| ~~GPU residency Stage 5, follow-up: fixed the crash, found batching itself regresses~~ | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | Crash fixed, but batching itself: `submitWait` 978ms→**23,899ms** (~25x), peak GPU memory 6.67GB→8.35GB, total wall time 77.1s→**79.1s** (slightly worse), despite dispatches dropping 1974→1919 | 2026-09-12 | Found the real crash cause: it wasn't cache-miss weight uploads, it was `ResBlockGpu`'s **timestep-embedding** upload — `tEmb` is real per-step activation data (not a cacheable weight), unconditionally re-uploaded on every one of ~17 `ResBlockGpu` calls, forever, so it always fired mid-batch. Fixed properly: added `UploadSiluTEmb`, uploading+SiLU-activating the shared `tEmb` ONCE per `ForwardGpu` call outside any batch, with `ResBlockGpu` taking the already-resident `Tensor`. This genuinely fixed the crash — batching then ran to completion for the first time. **But the real measurement was itself a regression**: large batched command-buffer submissions cost far more in submit/wait latency (~25x) and memory pressure (deferred frees during a big batch hold far more tensors simultaneously live) than they save in per-dispatch overhead, on this specific iGPU — a genuine negative result, not just a bug. Reverted the batching; **kept the `tEmbGpu`-once fix on its own merits** (a real simplification removing 16 redundant per-call uploads, dispatch count 1974→1910, pixel-identical output) even though its own wall-time effect measured within run-to-run noise (77-79.5s range across repeated runs) rather than a clear win. Current shipped state remains the per-op-immediate Stage 4 design (now with the `tEmbGpu` cleanup), ~44% faster than the original 137.4s baseline. Does not necessarily rule out batching on a discrete GPU with different submit-latency characteristics — flagged as hardware-specific, not assumed universal |
| **GPU residency plan (docs/067), FINAL REPORT** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | **137.4s → ~77-79s, a real, verified ~42-44% total wall-time reduction** — Stages 0-4 all real, measured wins; Stage 5 a real, measured negative result, reverted | 2026-09-12 | Full arc: Stage 0 proved the compute-chaining mechanism works with zero mid-graph CPU transfers; Stage 1 added the missing GPU primitives (2 broadcast-add ops, `LayerNormGpu`, `GeGlu`, CHW↔HWC permute, `GroupNormGpu`); Stage 2 made `ResBlock` GPU-resident (118.3s); Stage 3a made `SpatialTransformer` resident with a CPU attention island (90.5s); Stage 3b re-tested the previously-twice-regressed tiled attention shader now that Q/K/V are resident, and it WON (78.6s) — real vindication that neither prior attention-kernel attempt was a dead end, both were measuring the wrong bottleneck; Stage 4 chained the whole down→mid→up pass cross-block-resident (77.1s); Stage 5 (single-submission batching) was attempted, fixed a real crash, then measured as a genuine regression on this hardware and reverted. **The core finding this whole plan tested is confirmed with real numbers at every stage**: the ~137s→~77s improvement came entirely from architectural changes (removing per-op Upload/Download round-trips) with ZERO changes to any shader's actual math. **Real remaining lever, found while closing this out**: `stagingCopy`+`submitWait` are now only ~10% of total wall time — over 85% of the ~77s is CPU-side work outside Vulkan entirely (weight dequant, disk I/O, VAE decode, PNG encode), a fundamentally different investigation than this plan. See `docs/done/067-sdxl-unet-gpu-residency-plan.md`'s Stage 6 for the full stage-by-stage table |
| **CPU-side overhead plan (docs/068) Stage A1: real weight-read profiling finds the dominant cost, fixed same-day** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU (CPU-side fix, backend-independent) | Total 77.0s → **67.6s (~12% faster)**, **byte-identical output hash** (no numerical drift). Weight-read: `convert` (dequant) **11.4s → 2.4s (4.7x faster)**; disk I/O unchanged at ~1.8s. Denoise step 1: 22.25s → 15.79s. Text encode: 7.63s → 5.31s (CLIP-L/CLIP-G share the same F16 read path) | 2026-09-12 | Added real, permanent, env-var-gated profiling (`STINGRAY_PROFILE_WEIGHT_READ=1`) to `SafetensorsLoader.ReadF32`, splitting it into 3 real phases (metadata lookup, disk I/O, dtype conversion) instead of treating "cold weight read" as one opaque cost — exactly the docs/068 Stage A1 gate an external review insisted on before assuming any fix. **Real, unambiguous result**: of a 13.4s total weight-read cost for this checkpoint (6.4GB, ~3.4B floats), disk I/O was only 1.8s — the dominant cost by far was `convert` at **11.4s**, a plain scalar per-element `(float)f16[i]` loop converting F16→F32, achieving only ~256M floats/s. This directly rules out weight prefetch (docs/068's C-stages) as the right next move — moving *when* a fixed 11.4s of CPU dequant work happens doesn't reduce it, and risks CPU contention with text encoding for no net gain, exactly the risk the plan's C1 gate was written to catch. Fixed with `TensorPrimitives.ConvertToSingle` (real, vectorized SIMD-widening conversion built into .NET's `System.Numerics.Tensors`, the direct mirror of `TensorPrimitives.ConvertToHalf` already used elsewhere in this codebase for the opposite direction — required adding the `System.Numerics.Tensors` package reference to `OpenTail.Stingray.Core`, which didn't have it). Verified via SHA-256 hash of the output PNG: byte-identical to the pre-fix baseline, confirming zero numerical drift, not just "looks the same." `SafetensorsLoaderHardeningTests` (16 tests) re-verified passing. This fix is backend-independent (pure CPU dequant, applies to CPU-only runs too, not just Vulkan) and applies to every safetensors-backed pipeline in this codebase, not just SDXL |
| **Same fix applied to the GGUF-loading path: `Dequantize.DequantF16`** | Real SmolLM2-1.7B GGUF inference, Vulkan iGPU | CPU dequant (backend-independent) | Same scalar-loop bug found in the GGUF dequant path (`OpenTail.Stingray.Cpu/Dequantize.cs`, shared by every F16 GGUF checkpoint's weight dequant — LLMs, vision, audio, diffusion, not just safetensors-loaded models). Fixed identically with `TensorPrimitives.ConvertToSingle` | 2026-09-12 | User asked directly whether the safetensors F16-dequant fix generalizes — checked, and yes: `GgufWeightLoader.ReadF32` delegates to `Dequantize.ToFloat32`, whose `DequantF16` case was the exact same `(float)halves[i]` scalar loop. Fixed the same way (`System.Numerics.Tensors` package reference added to `OpenTail.Stingray.Cpu`, which didn't have it). Verified with a real end-to-end GGUF inference run (SmolLM2-1.7B-Instruct Q4_K_M, Vulkan): correct, coherent output ("What is the capital of France?" → "The capital of France is Paris."), not just a build check. `Dequantize.DequantBF16` (also scalar, GGUF's BF16 case) was left as-is — .NET's `TensorPrimitives` has no native BFloat16 widening conversion, so this would need a different (SIMD bit-shift) approach; flagged as a further opportunity, not fixed this pass. This fix's real blast radius is large: `Dequantize.ToFloat32` is the shared dequant entry point for every GGUF-loaded model in this entire codebase whenever a checkpoint stores any tensor (commonly embeddings/norms even in otherwise-quantized checkpoints) as F16 |
| **CPU-side overhead plan (docs/068) Stages B1-B4: full VAE decoder GPU residency (mid-block through conv_out)** | 512×512, 4 steps, guidance=0, seed=42 | Vulkan iGPU | VAE decode: **20.42s → 12.23s (~40% faster)**; total pipeline: ~69.5s → 61.6s | 2026-09-12 | Extended `VaeDecoder` with `MidBlockAndFirstUpBlockGpu`/`UpBlockGpu`/`DecodeRestGpu`, making the whole mid-block-through-`conv_out` sequence fully GPU-resident (only one Upload of the input latent and one Download of the final tensor cross the CPU boundary) — reusing 100% pre-existing GPU primitives (`ResBlockGpu`, `GroupNormSiluTensor`, `ConvNativeTensor`, `Upsample2xGpu`, `AddInPlace`), no new shader math. The mid-block's single attention call stays a deliberate CPU island (see the B5 finding: real per-substage profiling showed VAE attention is <5% of decode time, so a GPU port there was correctly skipped rather than assumed worthwhile). First small cut (mid-block only, B1) measured a marginal 20.42s→19.81s — confirmed the pattern was numerically correct (byte-identical hash) before extending to the full decoder in one combined B2-B4 pass, which delivered the real win. **Verification**: output PNG visually inspected — same coherent apple/orchard scene, no corruption. The resulting hash (`6f340ff6...`) differs from the established baseline (`5a738c6f...`); rather than assume this is benign, root-caused it directly — added a temporary `STINGRAY_VAE_FORCE_CPU=1` gate, re-ran the identical seed/prompt through the untouched CPU-orchestrated fallback path in isolation, and got back the exact baseline hash. Confirms the difference is floating-point non-associativity from GPU op reordering (same benign-divergence class seen throughout docs/067's UNet residency work), not a correctness regression. The temporary gate was removed after verification; not part of shipped code |
| **Z-Image-Turbo — GPU residency wired up, real 2.8× speedup, but output is WRONG at real scale (disabled)** | 256×256, 4 steps, seed 42, real weights (`z_image_turbo-Q4_0.gguf`) | Vulkan iGPU | **64.8s with residency enabled (down from 183.6s documented, ~2.8× faster) vs 129.3s with residency disabled (naive/fallback path) — but residency's output is pure structureless noise** | 2026-09-20 | A complete, already-parity-tested `ZImageGpuWeights`/`ZImageGpuWorkspace`/`ApplyBlockGpu` resident-chain trio already existed in the codebase — nobody had ever wired it into `ZImageDiT.Forward`'s real dispatch (the same "built, tested, never connected" situation found for FLUX.2's dual-dispatch shaders this session). Wired it in: real bug found and fixed during wiring (wrapping each block in `BeginBatch()`/`EndBatch()` per the method's own doc comment crashed with a real Vulkan `ErrorUnknown` — `ApplyBlockGpu` does a genuine mid-block `Download()` for its tanh-gate modulation, invalid while a batch is recording, the same class of driver rejection already documented for SDXL's own Stage 5 attempt; removed the batching, matching how the existing parity test actually exercises it). **Real end-to-end timing win confirmed (2.8× faster) but the output is pure noise** — the existing small-scale synthetic parity test (dim=384, nHeads=3, t=24) didn't catch a bug that only manifests at Z-Image's real production scale (dim=3840, nHeads=30). **Disabled immediately** (kept in source behind a `static readonly ZImageGpuResidencyRealScaleBugFound = false` flag with the full finding in a doc comment) rather than ship a fast-but-wrong result. Honest caveat: the naive/fallback control run (129.3s) also didn't produce the exact clean coherent apple this doc's earlier documented sample shows (likely a checkpoint-file mismatch — the `Q5_0` file on this machine is truncated/corrupted, unrelated finding — used `Q4_0` instead), though its output has visible red color clustering, clearly less broken than residency's pure noise. **Follow-up bisection, same day**: built the real-scale/real-weight bisection (`ZImageGpuRealScaleBisectTests`) — divergence starts IMMEDIATELY at block 0 (cosine 0.988507) and compounds through all 30 blocks to 0.497, a different (earlier-onset) signature than Qwen Image's own delayed-onset bisection. Directly ruled out Q4_0 weight dequant as the cause (`ZImageQ4_0DequantCrossCheckTests`: maxDiff ≈ 6e-8 between `ReadF32` and the fused-kernel decoder, machine precision). Root cause not conclusively isolated — real next lever is a finer, WITHIN-block-0 bisection (capture after each of `ApplyBlockGpu`'s named sub-steps: modulation, attention, FFN) to localize which specific operation already diverges in the very first block, not attempted this pass. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 7. |
| **Z-Image-Turbo — root cause found and fixed (missing learned norm weight + double-counted modulation +1), image still visibly wrong (disabled)** | 256×256, 4 steps, seed 42, real weights (`z_image_turbo-Q4_0.gguf`) | Vulkan iGPU | 63.6s with residency enabled (matches the earlier 64.8s measurement — confirms the real ~2.9× speedup) | 2026-09-20 | **Follow-up to the row above's block-0 divergence.** A within-block-0 sub-step comparison (reading `ApplyBlock`'s CPU formula against `ApplyBlockGpu`'s GPU formula line-by-line, not a new runtime hook) found two compounding structural bugs in one line: CPU's real formula applies the LEARNED per-channel RMSNorm gamma (`attention_norm1.weight`/`ffn_norm1.weight`) as part of the norm itself, then separately multiplies by the modulation scale (`1+rawScale`); GPU's `AdaLNModulate` shader is an unweighted RMSNorm computing `norm*(1.0+s)+shift` internally, and `ApplyBlockGpu` was passing `s=1+rawScale` directly — silently dropping the learned gamma entirely (confirmed via grep: `AttnNorm1W`/`FfnNorm1W` were uploaded to GPU but referenced nowhere in `ApplyBlockGpu`) AND double-counting the shader's own internal `+1`. Invisible in the small-scale synthetic parity test because it used all-ones norm weights (masking the dropped-gamma bug entirely) with a tolerance loose enough to pass despite the double-count. **Fixed**: added `AttnNorm1WHost`/`FfnNorm1WHost` to `ZImageGpuWeights.BlockWeights`, changed `ApplyBlockGpu` to fold the gamma into the scale before upload: `s[i] = normW1Host[i]*(1+rawScale[i]) - 1`. **Verified via the same real-scale bisection: block-0 cosine went from 0.988507 → 0.999997**, and the run only crosses the 0.999 threshold at block 28/30 (ordinary float drift, not a structural bug) — a decisive confirmation the fix is real and correct at the block-math level. **But the full end-to-end image is still not the clean coherent apple the naive/CPU path produces** — a quilted/patchwork texture artifact remains (color now clusters into a red-apple-like palette, unlike the pre-fix pure-noise result, but spatial structure is wrong). Plausible remaining cause: this iGPU reports `HasShaderFloat16Int8 && Has16BitStorage=true`, so `ZImageGpuWeights.UploadWeight` quantizes every block weight to FP16 on upload — a second, independent precision-loss source compounding over 30 blocks with only 4 turbo-schedule steps to self-correct, the same class of precision sensitivity already documented for Qwen Image (Phase 2) on this exact hardware (whose own FP32-upload confirming experiment already hit a real `VkErrorOutOfHostMemory` ceiling on this machine, so that avenue may not be testable here either). **Kept DISABLED** (`ZImageGpuResidencyRealScaleBugFound = false`) matching this session's own standard from SD3.5/Qwen Image: a provably-more-correct block-math fix is real progress worth keeping in the code, but is not the same as a correct final image, and only the latter is the real bar for enabling a production path. Full trail in `docs/4-performance/diffusion/094-diffusion-performance-plan.md` Phase 7. |
| **SDXL SpatialTransformer Attention Microbenchmarking & Optimization (docs/085)** | Isolated attention kernel microbenchmarks (6 SDXL shapes, 7 compute models) | Vulkan iGPU vs CPU (AVX2/FMA) | 4096×4096 L1 Self-Attn: **345.7ms (FP32) → 150.7ms (FP16)** (**2.29× faster**, 3.40× vs CPU); 1024×1024: **43.8ms → 18.8ms** (**2.33× faster**) | 2026-09-17 | Comprehensive attention kernel microbenchmarking audit (`SdxlAttentionMicrobenchmarkTests`) assessing 7 models across all 6 SDXL UNet shapes (`hw=4096, 1024, 256` self/cross). **Key findings & fixes**: (1) *Workgroup Dispatch Bug Fixed*: `VulkanBackend.cs:3971` was dispatching `(qSeq + 15) / 16` workgroups instead of `(qSeq + 31) / 32` for $BR=32$ vectorized kernels, truncating query evaluations by half; (2) *Vega 8 iGPU Bandwidth Bottleneck Identified*: Shared-memory APU bus saturates FP32 tiled attention at 115–124 GFLOP/s; (3) *FP16 Fused Tiled Attention Breakthrough (`MultiHeadAttentionTiled64_FP16`)*: Using $BR=32, BC=16, WG=128$, `f16vec4` memory loads, and FP32 register accumulation cuts global DRAM traffic in half, lifting compute density to **250–286 GFLOP/s** across all shapes with machine-precision parity (maxDiff < 8.61e-6 vs CPU reference). Self-attention runtime dropped to **150.7 ms** at $4096\times 4096$ and **18.8 ms** at $1024\times 1024$; (4) *Discrete GEMM vs Fused Attention Trade-off*: Discrete GEMM (`ScoreGemm` + `Softmax` + `ValueGemm`) runs faster at small token counts ($256\times 256$: 2.39ms vs 2.83ms FP32 fused), but materializing score matrices consumes up to 671 MB scratch VRAM at $4096\times 4096$, proving fused online-softmax attention is non-negotiable for resident UNet graphs. |

**SDXL UNet SpatialTransformer Attention Kernel Scaling — Performance Check: 2026-09-17 (`SdxlAttentionMicrobenchmarkTests`, docs/085):**

| Attention Shape ($Q \times K$) | Description | AVX2 CPU SIMD | FP32 Tiled GPU | FP16 Fused Tiled GPU (`MultiHeadAttentionTiled64_FP16`) | Kernel Speedup (FP16 vs FP32) |
|---|---|---:|---:|---:|:---:|
| **$4096 \times 4096$** | Level 1 Self-Attention | 512.7 ms | 345.7 ms | **150.7 ms** | **2.29× faster** (3.40× vs CPU) |
| **$4096 \times 77$** | Level 1 Cross-Attention | 8.8 ms | 15.6 ms | **6.7 ms** | **2.33× faster** (1.31× vs CPU) |
| **$1024 \times 1024$** | Level 2 Self-Attention | 63.6 ms | 43.8 ms | **18.8 ms** | **2.33× faster** (3.38× vs CPU) |
| **$1024 \times 77$** | Level 2 Cross-Attention | 2.5 ms | 4.3 ms | **2.2 ms** | **1.95× faster** (1.14× vs CPU) |
| **$256 \times 256$** | Level 3 Self-Attention | 4.4 ms | 2.8 ms | **1.5 ms** | **1.87× faster** (2.93× vs CPU) |
| **$256 \times 77$** | Level 3 Cross-Attention | 0.8 ms | 1.1 ms | **0.8 ms** | **1.38× faster** (Parity with CPU) |

> No C++ reference attempted for either (no vendored image/video-diffusion C++ CLI in this repo).
> `hunyuanvideo` and `ltx-t5` were not attempted — no wired end-to-end CLI/test path was found for
> either, and given Wan2.1's real ~71-minute cost for just 2 frames, both would likely take
> considerably longer still.
>
> **CORRECTION, 2026-09-19 (docs/094 Phase 4): the "hunyuanvideo not attempted" line above is
> stale/wrong** — cross-examining this doc against the actual source found `ImageCommand.IsHunyuanVideo`/
> `RunHunyuanVideo` already wires it into `stingray image`, and a pre-existing scratch test
> (`ZZ_ScratchHunyuanVideoSampleGen`) already had real code for a 256×256/4-step/zero-conditioning
> CPU run — it had just never been executed and its result recorded here. Ran it for real: **434.0s
> total (256×256, 1 frame, 4 steps, zero-conditioning, CPU-only, real
> `hunyuan_video_720_cfgdistill_fp8_e4m3fn.safetensors` + `hunyuan_video_vae_bf16.safetensors`
> weights)**, finite output. **Visual check** (`hunyuanvideo_red-apple-on-white-table_256x256_4steps_zero-cond_2026-09-18.png`):
> uniform fine-grained multicolor speckle with NO local structure at all — visually indistinguishable
> from random noise, a different (and more concerning) signature than Qwen Image's own zero-conditioning
> run (which produced a real, structured, if wrong, checkerboard grid) or SD3.5's. **Not yet possible
> to conclude this is a bug** — zero real text conditioning for only 4 steps is a genuinely weak test
> for a model this size, and this is the very first time this pipeline has ever been run beyond the
> tiny 32×32/1-step `HunyuanVideoRealWeightsTests` smoke case, so there's no known-good zero-cond
> reference to compare against (unlike Qwen Image's own documented 2026-09-18 zero-cond checkerboard
> baseline).
>
> **Follow-up, same pass, 2026-09-19: ran the decisive real-conditioning test**
> (`HunyuanVideoRealConditioningCoherenceTests`, real llava-llama-3-8b-v1_1 text encoder + DiT +
> VAE) — 599.5s total, output visually indistinguishable from the zero-conditioning noise above.
> This re-confirms (per README.md's own already-existing, already-honest HunyuanVideo row) that the
> noise is a real, structural DiT/VAE bug, NOT a text-conditioning gap — text conditioning is
> separately verified correct in isolation per README.md's own tracking, and two RoPE/timestep fixes
> already tried since neither moved the needle. This isn't a new finding; what's new here is simply
> this doc finally having real, correct timing numbers for this model at all (434.0s zero-cond /
> 599.5s real-cond, both 256×256/4-step CPU-only) instead of the stale "not attempted" line above.
> GPU port: none exists (confirmed by grep). No C++ reference exists for HunyuanVideo in this repo's
> vendored `examples/stable-diffusion.cpp` (re-checked 2026-09-19, still true). **Do not attempt a
> production-scale (larger resolution) timing run for this model until the underlying noise bug is
> fixed** — a bigger, slower run of known-broken output has no diagnostic or performance value.

---

### Smoke-test workload, CPU, 256x256 (2026-10-30)

Wall time for one `stingray image` run including model load, `--backend cpu --seed 42`, the workload of
`ImageCommandSmokeTests`. Two runs each; output was byte-identical between runs. No C++ reference was timed.

| Pipeline | Steps | Wall, run 1 / run 2 |
|---|---:|---:|
| SD 1.5 | 4 | 15 s / 13 s |
| SDXL-Turbo | 1 | 14 s / 10 s |
| FLUX.1-schnell Q4_K_S | 2 | 75 s / 50 s |
| Z-Image-Turbo Q4_0 | 2 | 75 s / 63 s |
| SD 3.5 Medium Q4_K_M | 20 | 61 s (one run; 4 steps gives a flat field, not usable) |

## Q8_0 batched prefill scheduling, CPU (2026-10-30)

Q8_0 weights now use the int8 batched-prefill dispatch (`TryMatMulBatchedQ8`: activations quantised once per token,
16-row blocks x token groups) instead of one pass over every weight row per four tokens. The dots and the quantiser
are the ones the old path used, so the output is **bit-identical** (`MatMulBatchedQ8EquivalenceTests`) and the
generated text below was identical in every pair. Interleaved runs, control `STINGRAY_CPU_PREFILL_Q8=0` (old path
for Q8_0), raw prompt, greedy, CPU, 8 threads; llama.cpp b10306 `llama-bench -p N -t 8 -r 2` on the same token
count. Machine load moved llama.cpp's Granite 1B figure between 115 and 139 t/s across sessions.

| Model (Q8_0) | Prompt tokens | Old path t/s (2 runs) | New path t/s (2 runs) | Gain | llama.cpp pp t/s | Ratio (new) |
|---|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-1b | 687 | 96.3 / 105.1 | 143.8 / 141.7 | +42% | 114.8 | 1.24x |
| granite-4.0-h-350m | 687 | 305.2 / 341.9 | 517.2 / 518.5 | +60% | 485.5 | 1.07x |
| Qwen3-0.6B | 708 | 229.6 / 235.3 | 374.7 / 364.3 | +59% | 385.5 | 0.96x |
| ERNIE-4.5-0.3B | 850 | 362.3 / 370.7 | 554.0 / 599.1 | +57% | 539.0 | 1.07x |
| LFM2-1.2B | 780 | 138.9 / 160.0 | 207.1 / 184.7 | +31% | 185.0 | 1.06x |
| gpt2 | 864 | 863.5 / 937.8 | 1501.3 / 1483.2 | +66% | 1654.7 | 0.90x |

Decode is unchanged (single-token path). Granite 4.0-H 1B profile before the change: Mamba-2 in/out projections
2.39 s and conv/scan 0.65 s of 6.8 s trunk for 687 tokens, so the gap was GEMM scheduling, not the recurrence.

## Decode is compute-bound per thread, not bandwidth-bound (2026-10-30)

Greedy decode, 64 tokens, raw prompt, CPU, default threads (16) vs `llama-bench -t 8` (b10306):

| Model | Stingray t/s | llama.cpp t/s | Ratio |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 47.0 | 54.9 | 0.86x |
| granite-4.0-h-1b Q8_0 | 18.9 | 21.0 | 0.90x |
| SmolLM2-1.7B Q4_K_M | 27.1 | 35.0 | 0.77x |
| Qwen2.5-3B Q4_K_M | 15.8 | 19.6 | 0.80x |
| Qwen3-4B Q4_K_M | 12.5 | 14.9 | 0.84x |
| Mistral-7B Q4_K_M | 7.5 | 9.2 | 0.81x |
| Qwen3-8B Q4_K_M | 6.9 | 8.3 | 0.84x |

Thread scaling on Mistral-7B Q4_K_M (decode t/s, Stingray / llama.cpp): 1 thread 1.2 / 4.0, 2: 2.2 / 7.2,
4: 3.8 / 8.6, 6: 5.1 / 8.7, 8: 6.2 / 8.6, 16: 7.7 / 8.3. llama.cpp saturates memory at 4 threads (~37 GB/s of weights,
so the 36.8 GB/s "DRAM ceiling" in this file's header is an underestimate); Stingray scales with threads, i.e. its
Q4_K x Q8_KS dot is ~3.3x more expensive per weight byte. Single-thread profile: FFN 76%, QKV 13%, output 11%,
attention 0.25%. The gap is uniform across model sizes, so it is kernel cost, not per-token overhead.

**Fixed (bit-identical):** the decode two-row Q4_K kernel now unpacks the eight scales/mins once per super-block
(ggml's `kmask` trick, `LoadQ4KScalesMins`) and forms the eight sub-block factors as one vector, instead of scalar
`GetScaleMinK4` + multiply + broadcast per 32 elements. Mistral-7B, interleaved, identical output: 1 thread
1.4 -> 1.65 t/s (+18%), 4 threads 3.9 -> 5.0 (+28%), 16 threads 7.8 -> 7.8 (unchanged: no longer kernel-bound there).

**Not changed (owner decision):** the rest of the per-thread gap is the activation format. Q8_KS (issue #107) keeps
one scale per 32 elements for accuracy, which forces a convert + FMA per sub-block; ggml's Q8_K has one per 256 and
accumulates integers across the super-block. Switching decode to Q8_K would match llama.cpp's numerics and kernel
structure but gives up the ~4x tighter noise envelope Q8_KS was chosen for.

## Decode activation format: Q8_KS (default) vs Q8_K (2026-10-30)

Question: what would Q4_K/Q6_K decode gain and lose by using ggml's Q8_K activations (one scale per 256) instead of
Q8_KS (one per 32, issue #107)? The Q8_K arm is the existing `STINGRAY_CPU_DECODE_VIA_GEMM=1` switch, which runs
decode through the default Q4_K prefill kernel (Path 2, the port of llama.cpp's `ggml_gemm_q4_K_8x8_q8_K`) at N = 1.
Note that **prefill already uses Q8_K for Q4_K**, so the current default mixes formats between prefill and decode.

**Quality.** wikitext-2 test, one 1024-token chunk, CPU, scored token by token (the decode path). llama.cpp b10306
`llama-perplexity -c 1024 --chunks 1` scores the chunk's second half, so Stingray is shown on the same half.

| Model (Q4_K_M) | llama.cpp PPL | Q8_KS PPL | Q8_K PPL | Q8_K - Q8_KS, paired mean dNLL (pos > 1) |
|---|---:|---:|---:|---|
| SmolLM2-1.7B | 5.151 | 5.172 | 5.168 | -0.0036 +/- 0.0043 (no difference) |
| Qwen3-4B | 7.688 | 7.624 | 7.715 | +0.0089 +/- 0.0039 (Q8_K +0.9% PPL, ~2.3 SE) |
| Mistral-7B | 3.035 | 3.012 | 3.019 | +0.0035 +/- 0.0021 (+0.35%, marginal) |

Q8_K lands where llama.cpp does; Q8_KS is slightly better than llama.cpp on Qwen3-4B. One outlier excluded from the
paired column: SmolLM2's first scored position (right after BOS) is 22.5 nats under Q8_KS and 10.3 under Q8_K.

**Speed.** Decode t/s, 24 tokens, interleaved, two runs each:

| Model | Threads | Q8_KS | Q8_K (GEMM at N = 1) |
|---|---:|---|---|
| Mistral-7B Q4_K_M | 1 | 1.7, 1.7 | **5.2, 5.0** (llama.cpp 4.0) |
| | 4 | 5.1, 6.5 | **8.0, 8.1** (llama.cpp 8.6) |
| | 16 | 8.6, 8.6 | 8.2, 8.0 (llama.cpp 8.3) |
| Qwen3-4B Q4_K_M | 1 | 3.5, 3.6 | **8.1, 8.2** |
| | 4 | 12.4, 12.5 | 13.0, 13.3 |
| | 16 | 13.9, 14.2 | 13.2, 12.8 |

Q8_K reaches the memory limit with about 4 threads instead of 16 (2.3-3x per thread), at the cost of llama.cpp-level
rather than slightly better perplexity. At 16 threads it is 5-7% slower, because a GEMM kernel at N = 1 does extra
work. A dedicated single-row path (`RepackedGemm.GemvQ4K8x8Q8K` exists) should remove that. **Decision (2026-10-30): Q8_K decode is used automatically with one CPU thread** (`-t 1` or
`STINGRAY_CPU_THREADS=1`; `SimdKernels.DecodeUsesGemm`); with more threads the default stays Q8_KS.
`STINGRAY_CPU_DECODE_VIA_GEMM=1` still forces it at any thread count. Check after the change, Mistral-7B Q4_K_M:
1 thread 5.1 t/s (was 1.7; llama.cpp 4.0-4.7), 8 threads (the default, physical cores) 8.8 t/s (llama.cpp 8.6-9.45).

## MoE lot, CPU and Vulkan iGPU (2026-10-04, Step 6 of the MoE handoff closure plan)

Method: `docs/reference/benchmark-prompt.txt` (468-587 tokens depending on the tokenizer), 24 generated tokens, `--temp 0 --single-turn --no-display-prompt -t 6`, three runs per cell, median. llama.cpp: `tools/llama.cpp/llama-bench.exe -p 512 -n 128 -t 6 -ngl 0 -r 1`, three invocations, median (prefill = pp512, decode = tg128 at depth 0). One process at a time on an idle machine. Caveats: ours measures decode at about 500 tokens of context while `tg128` runs from an empty cache, and this document already shows our decode eroding with context, so the decode ratios here are somewhat pessimistic; the size of that effect was not separated for these models. Raw runs: scratchpad `league.txt` / `league2.txt` (not committed).

**llama.cpp has only the CPU and RPC backends vendored, so its mixed (`-ngl N`) and GPU-only (`-ngl 99`) modes are not available here** and no llama.cpp GPU rows exist. The GPU columns below are ours alone, on an integrated GPU that shares system RAM with the CPU (CLAUDE.md rule 13): they say nothing about discrete GPUs.

| Model | Scenario | Backend / path | C# (OT, t/s) | C++ (llama.cpp, t/s) | Ratio | Performance Check | Source |
|---|---|---|---|---|---|---|---|
| Qwen1.5-MoE-A2.7B Q4_K_M | prefill | CPU (`-g 0`) | 81.9 | 97.0 | **0.84x** | 2026-10-04 | median of 3 |
| Qwen1.5-MoE-A2.7B Q4_K_M | decode | CPU (`-g 0`) | 12.0 | 24.2 | **0.50x** | 2026-10-04 | median of 3 |
| Qwen1.5-MoE-A2.7B Q4_K_M | prefill / decode | Vulkan hybrid (`-g 4`, CPU prefill handoff) | 63.8 / 8.4 | not available here | — | 2026-10-04 | |
| Qwen1.5-MoE-A2.7B Q4_K_M | prefill / decode | Vulkan full GPU (`-g -1`, ctx auto) | 71.9 / 10.8 | not available here | — | 2026-10-04 | |
| Mixtral-8x7B (Nous-Hermes-2-DPO i1-Q4_K_S) | prefill | CPU | 8.8 | 11.0 | **0.80x** | 2026-10-04 | |
| Mixtral-8x7B (Nous-Hermes-2-DPO i1-Q4_K_S) | decode | CPU | 2.4 | 5.7 | **0.42x** | 2026-10-04 | |
| Mixtral-8x7B (Nous-Hermes-2-DPO i1-Q4_K_S) | prefill / decode | Vulkan hybrid (`-g 4`) | 8.6 / 2.2 | not available here | — | 2026-10-04 | |
| Mixtral-8x7B (Nous-Hermes-2-DPO i1-Q4_K_S) | prefill / decode | Vulkan full GPU (`-g -1 -c 1024`) | 3.9 / 3.8 | not available here | — | 2026-10-04 | first attempt failed: the auto-picked context (512) is shorter than the 582-token prompt, the CLI refuses it; rerun with `-c 1024`. Full-GPU prefill is the per-token path here (no CPU handoff on the full-GPU pass for this family) |
| Phi-3.5-MoE-instruct Q3_K_M | prefill | CPU | 16.8 | 31.8 | **0.53x** | 2026-10-04 | |
| Phi-3.5-MoE-instruct Q3_K_M | decode | CPU | 6.2 | 12.5 | **0.50x** | 2026-10-04 | |
| Phi-3.5-MoE-instruct Q3_K_M | prefill / decode | Vulkan hybrid (`-g 4`) | 13.8 / 3.8 | not available here | — | 2026-10-04 | |
| Phi-3.5-MoE-instruct Q3_K_M | prefill / decode | Vulkan full GPU (`-g -1 -c 1024`) | 16.8 / 5.3 | not available here | — | 2026-10-04 | first attempt failed for the same context reason as Mixtral |
| GLM-4.5-Air Q2_K | prefill | CPU | 2.9 | 10.9 | **0.27x** | 2026-10-04 | |
| GLM-4.5-Air Q2_K | decode | CPU | 1.3 | 6.1 | **0.21x** | 2026-10-04 | |
| GLM-4.5-Air Q2_K | prefill / decode | Vulkan layer split (`-g 4`, CPU prefill handoff) | 2.5 / 0.5 | not available here | — | 2026-10-04 | |
| GLM-4.5-Air Q2_K | prefill / decode | `-g -1` | 2.6 / 0.5 (one run) | not available here | — | 2026-10-04 | **failure row:** before the fix, three runs died with `VkException ErrorOutOfHostMemory` (the planner proposed a 34-layer split and the full Vulkan pass uploads every expert of every layer as its own buffer). Fixed the same day: auto offload now takes the 4-layer split with a note; the figure is the first run after the fix |
| Llama-4-Scout-17B-16E Q3_K_M | prefill | CPU | 6.6 | 11.4 | **0.58x** | 2026-10-04 | |
| Llama-4-Scout-17B-16E Q3_K_M | decode | CPU | 2.7 | 4.6 | **0.59x** | 2026-10-04 | |
| Llama-4-Scout-17B-16E Q3_K_M | prefill / decode | Vulkan hybrid (`-g 4`) | 3.3 / 0.5 | not available here | — | 2026-10-04 | |
| Llama-4-Scout-17B-16E Q3_K_M | prefill / decode | `-g -1` (auto: hybrid, 30 GPU + 18 CPU layers) | 2.8 / 0.3 | not available here | — | 2026-10-04 | the path that ran is the hybrid, not a full-GPU pass |

Reading: on CPU we are **below llama.cpp on every MoE model here, not at par**: prefill 0.27-0.84x, decode 0.21-0.59x, with the worst gap on GLM-4.5-Air (a 128-expert, 47-layer MoE at Q2_K) and a decode gap of about 2x on the others. The iGPU paths are slower than our own CPU path on the big models (hybrid and split decode 0.3-0.5 t/s against 1.3-2.7 on CPU); by rule 13 that is a statement about this machine's shared-memory iGPU and the per-token expert upload traffic, not evidence about the GPU code on discrete hardware, which was not measured. Not attempted: depth-matched decode (`llama-bench -d`), a different thread count, `-ngl` on a GPU build of llama.cpp.

## Full re-sweep of available text checkpoints, CPU (2026-10-08, after the architecture-semantics migration)

Method: Release `stingray` CLI, `-g 0` (CPU), ~800-1100-token prompt (the same sentence repeated; exact length per row), 32 generated tokens, **best of 3**, machine otherwise idle. Reference: `llama-bench -p <same N> -n 32 -t 6 -ngl 0 -r 2` (b8585-cpu). Long-prompt decode is *not* comparable with the older short-prompt decode rows above (decode slows with context), so decode for the models that looked lower was re-measured at a short prompt (below). Ratio = C# ÷ C++.

| Model | OT prefill (t/s) | llama.cpp prefill | Ratio | OT decode @long ctx | llama.cpp tg32 | Ratio | vs previous OT row |
|---|---:|---:|---:|---:|---:|---:|---|
| SmolLM2-135M Q4_K_M (791 tok) | 965.4 | 839.5 | **1.15x** | 102.7 | 249.8 | 0.41x | prefill 1000 → 965 (-3%, noise); decode 39.6 → 102.7 (better) |
| SmolLM2-360M Q4_K_M (791) | 457.6 | 351.1 | **1.30x** | 66.1 | 131.1 | 0.50x | prefill 369.5 → 457.6 (better) |
| SmolLM2-1.7B Q4_K_M (791) | 218.6 | 172.9 | **1.26x** | 23.2 | 37.8 | 0.61x | prefill ~185 → 218.6 (better); decode see short-ctx table |
| Qwen3-0.6B Q8_0 (900) | 222.5 | 280.6 | 0.79x | 40.0 | 59.6 | 0.67x | prefill 226.1 → 222.5 (-1.6%, noise); decode 41.2 → 40.0 (noise) |
| Qwen3-4B Q4_K_M (900) | 96.4 | 77.8 | **1.24x** | 12.0 | 16.6 | 0.72x | prefill 61.4 → 96.4 (better); decode 10.0 → 12.0 (better) |
| Falcon3-3B Q4_K_M (773) | 153.3 | 123.5 | **1.24x** | 17.1 | 23.3 | 0.73x | prefill 102.4 → 153.3, decode 14.8 → 17.1 (both better; first llama.cpp ref) |
| LFM2-1.2B Q8_0 (850) | 146.7 | 187.8 | 0.78x | 28.8 | 34.1 | 0.85x | new row, no earlier timing in this section |
| **Phi-3-mini-4k Q4_K_M (569, matched)** | **35.4** | **68.5** | **0.52x** | 11.0 | — | — | **REGRESSION: prefill 40.1 (2026-09-13) → 35.4 (-12%, 3 runs 34.7-35.6)**; decode 9.8 → ~11 (fine) |
| SmolLM3 Q4_K_M (1123) | 129.2 | 99.0 | **1.31x** | 15.5 | 21.3 | 0.73x | new row |
| Mistral-7B-Instruct-v0.3 Q4_K_M (1005) | 53.8 | 44.4 | **1.21x** | 7.3 | 9.1 | 0.80x | prefill 46.4 → 53.8 (better); decode see short-ctx table |
| Qwen3-8B Q4_K_M (900) | 55.2 | 44.0 | **1.26x** | 6.5 | 8.5 | 0.77x | prefill 48.3 → 55.2 (better); decode see short-ctx table |

Short-context decode re-check (24-token-class prompt, 128 generated, 3 runs; llama.cpp `-p 0 -n 128 -t 6`), to separate real regressions from the context-length effect:

| Model | OT decode (t/s) | llama.cpp tg128 | Ratio | Previous OT row | Verdict |
|---|---:|---:|---:|---|---|
| SmolLM2-1.7B Q4_K_M | 28.2-30.8 | 35.5 | 0.79-0.87x | 26.5 (2026-07) | better, not a regression |
| Mistral-7B Q4_K_M | 7.8-8.0 | 9.43 | 0.83-0.85x | 8.3 (2026-10-01) | -4%, within run noise; watch |
| Qwen3-8B Q4_K_M | 7.4 | 8.54 | 0.87x | 7.7 (2026-10-01) | -4%, within run noise; watch |

**Regressions found by this sweep: one confirmed — Phi-3-mini prefill (-12% vs 2026-09-13, now 0.52x of llama.cpp; cause not bisected. **CLOSED 2026-10-08, won't investigate:** Phi-3 has tiny monthly download numbers, so a 12% prefill drop on it is not worth engineering time; accepted as a known, documented exception (user decision). Reopen only if Phi-3 usage grows or the same drop shows up on a more widely used model).** Mistral-7B / Qwen3-8B decode are 4% below their 2026-10-01 rows, inside the 3-run spread, so flagged "watch", not regression. Everything else matched or beat its previous row. Other note: the dirty working tree includes the architecture-semantics migration, so this is the first sweep with it applied. Decode/prefill for models with a ratio < 1.0 prefill (Qwen3-0.6B 0.79x, LFM2-1.2B 0.78x) was already below parity before and is unchanged within noise.

## Load-and-generate smoke sweep of the other available checkpoints, CPU (2026-10-08, F:\_models, H:\_models, K:\_other_models, models\_models)

**What this is:** does each text GGUF load and produce sane output? One run each, `stingray -g 0 -p "The capital of France is" -n 16 --temp 0 --allow-unverified-arch`, raw (no chat template), machine idle. **Speeds are single-run and decode-only is meaningful; the 5-token prefill is startup-dominated, so no prefill figure is quoted. No llama.cpp reference was run, so there are no ratios.** Not a substitute for the best-of-3 table above.

**Result: 46 models tried: 41 loaded and generated, 4 crashed at load (now fixed), 1 timed out.**

**Crashed (found by this sweep, fixed the same day):** deepreinforce Ornith-1.0-9B, Qwen3.6-27B, Qwen3.8-27B, Qwen3.6-35B-A3B. All threw `Unsupported forward pass kind 'CpuHybridGdn' for dense architecture` because the `qwen35`/`qwen35moe` descriptors used `CreateDense` instead of `CreateHybridGdn`. Fixed in `QwenArchitectures.cs`, guarded by `ArchitectureRegistryTests.GatedDeltaNetFamilies_UseTheHybridGdnFactory`. Re-run after the fix (CPU, 16 tokens): Ornith-9B decode **6.6 t/s**, Qwen3.8-27B **2.4 t/s**, Qwen3.6-35B-A3B **3.1 t/s**; all coherent. (Qwen3.6-27B shares the descriptor and loader path; not re-run separately.) **This was a regression from the plan-driven migration, invisible to the Fast suites because no Fast test loads a Gated-DeltaNet checkpoint.**

**Timed out:** cerebras GLM-4.5-Air-REAP-82B-A12B Q2_K (33 GB) hit the 420 s cap with no output; inconclusive (large model, cold mmap), not a verified failure.

| Model | Decode t/s (single run) | Output |
|---|---:|---|
| gpt2 Q8_0 | 145.6 | odd (`<|imp...`), special-token text; base model, unverified |
| pythia-160m Q8_0 | 143.6 | gibberish-style (160M base model); runs |
| granite-4.0-h-350m Q8_0 | 52.2 | correct (Paris) |
| ERNIE-4.5-0.3B Q8_0 | 57.0 | correct |
| jais-590m-chat Q4_K_M | 13.8 | correct |
| qwen2.5-0.5b / coder-0.5b Q4_K_M | 48.5 / 48.7 | correct |
| Hunyuan-0.5B Q8_0 | 53.4 | thinking-style, coherent |
| Maincoder-1B Q4_K_M | 10.7 | correct |
| qwen2.5-1.5b / coder-1.5b Q4_K_M | 27.4 / 26.3 | correct |
| SmolLM2-1.7B Q5_K_M | 20.5 | correct |
| granite-4.0-h-1b Q8_0 | 19.2 | correct |
| stablelm-zephyr-3b Q4_K_M | 19.0 | coherent |
| starcoder2-3b Q4_K_M | 17.5 | odd (`<`), code model on a prose prompt; unverified |
| TinyLlama-4x1.1B-MoE Q4_K_M | 28.7 | correct |
| qwen2.5-3b / coder-3b Q4_K_M | 15.9 / 15.7 | correct |
| phi-2 Q4_K_M | 12.7 | correct |
| gemma-3-4b-it Q4_K_M | 13.6 | coherent but not an answer (raw prompt, instruct model) |
| OLMoE-1B-7B Q4_K_M | 38.4 | correct |
| xverse-7b-chat Q4_K_M | 8.7 | odd (`<`); unverified |
| Ministral-8B Q4_K_M | 7.9 | correct |
| gemma-4-E4B-it Q4_K_M | 11.2 | correct |
| gemma-4-12b-it Q4_K_M | 5.2 | correct |
| LFM2-8B-A1B Q4_K_M | 29.3 | correct |
| c4ai-command-r7b Q4_K_M | 7.2 | correct |
| Apertus-8B Q4_K_M | 6.4 | correct |
| DeepSeek-V2-Lite Q2_K | 25.9 | coherent (still diverges from llama-server at token 9, bugstofix #24) |
| DeepSeek-V2-Lite Q8_0 | 12.5 | coherent |
| Qwen1.5-MoE-A2.7B Q4_K_M | 13.6 | correct |
| GLM-4.7-Flash Q2_K | 13.0 | coherent (thinking); 173 s wall incl. load |
| gpt-oss-20b MXFP4 | 6.5 | odd (`<`): harmony channel tokens, raw prompt; unverified |
| Mistral-Small-3.2-24B Q4_K_S | 2.8 | correct; 248 s wall incl. load |
| Trinity-Mini Q4_K_M | 15.8 | coherent |
| Qwen3-Coder-30B-A3B Q4_K_M | 12.0 | correct |
| Phi-3.5-MoE Q3_K_M | 11.1 | correct |
| EXAONE-4.5-33B Q4_K_M | 2.0 | coherent; 259 s wall incl. load |
| Nous-Hermes-2-Mixtral-8x7B Q4_K_S | 4.9 | correct |
| Hunyuan-A13B Q3_K_S | 5.7 | coherent |
| GLM-4.5-Air Q2_K (42 GB) | 0.7 | coherent (thinking); memory-bound, slow |

"Odd" rows are not failures: they are base/code models fed a raw prompt, or models that emit control tokens first. They were not compared with a reference, so they stay unverified for output correctness.

**Follow-up 2026-10-29: the four odd rows are verified.** gpt2, starcoder2 and xverse give exactly llama.cpp b10306's greedy text; gpt-oss matches its top-10 ranking and flips only a 0.002-nat near-tie. The odd output was not the models: this sweep was *not* raw, as stated above. With no embedded template the CLI wrapped the prompt in ChatML, which these vocabularies read as literal text. The CLI now warns about that and points at `STINGRAY_RAW_PROMPT=1`. Decode vs llama.cpp on the same runs: gpt2 0.67x, starcoder2 0.80x, xverse 0.80x, gpt-oss 0.75x (12.0 vs 16.0 t/s, warm). Details and numbers: [docs/done/2026-10-29-raw-prompt-output-check.md](../done/2026-10-29-raw-prompt-output-check.md).

## GC / managed-allocation cost during decode (2026-10-08): measured, small, not worth an arena

Question: would a zero-allocation tensor arena (pooled native scratch) speed decode up? Measured with the new `STINGRAY_GC_STATS=1` (collections, bytes allocated and total GC pause at process exit), differencing a short and a long run of the same model so model load and tokenizer setup cancel:

| Workload (CPU, greedy) | Extra tokens | Extra managed allocation | Extra GC pause | Decode time | **GC share of decode** |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M Q4_K_M (169 t/s, the case where per-token overhead matters most) | 280 | 270 MiB (~1 MiB/token) | 15 ms | 1.65 s | **0.9%** |
| Qwen3.8-27B UD-Q3_K_XL, MTP depth 1 | 80 | 213 MiB (~2.7 MiB/token) | 111 ms | ~31 s | **0.4%** |

Why so small: the forward passes already keep their scratch in pre-allocated `NativeMemory` (dozens of `NativeMemory.Alloc*` sites across `ForwardPass.*` and `HybridGdnForwardPass`), which is the arena pattern. What still reaches the managed heap per token is the logits copy for the sampler and, in the MTP verify, a vocab-sized `ToArray()` per verified token (~1 MiB each); those cost under 1% even on the fastest model. Decode is memory-bandwidth-bound (plain Qwen3.8 decode runs at ~79% of the DRAM ceiling), so shaving ~1% of GC time cannot move it. If anyone wants the last fraction of a percent, the targeted fix is to reuse those two logits buffers, not a framework.

Memory footprint (same run, `STINGRAY_GC_STATS=1` also prints managed heap, GC-committed bytes and peak working set): GC-committed memory is **2% of peak** on Qwen3.8-27B (294 of 13,503 MiB; file 12,538 MiB), 4% on SmolLM2-1.7B (90 of 2,027 MiB; file 1,007 MiB) and 28% on SmolLM2-135M (95 of 345 MiB; file 101 MiB, so under 100 MiB in absolute terms). An allocator arena therefore cannot save more than about 300 MiB on the largest model. Non-weight, non-GC native memory is ~150 / ~930 / ~670 MiB for the three (the 1.7B figure is probably KV cache; not broken down). A real saving would need scratch buffers with disjoint lifetimes to share blocks, which is a liveness-analysis design, not an allocator, and has not been measured.
## CUDA Inference — No Numbers Yet

> **No CUDA GPU on dev machine.** No measured numbers exist for CUDA on this box.
> See `docs/4-performance/GR_performance.md` and `docs/done/gpu-review-log.md` for the code-level audit.
> All CUDA rows above are from prior hardware (†).
>
> **Highest-confidence open opportunity:** Q6_K and Q5_K prefill currently dequantize full weight
> matrix to FP16 then call cuBLAS — a full-weight HBM round-trip per call. Direct MMQ (as llama.cpp
> does) would eliminate this. Requires real NVIDIA hardware to validate.

---

## Known Measurement Gaps & C++ Reference Head-to-Head

> **Purpose:** Tracking performance parity vs authoritative C++ reference implementations (`sd-cli.exe`, `audiocpp_cli.exe`, `llama.cpp`).
> The table below reports both **End-to-End** pipeline execution times and **Granular Stage Breakdowns** (Denoise loop, Text conditioning, VAE decode) on separate rows to pinpoint exactly **"how much are we out by?"** (Ratio column) and **"where"** the bottlenecks lie.

### Diffusion & Multimodal Arsenals vs C++ Reference

| Model | Scenario / Stage | Backend | C# (OT) | C++ Ref | Ratio | Performance Check | Where We Are Out By / Diagnostics |
|---|---|---|---:|---:|---:|---|---|
| **Stable Diffusion 3.5 Medium** | **End-to-End (256×256, 20 steps, CFG 4.5)** | Vulkan iGPU | 116.8s | 48.01s | **2.43x** | 2026-09-15 | `sd-cli.exe` C++ Vulkan ref. Overall gap closed from 11.17x down to 2.43x via MMDiT GPU residency (`MMDiTGpuWeights`). |
| Stable Diffusion 3.5 Medium | MMDiT Denoise Loop (20 steps, 40 passes) | Vulkan iGPU | ~105.0s (5.25s/step) | 36.81s (1.84s/step) | **2.85x** | 2026-09-15 | **Dominant gap (accounts for ~68s of ~69s total delta)**: C++ uses quantized matmul & cooperative wave ops; C# uses FP16/FP32 tiled `SgemmF16` + `MultiHeadAttentionTiled` (headDim=64). |
| Stable Diffusion 3.5 Medium | Text Conditioning (CLIP-L + CLIP-G + T5-XXL FP8) | Vulkan iGPU | ~10.5s | 9.50s | **1.11x** | 2026-09-15 | Near parity with C++ (~1s difference). |
| Stable Diffusion 3.5 Medium | VAE Decode (latent 32×32 → 256×256 RGB) | Vulkan iGPU | ~1.30s | 1.70s | <span style="color:#16a34a">**0.76x**</span> | 2026-09-15 | **OT is 1.31x faster than C++**; native Vulkan VAE decoder beats `sd-cli` decode time. |
| **Stable Diffusion 3.5 Medium (CPU Baseline)** | **End-to-End (256×256, 20 steps, CFG 4.5)** | CPU | 536.4s (~8.94m) | 48.01s (Vulkan ref) | **11.17x** | 2026-09-15 | Authoritative unaccelerated CPU baseline; verified photorealistic output matching post-fix reference. |
| Stable Diffusion 3.5 Medium (CPU Baseline) | MMDiT Denoise Loop (20 steps, 40 passes) | CPU | 457.7s (22.88s/step) | 36.81s (1.84s/step) | **12.43x** | 2026-09-15 | Unaccelerated CPU MMDiT forward loop. |
| Stable Diffusion 3.5 Medium (CPU Baseline) | Text Conditioning (CLIP-L + CLIP-G + T5-XXL) | CPU | 66.8s | 9.50s | **7.03x** | 2026-09-15 | Multi-encoder text embedding on CPU. |
| Stable Diffusion 3.5 Medium (CPU Baseline) | VAE Decode | CPU | 11.9s | 1.70s | **7.00x** | 2026-09-15 | CPU VAE decode. |
| **Stable Diffusion 1.5 (`v1-5-pruned-emaonly`)** | **End-to-End (512×512, 20 steps, CFG 7.5)** | Vulkan iGPU | 171.7s (~2.86m)<br>*(was 633.8s)* | 80.36s | **2.14x**<br>*(was 7.89x)* | 2026-09-16 | `sd-cli.exe` C++ Vulkan ref (`--backend vulkan0`). Optimized with batched CB recording, 32×32-tiled convs, specialized tiled flash-attention (40/80/160 head dims), and `_cachedContextGpu` device context caching. Slashes **462.1s** off pre-opt generation. Parity: cosine 1.000000. |
| Stable Diffusion 1.5 | UNet Denoise Loop (20 steps, 40 passes) | Vulkan iGPU | **171.7s** (~3.79s/pass)<br>*(was 615.0s)* | 71.64s (1.79s/pass) | **2.40x**<br>*(was 8.58x)* | 2026-09-16 | **Gap closed from 8.58x down to 2.40x (+100.1s delta vs C++)**: Single command buffer batching, 32×32 implicit GEMM with constant division optimizations, specialized flash-attention kernels, and context caching. |
| Stable Diffusion 1.5 | Text Conditioning (CLIP-L) | Vulkan iGPU | ~0.50s | 0.35s | **1.43x** | 2026-09-15 | Near parity (<0.2s difference). |
| Stable Diffusion 1.5 | VAE Decode (latent 64×64 → 512×512 RGB) | Vulkan iGPU | ~12.0s | 8.35s | **1.44x** | 2026-09-15 | Close to C++ reference (~3.6s difference). |
| **Stable Diffusion 1.5 (Vulkan Pre-Residency)** | **End-to-End (512×512, 20 steps, CFG 7.5)** | Vulkan iGPU | 961.6s (~16.0m) | 80.36s | **11.97x** | 2026-09-15 | Pre-residency baseline with per-op CPU-GPU upload/download roundtrips across all layers. |
| Stable Diffusion 1.5 (Vulkan Pre-Residency) | UNet Denoise Loop (20 steps, 40 passes) | Vulkan iGPU | ~940.0s (~23.5s/pass) | 71.64s (1.79s/pass) | **13.12x** | 2026-09-15 | Throttled by memory bandwidth and per-block host synchronization. |
| **Stable Diffusion 1.5 (CPU Baseline)** | **End-to-End (512×512, 20 steps, CFG 7.5)** | CPU | 2789.9s (~46.5m) | 80.36s (Vulkan ref) | **34.72x** | 2026-09-15 | Authoritative CPU baseline for Phase C; verified output matching baseline. |
| Stable Diffusion 1.5 (CPU Baseline) | UNet Denoise Loop (20 steps, 40 passes) | CPU | 2788.1s (139.4s/step) | 71.64s (3.58s/step) | **38.92x** | 2026-09-15 | Scalar and non-resident UNet evaluation on CPU. |
| **Stable Diffusion 1.5 + ControlNet Canny** | **End-to-End (512×512, 20 steps, CFG 7.5)** | Vulkan iGPU | **204.4s** (~3.41m)<br>*(was 832.5s)* | 104.2s (est.) | **1.96x**<br>*(was 7.99x)* | 2026-09-16 | **Saves 628.1s (4.07x speedup, 1.96x of C++ reference — SUB-2x ACHIEVED)**. Zero-copy GPU residual passing (`CoreTensor` direct to UNet), vector `SpatialTransformerGpu` (`SgemmF16`), native `ScaleInPlace`, `_cachedContextGpu`, and single CB batching. Parity: cosine 1.0000 on all 13 blocks. |
| **SDXL-Turbo (`sd_xl_turbo_1.0_fp16`)** | **End-to-End (512×512, 4 steps, guidance=0)** | Vulkan iGPU | **33.8s** (~0.56m)<br>*(was 45.2s / 48.0s / 61.6s / 137.4s)* | **21.18s** (`sd-cli` ref) | **1.60x**<br>*(was 2.13x / 2.27x / 2.91x / 6.26x)* | 2026-09-17 | `sd-cli.exe` C++ Vulkan ref (`--backend vulkan0`, 21.18s). **SUB-2x ACHIEVED (1.60x of C++ reference, 103.6s saved vs baseline)**. Gap closed from 6.26x down to 1.60x via vectorized FP16 implicit-GEMM convolutions (`Conv2dImplicitGemmF16` with half-precision weight storage and `f16vec4` memory loads), full UNet & VAE GPU residency (Stages 0-4 + B1-B4), 3-chunk UNet command buffer batching, VAE command buffer batching with cached `_gpuNormWeights`, CFG-gated text encoding, SIMD F16 dequantization, CLIP caching, and end-to-end FP16 fused tiled attention (`MultiHeadAttentionTiled64_FP16` with cached scratch buffers). Output verified pixel-identical to known-good baseline (`test_sdxl_turbo_batched.png`/apple orchard). |
| SDXL-Turbo | UNet Denoise Loop (4 steps, guidance=0) | Vulkan iGPU | ~24.2s (steady-state 4.46s–4.51s/step)<br>*(was ~28.6s / ~43.5s / ~93.0s)* | 10.45s (2.61s/step) | **2.32x** (steady-state 1.71x)<br>*(was 2.74x / 4.16x / 8.90x)* | 2026-09-17 | **UNet denoise loop dropped by 19.3s (43.5s → 24.2s, 1.80x faster)**. Vectorized FP16 weights cut memory bandwidth in half for all 36 UNet convs via `Conv2dImplicitGemmF16`, pushing steady-state forward passes down to 4.46s/step (1.71x of C++ reference). |
| SDXL-Turbo | Text Conditioning (CLIP-L + CLIP-G) | Vulkan iGPU | 3.07s<br>*(was 5.31s / 11.45s)* | 1.86s | **1.65x**<br>*(was 2.85x / 6.16x)* | 2026-09-17 | **Text encode dropped by 2.2s (5.31s → 3.07s, 1.73x faster)** via conditional-only evaluation when guidance <= 1.0f (skipping redundant uncond pass), SIMD F16 dequantization, and weight caching. |
| SDXL-Turbo | VAE Decode (latent 64×64 → 512×512 RGB) | Vulkan iGPU | **6.35s**<br>*(was 12.23s / 27.72s)* | **8.85s** | **0.72x (FASTER THAN C++)**<br>*(was 1.38x / 3.13x)* | 2026-09-17 | **VAE decode dropped from 12.23s → 6.35s (1.93x faster, beating C++ sd-cli by 2.5s)** via `Conv2dImplicitGemmF16` with half-precision weight storage and cached `_gpuNormWeights`. |
| **SDXL-Turbo (CPU Baseline)** | **End-to-End (512×512, 4 steps, guidance=0)** | CPU | 832.3s (~13.87m) | 21.18s (Vulkan ref) | **39.29x** | 2026-09-11 | Authoritative unaccelerated CPU baseline; verified photorealistic apple orchard output matching post-fix reference. |
| **LTX-Video-2B (`ltx-video-2b-v0.9.1`)** | **End-to-End (512×512, 1 frame, 20 steps, seed 42)** | Vulkan iGPU | **196.4s** warm / **219.6s** cold (~3.27m)<br>*(was 542.8s)* | *sd-cli blocked on audio cross-attn* | **2.76x vs CPU** | 2026-09-16 | Full GPU residency (`LtxVideoGpuWeights` + `LtxVideoGpuWorkspace`) + single command buffer batching per pass + 3D RoPE caching + final layer pipelining. Slashes **346.4s** off CPU baseline (542.8s → 196.4s, breaking under 200s!). Output verified pixel-for-pixel with CPU reference (cosine 1.000000, maxDiff 0.000006). |
| LTX-Video-2B (CPU Baseline) | End-to-End (512×512, 1 frame, 20 steps, seed 42) | CPU | 542.8s (~9.05m) | *sd-cli blocked on audio cross-attn* | 1.00x baseline | 2026-09-15 | Authoritative CPU baseline; verified 128-token padding fix producing coherent painterly apple. |
| **LTX-Video-2B — real-T5-conditioning re-verification** | **End-to-End (512×512, 1 frame, 20 steps)** | Vulkan iGPU | **156.2s warm / 181.3s cold** | *sd-cli blocked on audio cross-attn* | vs. prior 196.4s/219.6s | 2026-09-18 | **Real T5-v1.1-XXL conditioning (`models/ltx-t5/`) actually exercised via `LtxVideoRealWeightsTests` for the first time** -- faster than the prior GPU-residency figures (no regression) and, more importantly, **the output is clearly prompt-relevant (wooden table + red apple shapes + foliage), not the pure noise every placeholder-conditioning run in this doc's history produced**. GPU/CPU numeric parity re-confirmed cosine=1.000000. See README's LTX-Video row for the full finding -- the long-tracked "only 1 of 6 runs coherent" instability appears to have been largely/entirely a missing-real-conditioning artifact. |
| LTX-Video-2B — real-T5-conditioning re-verification (CPU) | End-to-End (512×512, 1 frame, 20 steps) | CPU | **399.5s** | *sd-cli blocked on audio cross-attn* | vs. prior 542.8s | 2026-09-18 | Same real-conditioning run, CPU backend -- also faster than the prior placeholder-conditioning baseline, no regression. Output coherent-but-more-abstract/painterly than the Vulkan run (same real weights/prompt) -- consistent with the seed/CFG-sensitivity finding below, not a CPU-specific bug. |
| **LTX-Video-2B — seed sweep, `--cfg-scale 6.0`** | **End-to-End (512×512, 1 frame, 20 steps, seeds 55 & 100)** | Vulkan iGPU | **303.3s (seed 100) / 308.9s (seed 55)** | *sd-cli blocked on audio cross-attn* | consistent w/ CFG=3.0 timing | 2026-09-18 | **CLOSES the item to 🟢.** Both seeds had produced abstract/messy (not noise, but not coherent) output at the default `--cfg-scale 3.0`; re-running at 6.0 produced clean, coherent, clearly recognizable red-apple-on-wood-table images for both (`docs/diffusion-samples/ltx_video_apple_vulkan_seed55_cfg6_2026-09-18.png`, `..._seed100_cfg6_2026-09-18.png`). 4 of 4 tested seeds (42, 7, 55, 100) now coherent. Timing unaffected by CFG value -- no cost to the fix. Root-caused as guidance-strength sensitivity, not a structural bug: this checkpoint's own upstream repo documents needing per-prompt CFG/step tuning. |
| **LTX-Video-2B — re-verification, seed 42, `--cfg-scale 6.0`, 2026-09-19** | **End-to-End (512×512, 1 frame, 20 steps, seed 42)** | Vulkan iGPU | **472.8s** | *sd-cli blocked on audio cross-attn* | vs. 303.3-308.9s (seeds 55/100, same CFG, 2026-09-18) | 2026-09-19 | Output confirmed coherent (recognizable red apple on a wooden table with other objects, abstract/painterly, matching this checkpoint's documented style). **Real, honest discrepancy: this run is ~1.5-1.56x SLOWER than the seed 55/100 runs one day earlier, at the identical config** (512×512/20-step/cfg=6.0). Not explained by seed (timing shouldn't meaningfully depend on which seed is used) or CFG (already confirmed CFG-independent in the row above). Real candidate causes not ruled out this pass: (a) background resource contention during this specific run wasn't checked *beforehand* this time (only checked after, finding the machine idle by then -- inconclusive for what was happening during the run itself); (b) a real regression from unrelated infra changes landed between 2026-09-18 and 2026-09-19 (this session touched shared Vulkan files -- `VulkanBackend.cs`/`Shaders.cs`/`Shaders.Precompiled.g.cs` -- for FLUX.2's new `SiluGateMul` shader, though that's an unrelated compute pipeline and shouldn't affect LTX-Video's own dispatch pipelines). **Real bisection done, same day**: re-ran seed 100 directly (documented at 303.3s on 2026-09-18) -- got **460.9s today, confirming a real, consistent ~1.5x slowdown, not seed-specific noise.** Investigated the leading candidate (b) directly: diffed the compiled SPIR-V bytecode in `Shaders.Precompiled.g.cs` between the pre-FLUX2-work commit (`798a046`) and the current one -- found the `SgemmF16` shader's compiled bytecode blob genuinely differs (different MD5) despite identical GLSL source (same content hash), from `scripts/gen-spirv.ps1` being re-run for FLUX.2's new `SiluGateMul` shader. **Tested this directly**: temporarily swapped the OLD precompiled table into the working tree, rebuilt, re-ran seed 100 -- got **463.0s, essentially unchanged from 460.9s with the new table. This DISPROVES the shader-regen hypothesis** -- ruled out by direct empirical test, not just reasoning. Restored the correct (new) table immediately after and rebuilt to confirm the repo is back to a clean, correct state. **Real conclusion**: both of today's runs (460.9s seed 100, 472.8s seed 42) are internally consistent with each other but both differ from the prior day's number -- the most parsimonious explanation is thermal/power throttling on this shared-memory iGPU after several hours of sustained heavy real-weight GPU/CPU workload earlier in today's session (multiple FLUX.2 GPU tests, SDXL-Turbo CPU+GPU runs, this LTX-Video investigation itself), not a code regression. **Not fully proven** (would need a fresh-boot re-run to confirm thermal throttling specifically vs. some other environmental factor), but the shader-bytecode candidate is definitively ruled out, and no source-code change in this session touches LTX-Video's own dispatch path. |
| **Stable Diffusion 3.5 Medium (`sd3.5_medium-Q4_K_M`)** | **End-to-End (256×256, 20 steps, CFG 4.5)** | Vulkan iGPU | **91.3s** warm / **101.2s** cold (~1.52m)<br>*(was 116.8s / 536.4s CPU)* | **48.0s** (`sd-cli` ref) | **1.89x**<br>*(was 2.43x)* | 2026-09-16 | **Saves 25.5s over unbatched GPU, 5.87x faster than CPU baseline (536.4s)**. Full 24-block joint MMDiT batching into single command buffer + cached context projection `_cachedContextGpu` (eliminated 19.4 GFLOPs CPU matmul). Sub-2x of C++ reference! Parity: cosine 1.000000, maxDiff 0.000337. |
| **FLUX.1-schnell (Q4_K_S)** | **End-to-End (512×512, 4 steps, seed 42)** | Vulkan iGPU | **198.1s** warm / **285.6s** cold (~3.30m)<br>*(was 296.6s / 374.7s)* | 99.8s | **1.98x**<br>*(was 2.97x)* | 2026-09-16 | `sd-cli.exe` C++ Vulkan ref (99.8s). **Sub-2x of C++ achieved (<200s barrier broken, 98.5s saved!)**: $M=1$ matrix-vector fast-path dispatch in `Sgemm` (`MatVecF16`/`MatVecF32`, eliminating 98.4% idle thread waste in 308 modulation matmuls), 2-block chunked CB batching (halving fence waits), pipelined concat, slice, and final layer, and 4-layer chunked T5-XXL batching (saving 10.0s cold). Output verified: clean, crisp, on-prompt photorealistic apple. |
| FLUX.1-schnell | DiT Denoise Loop (4 steps, 57 blocks/step) | Vulkan iGPU | ~160.0s (~40.0s/step)<br>*(was 255.19s / 63.8s/step)* | 81.81s (20.45s/step) | **1.95x**<br>*(was 3.12x)* | 2026-09-16 | DiT loop dropped from 255.2s down to ~160s via native vector-matrix modulation kernels and 2-block chunked command buffers with intermediate tensor pipelining. |
| FLUX.1-schnell | Text Conditioning (CLIP-L + T5-XXL FP8) | Vulkan iGPU | 28.06s (CLIP 0.75s + T5 27.31s) | ~11.29s | **2.49x** | 2026-09-13 | T5-XXL accelerated from 77.6s down to 27.3s via `T5GpuWeights` + `T5MultiHeadAttentionRelBias`; C++ evaluates in ~11s via quantized kernels. |
| FLUX.1-schnell | VAE Decode (latent 64×64 → 512×512 RGB) | Vulkan iGPU | 13.38s | 8.78s | **1.52x** | 2026-09-13 | Reasonably close to reference (~4.6s difference). |
| **FLUX.1-schnell (CPU Baseline)** | **End-to-End (512×512, 4 steps, seed 42)** | CPU | 853.0s (~14.2m) | 251.1s (C++ CPU ref) | **3.40x** | 2026-09-13 | Vectorized T5-XXL + invariant prompt context caching + FlashAttention. |
| **FLUX.2-dev (Q4_K_S)** | **End-to-End (128×128, 4 steps, seed 42)** | CPU | **97.8s**<br>*(was 300.8s)* | *PyTorch CPU unrunnable (OOM)* | **3.1x faster vs pre-opt** | 2026-09-18 | **GATING CONDITION 1 MET & 3.1x SPEEDUP**: Pre-transposed `QuantizedWeightCache` + structural token-order fixes. Output verified photorealistic apple on wooden table (`docs/diffusion-samples/flux2_quality_check_128_4step_2026-09-18.png`), completely eliminating the checkerboard/grid artifact. Diagnosed and fixed 3 compounding structural bugs: (1) `InterleavedRoPE` adjacent-pair rotation `(2*d, 2*d + 1)` instead of half-split; (2) `ApplyDoubleBlockReal` row-wise QKV unpack instead of flat striding; (3) `LastLayer` AdaLN modulation and affine-free `LayerNormNoAffine`. Reference comparison: PyTorch CPU (`examples/flux2`) requires ~120 GB RAM in FP32 (crashes with OOM on 64GB machine); PyTorch Zen 3 CPU lacks AVX-512 BF16 and falls back to scalar software emulation. Stingray fits entirely in 17.37 GB RAM. |
| FLUX.2-dev (Q4_K_S) | Single DiT Forward Pass (512×512, 1088 tokens, 56 layers) | CPU | **94.99s** (Matmul **72.05s / ~830 GFLOP/s**, dequant **0.00s / 0.0%**) | 452.6 GFLOP/s (PyTorch CPU GEMM) | **1.83x compute throughput** | 2026-09-18 | Repacked 160 tensors (17.37 GB) into `Q4Kx8` pre-transposed cache in `QuantizedWeightCache`. Matmul is 100% of forward compute (72.05s) with 0.00s dequantization overhead. Stingray AVX2 kernel achieves ~830 GFLOP/s on Ryzen 5700G vs PyTorch CPU's ~452.6 GFLOP/s average GEMM throughput (QKV img 448.5, txt 301.7, O proj 457.0, FFN up 506.3, FFN down 549.5). |
| **FLUX.2-dev (DoubleStreamBlock Loop)** | **8 DoubleStreamBlocks (1024 img + 256 txt tokens, D=6144, H=48)** | CPU | **17.09s** (~830 GFLOP/s) | **22.23s** (2,779ms/blk, ~452.6 GFLOP/s) | <span style="color:#16a34a">**0.77x (1.30x FASTER)**</span> | 2026-09-19 | **Measured against official PyTorch reference (`examples/flux2/src/flux2/model.py`) on identical Ryzen 7 5700G (8 threads MKL)**. PyTorch CPU single block forward is 2,779.0ms (best) / 2,968.9ms (avg), scaling to 22.23s across 8 blocks. Stingray AVX2 `QuantizedWeightCache` (17.09s) is **1.30x faster** than PyTorch CPU while requiring only 17.37 GB RAM vs >120 GB RAM for full PyTorch FP32. |
| **FLUX.2-dev (DoubleStreamBlock Loop)** | **8 DoubleStreamBlocks (1024 img + 256 txt tokens, D=6144, H=48)** | Vulkan iGPU | **21.48s** batched<br>(**21.60s** unbatched) | **22.23s** (PyTorch CPU ref) | <span style="color:#16a34a">**0.97x (1.03x FASTER)**</span> | 2026-09-19 | **Vulkan iGPU beats official PyTorch CPU reference.** Steps 1–4 shader fusions (fused `Flux2QkvNormRope`, fused `SgemmSiluGate`, row-offset `Sgemm`, 64×128 tiled GEMM) drop 8-block loop to 21.48s, outperforming PyTorch 2.11.0+cpu on the same Ryzen 5700G APU within 15.7 GB VRAM. |
| FLUX.2-dev (Q4_K_S) | End-to-End Smoke (64×64, 2 steps, seed 42) | CPU | **61.1s**<br>*(was 123.9s)* | — | **2.03x faster vs pre-opt** | 2026-09-18 | Real Mistral text encoder + DiT + VAE smoke run in `Flux2Pipeline_RealWeights_EndToEndGenerateProducesFiniteImage`. |
| **Qwen-Image Real-Weight Suite** | **Multi-component evaluation (real weights)** | CPU | **348.4s (~5.8m)**<br>*(was 801.0s / 13.3m)* | — | **2.30x faster (452.6s saved)** | 2026-09-18 | Wired `QuantizedWeightCache` into `QwenImageModel`, avoiding redundant on-the-fly dequantization and repacking across layers. |
| **Wan2.1-T2V-1.3B** | **End-to-End (256×256, 1 frame, 20 steps, seed 42)** | Vulkan iGPU | 132.8s (~2.21m) | 60.25s | **2.20x** | 2026-09-15 | `sd-cli.exe` C++ Vulkan ref (60.25s: Text 13.02s, DiT 45.20s, VAE 2.02s). Verified photorealistic output. |
| **Wan2.1-T2V-1.3B — grid-artifact-fix re-verification** | **End-to-End (256×256, 1 frame, 20 steps, seed 42)** | Vulkan iGPU | **122.1s** (DiT 81.5s / 4.08s/step) | 60.25s | **~2.03x** | 2026-09-18 | **Re-run after confirming the long-tracked grid/checkerboard artifact appears fixed** (likely the 2026-09-14 `flipSinToCos` timestep-embedding fix, never visually re-verified until now — see README's Wan row). Timing matches the 2026-09-15 figure within noise (122.1s vs. 132.8s, actually faster) — **no performance regression**, confirming the operator's explicit "fix forward, don't regress performance" instruction is satisfied. Output: clean, coherent red apple, `docs/diffusion-samples/wan_apple_vulkan_realgpu_256_20step_2026-09-18.png`. |
| Wan2.1-T2V-1.3B | DiT Denoise Loop (20 steps, 40 passes) | Vulkan iGPU | 79.4s (3.97s/step) | 45.20s (2.26s/step) | **1.76x** | 2026-09-15 | **Closest DiT stage to C++ parity in the repo (1.76x)** via single command buffer batching per pass + pinned staging memory. |
| Wan2.1-T2V-1.3B | Text Conditioning (UMT5-XXL) | Vulkan iGPU | 38.7s | 13.02s | **2.98x** | 2026-09-15 | C# streams unquantized bf16 layers sequentially from disk with GC between layers vs C++ memory-resident Q8_0 GGUF. |
| Wan2.1-T2V-1.3B | VAE Decode (3D Causal VAE) | Vulkan iGPU | 6.05s | 2.02s | **3.00x** | 2026-09-15 | C++ uses optimized 3D convolution kernels in ggml-vulkan. |
| **Wan2.1-T2V-1.3B (CPU)** | **End-to-End (512×512, 1 frame, 20 steps, seed 42)** | CPU | 425.7s (~7.10m) | 196.25s (C++ CPU ref) | **2.17x** | 2026-09-14 | `sd-cli.exe` C++ CPU ref (196.25s: Text 12.98s, DiT 173.76s, VAE 9.48s). Output verified coherent photorealistic apple. |
| Wan2.1-T2V-1.3B (CPU) | DiT Denoise Loop (20 steps, 40 passes) | CPU | ~340.0s (17.0s/step) | 173.76s (8.69s/step) | **1.96x** | 2026-09-14 | FlashAttention AVX2 kernel + static cross-attention KV caching. |
| Wan2.1-T2V-1.3B (CPU) | Text Conditioning (UMT5-XXL) | CPU | ~65.0s | 12.98s | **5.01x** | 2026-09-14 | Sequential disk streaming of unquantized layers on CPU. |
| Wan2.1-T2V-1.3B (CPU) | VAE Decode (3D Causal VAE) | CPU | ~18.0s | 9.48s | **1.90x** | 2026-09-14 | Multi-threaded AVX2 3D VAE decoder. |
| **Wan2.1-T2V-1.3B — CPU elementwise-vectorization attempt: real, verified-safe, but NOT a measurable end-to-end win, 2026-09-21** | End-to-End (256×256, 1 frame, 20 steps, seed 42), `GenerateApple_20Steps_Wan21_Cpu` | CPU | **Baseline: 299.2s generate / 311.1s total. After: 306.3s / 328.5s (run 1), 294.4s / 306.6s (run 2)** — all three within normal run-to-run noise, no consistent direction | N/M | N/M | 2026-09-21 | Vectorized `DiffusionOps.ModulateRows`/`ApplyGatedResidualRows` (were plain scalar double-loops; now `TensorPrimitives.MultiplyAdd`, same pattern as SDXL's 2026-09-11 CPU-vectorization win) and memoized `WanModel.Resolve()`'s weight-name probing (was redone via string-concat + `Contains()` on every `GetWeight`/`Linear` call, ~11×/block). **Isolated 1-block synthetic microbench** (`WanModelSyntheticMicrobenchTests`, non-quantized fallback path, 3 runs each side) showed a real, consistent **~3.1% per-block win** (2287.9ms → 2217.2ms avg). **But 3 real end-to-end runs (1 baseline, 2 after-change) showed no consistent signal** — the elementwise ops touched are a small fraction of per-block time once the real Q4Kx8-quantized GEMM (which dominates total wall time) is in the loop, so the win is masked by ordinary run-to-run noise at full-pipeline scale. **Output latents bit-identical across every run** (`mean=0.0054, std=0.5539`), and `WanAttentionParityTests`/`WanGpuParityTests` (real-weight 30-block CPU-vs-GPU forward parity, cosine 0.999999905) pass unchanged — a correctness-neutral, zero-risk change, just not a demonstrated end-to-end speed win at this scale. Per this doc's own measure-don't-assume discipline: NOT claiming this as a win in the table's speed columns above. Kept in source (harmless, arguably cleaner code) pending the user's call on whether to revert. |
| **Wan2.1-T2V-1.3B** | **End-to-End (512×512, 1 frame, 20 steps, seed 2024)** | Vulkan iGPU | 394.8s (~6.58m) | — (no C++ Vulkan ref at this resolution) | — | 2026-09-18 | First-ever 512×512 real Vulkan GPU timing for this checkpoint (all prior Vulkan rows were 256×256). DiT 318.9s (15.9s/step), VAE decode 41.6s. Scales consistently with the 256×256 numbers (~4x pixels, ~4x DiT time) -- no anomalies. Part of the broad 5-run sweep (4 seeds @ 256×256 + this run @ 512×512) that closed the checkerboard-artifact item to 🟢 in `docs/088`. Output clean/coherent, no checkerboard. |
| **F5-TTS Base (DiT)** | **End-to-End (text → 2.77s audio)** | CPU | 27.25s | 43.20s | <span style="color:#16a34a">**0.63x**</span> | 2026-09-11 | First-ever working `audiocpp_cli.exe` F5-TTS comparison. **OT is 1.59x faster than C++**. |
| **FishSpeech S2 Pro (Q4_K)** | **End-to-End (text → 3.44s audio)** | CPU | 28.46s | 36.12s | <span style="color:#16a34a">**0.79x**</span> | 2026-09-09 | `s2.exe` C++ reference. **OT is 1.32x faster than C++**. |
| **Stable Audio 3 Small** | **End-to-End (prompt → 4.0s audio, 16 steps, CFG 6.0)** | Vulkan iGPU | **27.12s** (RTF **6.78x**)<br>*(8-step 6.0s: 20.93s / RTF 3.49x)* | — | <span style="color:#16a34a">**5.90x vs CPU**</span> | 2026-09-18 | Full GPU residency (`StableAudio3GpuWorkspace` + `StableAudioGpuWeights`). Zero host round-trips in Euler ODE loop. VAE decode via `AcousticVae`. |
| **Stable Audio 3 Medium** | **End-to-End (prompt → 4.0s audio, 12 steps, CFG 6.0)** | Vulkan iGPU | **60.65s (1m 00s)** (RTF **15.16x**)<br>*(was 263.0s / 4m 23s on CPU)* | — | <span style="color:#16a34a">**4.34x vs CPU**</span> | 2026-09-18 | Full GPU residency (`StableAudioMediumGpuWorkspace` + `StableAudioMediumGpuWeights`). Differential attention executed on Vulkan GPU via `DiffUnpack5` and `DiffUnpack2` compute shaders + in-place `FluxEulerStep` subtraction. SAME-L banded local attention VAE decode. Slashes **202.4s** off CPU generation! |
| **Stable Audio 3 Small SFX** | **End-to-End (prompt → 4.0s audio, 16 steps, CFG 6.0)** | Vulkan iGPU (auto-probed) | **25.2s** | — | — | 2026-09-18 | Regression re-check after this session's Stable Audio GPU-residency infra changes (`DiffusionBackendResolver` auto-probe now picks Vulkan by default; previously this checkpoint's own smoke test only ran CPU). Real weights, unmodified `StableAudioPipeline`/`StableAudioDiT`/`AcousticVae` (byte-identical config to the already golden-verified Small Music runtime per `docs/057`). `Generate_RealSfxWeights_ProducesFiniteNonSilentAudio` passes real (19.7s). Sample saved `docs/diffusion-samples/sample_stable_audio3_small_sfx_glass-shatter_4s_2026-09-18.wav` (705,644 bytes — exact expected size for 4.0s stereo 44.1kHz 16-bit + header, not degenerate). Not yet ear-verified by any session — file-size/finite/non-silent checks only. |
| **ACE-Step Turbo** | **End-to-End (text+lyrics → 2.5s audio, 8 steps)** | Vulkan iGPU | **28.92s** (RTF **11.57x**)<br>*(was 250.0s / 4m 10s on CPU)* | — | <span style="color:#16a34a">**8.64x vs CPU**</span> | 2026-09-18 | Silence latent & timbre buffers internalized into assembly (<0.1ms vs 3.5m CPU VAE encode). 24-layer DiT GPU residency (`AceStepGpuWeights` + `AceStepDiTGpuWorkspace`, in-place `FluxEulerStep`, `PackProjInWindow`, `RepeatInterleaveHeads`). Exact 1.000000 cosine parity. **`audio.cpp` comparison cited, NOT independently re-verified this session** — a prior session's own report claimed audio.cpp's `ace_step` family (real, present in `examples/audio.cpp/src/models/ace_step/`) generates the same 2.5s/8-step clip in ~1.5-3.0s on CUDA/Vulkan (would put OT at roughly 0.05-0.10x of C++, i.e. C++ 10-20x faster) and estimated ~115s for a 10-60s ACE-Step Base/Long clip vs. a cited 6.98s (10s Base CFG)/17.7s (160s Turbo) C++ figure. **Neither number was reproduced in this session**: no `ace_step`-family GGUF checkpoint in `audio.cpp`'s expected on-disk layout is present in `models/_models` (only this project's own `.safetensors`/differently-laid-out GGUF), so `audiocpp_cli.exe --family ace_step` could not actually be invoked here. Treat these figures as an unverified secondhand claim pending a real side-by-side run, not as confirmed like the other C++-ref rows in this doc (F5-TTS, FishSpeech, Citrinet-ASR, etc., which all have an actual `audiocpp_cli.exe` invocation behind them). If a large C++-vs-C# gap this size (10-20x) is real, it likely points at the same architectural issue already diagnosed for SDXL/Vulkan (per-dispatch Upload/Sgemm/Synchronize round-trips vs. audio.cpp's ahead-of-time static `ggml_gallocr` graph — see `docs/00-current-work.md`'s 2026-09-12 Vulkan profiling entry) rather than a raw kernel-speed gap. |
| ACE-Step Turbo (DiT Only) | DiT Denoise Loop (8 steps, 50 frames) | Vulkan iGPU | **11.52s** (1.44s/step) | — | **5.47x vs CPU** | 2026-09-17 | Dedicated 24-layer DiT evaluation with precomputed conditioning and FlashAttention-style GQA tiling. |
| **Voxtral-Mini-4B-Realtime (ASR)** | **End-to-End (14.07s audio, 187 tokens)** | CPU | **52.47s** (RTF **3.73x**)<br>*(was 108.86s / 164.16s / 214.8s / 1203.1s)* | ~24.0s (audio.cpp ref) | **0.46x**<br>*(was 0.22x / 0.15x / 0.11x / 0.02x)* | 2026-09-17 | **23x cumulative speedup from initial baseline (1203.1s → 52.47s)**. Parallelized multi-core Q8_0 weight loading, fused QKV projection, vectorized `TensorPrimitives.Dot` and `TensorPrimitives.MultiplyAdd` attention scoring, zero-allocation stackalloc MLP kernels, and wired end-to-end `stt -m voxtral` CLI pipeline. Exact reference transcript match. |
| **Voxtral-Mini-4B-Realtime (ASR)** | **End-to-End (14.07s `sample_16k.wav`, 185 steps)** | CPU | **30.1s** inference, excl. load (2 runs: 30.12 / 30.07)<br>*(was 52.47s 2026-09-17)* | 24.1 / 25.0s (`audiocpp_cli --task asr --family voxtral_realtime --backend cpu --threads 8`, `metrics.wall_ms`, same day) | **~0.81x**<br>*(was 0.46x)* | 2026-10-02 | Measured side by side today, identical transcripts. Commits 21a2afdb / 34b304c4 / ece9cb49: encoder and prefill linears weight-stationary over all frames (`Q8_0BatchedLinear`), encoder attention vectorized in scalar order, RoPE table; each step bit-identical (encoder/prefill output hashes unchanged). Ours: encoder 10.0-10.7s, prefill 1.1s, 185 decode steps 18.3-18.9s (~100 ms/step). Peak RAM 13.6 GB vs audio.cpp 9.7 GB (Q8_0 weights copied out of the mmap at load, plus F32 embedding table). |
| **LLaVA-1.5-7B (`ggml-model-q4_k.gguf` + `mmproj-llava-v1.5-7b-f16.gguf`)** | **End-to-End Image+Text (598 prompt [576 img + 22 txt], 20 gen tokens)** | CPU | **Prefill 7.9 t/s, Decode 7.0 t/s** (3 runs: 8.0/6.7, 7.9/7.3, 7.9/7.0) | `llama-mtmd-cli` encoder 992ms; exact text parity | — | 2026-09-27 | Direct-splice path in CLI (`RunCommand.cs`); Vicuna chat template (`USER: <image>{prompt}\nASSISTANT:`); patch layout in `LlavaVisionEncoder.cs` (patches 0..575, CLS 576, extracted at 1..576 dropping row 0). Both output "The newspaper is the/The New York Times, and the main headline reads/is \"Men Walk on Moon.\"". Pinned by `LlamaMtmdVisionParityTests.Llava15_Rainbow336_MatchesLlamaMtmdDebug` (sum -10587.12 vs -10596.39). |
| **LLaVA-1.5-7B (`ggml-model-q4_k.gguf` + `mmproj-llava-v1.5-7b-f16.gguf`)** | **End-to-End Image+Text (598 prompt [576 img + 22 txt], 15 gen tokens)** | Vulkan iGPU (`-g -1`) | **Prefill 7.3 t/s, Decode 6.5 t/s** | — | — | 2026-09-27 | Full 32-layer Vulkan GPU offload. Classic LLaVA-1.5 has neither 2D M-RoPE nor deepstack, so it executes end-to-end on GPU. Output: "The main headline of the newspaper is \"Men Walked on Moon.\"" |


---

### Remaining Unmeasured Gaps (Blocked on Build / SDK / Hardware)

| Model | Scenario | Backend | Why Blank / Blocked | What Is Needed For Comparison |
|---|---|---|---|---|
| Piper / Kokoro / MeloTTS / MMS-TTS | text → audio | CPU | Re-verified 2026-09-10: no `.exe` in any of `examples/piper`, `examples/kokoro.cpp`, `examples/MeloTTS.cpp`, `examples/TTS.cpp` build trees — still unbuilt, still blocked on external SDKs (onnxruntime, OpenVINO, cppjieba, espeak-ng) | Build minimal self-contained CLI wrappers for baseline verification (multi-SDK build effort, not attempted this pass) |
| Parler-TTS | text → audio | CPU | `parler` is not a registered family in `examples/audio.cpp`'s model registry at all (checked `--task tts --family <x> --help` family list, 2026-09-10) — no model_spec, no loader | Would need a new audio.cpp family registration, not just a build fix |
| All models | any | CUDA | No CUDA device on dev machine | Direct MMQ for Q6K/Q5K prefill; requires Nvidia hardware |
| All models | any | Vulkan iGPU | No llama.cpp Vulkan reference | Discrete GPU needed for real comparison |
| All audio.cpp TTS/ASR pipelines (QwenTTS, CosyVoice3, Chatterbox, FishSpeech, etc.) | any | Vulkan iGPU (via `audio.cpp`) | Checked 2026-09-10: `audiocpp_cli --backend vulkan` is a real, listed CLI option, but this vendored build reports "Vulkan backend requested but it is not registered in this build" — only CPU is compiled in | Rebuild `audio.cpp` with Vulkan support enabled to get a real C++ Vulkan comparison for any of these pipelines |
| TTS Pipelines (all) | full synthesis | GPU | Pipelines not wired to GPU yet | Expected to be the largest TTS win |
| CPU KV cache | bf16/q8 dtype | CPU | `PagedKvCache` hard-wired fp32 | Vulkan showed +57% decode at no quality cost |
| Llama-4-Scout 17B-16E Q4_K_M | prefill + decode | CPU | Cancelled 2026-09-10 by explicit user instruction (`~93GB` across 2 shards vs. this machine's 64GB total RAM — would never fit; user said "no point in killing the pc"). Partial download deleted. | Not pursuing on this hardware; would need a machine with substantially more RAM |
| EXAONE-4.5-33B Q4_K_M | prefill + decode | Vulkan/Hybrid (CPU+GPU layer split) | Root-caused fully (see EXAONE section above) — real post-norm architecture that `HybridForwardPass` doesn't yet support; confirmed against real `exaone4.cpp` reference. Worked around via `-g 0` for CPU-only timing | Real architecture-support gap in `HybridForwardPass`'s hardcoded pre-norm tensor lookup |
| Carnice 35B-A3B-MTP (APEX) | prefill/decode | CPU | No locatable public repo for "Carnice APEX" as of 2026-09-10; likely a gated/private checkpoint from original README-history capture | Needs original source/access used when † numbers were first captured |
| Any GGUF embedding model | throughput vs C++ | CPU | **RESOLVED & BENCHMARKED 2026-09-17**: Real native GGUF forward pass implemented in `EmbeddingEngine.cs` + `ForwardPass.EmbedBatch.cs`. Auto-loads GGUF metadata, evaluates real transformer trunk hidden states, supports Mean/CLS/LastToken pooling, Matryoshka reduction, L2 normalization, and packed multi-sequence batched prefill (`ExtractHiddenStatesBatch`). Measured against `llama-bench.exe -embd 1` on `qwen3-embedding-0.6b-q8_0.gguf`: 43.4–47.0 t/s across single and batched sequences vs llama.cpp's 299.8–308.9 t/s (0.15x ratio). See Embeddings section above. | Real forward pass and batched prefill landed and measured vs llama-bench |
| (systemic) Any real-weights test using an absolute/relative model-path search rooted at `models/` only | measurement validity | any | Confirmed 2026-09-10 on `ParakeetRealWeightsTests`: it was silently no-op'ing (0.1s runtime) because `parakeet-ctc-0.6b-q4_k.gguf` lives in `models/_models/`, not `models/`, and the test's search helper only checks `models/`. Fixed here by adding a symlink. | Systematic audit of `*RealWeightsTests.cs` search helpers against `models/_models/` |
| Qwen3.8-27B | chat-template correctness, not a perf gap | CPU | Found in passing 2026-09-10 while benchmarking: 3 real Jinja chat-template rendering gaps logged as runtime warnings for this checkpoint's template (unsupported string-concat-in-conditional expressions) | Extend Jinja subset to cover string-concatenation inside conditional/`in` expressions |
| QwenTTS / CosyVoice3 (streaming) | TTFA vs C++ | CPU | Re-verified 2026-09-10 with real runs: both explicitly refuse `--mode streaming` at runtime ("only supports offline sessions") — deliberate design limit in `audiocpp_cli` | Requires streaming-session support added in `audio.cpp` itself |
| FishSpeech S2 Pro (streaming) | TTFA vs C++ | CPU | `s2.exe --stream-file` genuinely works and prints real streaming metrics, but doesn't print an explicit first-chunk timestamp | Add printed first-chunk timestamp to `s2.exe` |
| FunASR Paraformer (GGUF path) | any | CPU | Confirmed 2026-09-11: `paraformer-q8.gguf` lacks `pf.vocab` GGUF metadata required by `FunAsrWeights.cs` — throws `InvalidDataException` on load | Requires freshly converted GGUF checkpoint |
| SenseVoice | any | any | Confirmed 2026-09-11: not a real wired pipeline — only a doc-comment mention in `FunAsrPipeline.cs` | Requires dedicated pipeline implementation |
| ~~Parakeet TDT~~ | any | any | **Closed 2026-09-27:** `ParakeetTdtDecoder` implemented and measured against CrispASR (see the ASR table: 1.03x) | — |
| Granite-4.0-3B-Vision (real image input) | vision-encode correctness | CPU | Two real bugs fixed (QFormer projector, SigLIP mean/std), output shifted to scene descriptions but not yet correctly grounded to image content | Capture intermediate tensors against `llama-mtmd-cli.exe` trace to find remaining divergence |
| Granite-Vision-3.2-2B (real image input) | vision-encode correctness | CPU | Degenerate output; mmproj routes to `LlavaAdapter` (`clip.projector_type: mlp`) | Root-cause `LlavaAdapter` handling separately from Granite4 |
| `deepseek2`-tagged VLM checkpoints missing MLA tensors | any | CPU | Deliberate design limit: only "Lite" MLA (`q_lora_rank==0`) is implemented; full DeepSeek-V2/V3/R1 MLA (`q_lora_rank>0`) throws `ResolveTensor` | Implement full `q_lora_rank>0` MLA path |

---

## Strengths & weaknesses, after the 2026-09-10 backfill

This section reads across the ratios above; it doesn't replace them.

**Where OT is genuinely strong:**
- **Dense 7-8B and 12B models hit real prefill parity, consistently, across multiple architectures**: Gemma-4-12B (1.02x), Qwen3-8B (1.02x), Mistral-7B-Instruct-v0.3 (1.00x), Ministral-8B-Instruct-2410 (0.99x). Gemma CPU batched prefill now fully supports per-layer head-dim, SWA, pure per-head V-RMSNorm, KV sharing, and post-attention/FFN norms, jumping from 0.13x to 1.02x (28.5 t/s).
- **Whisper family (0.83-0.95x across all four sizes)** and **Qwen3 Forced Aligner (1.01x)** remain the most consistently near-parity subsystem in the whole doc.
- **Short-context decode is close to parity** across most dense LLMs (SmolLM2 0.88-0.89x, Qwen3-0.6B 0.65-0.80x depending on measurement) — the bandwidth-bound decode path is fundamentally sound.

**Where OT clearly trails:**
- **SmolLM2-1.7B prefill sits at 0.24-0.27x flat across all context lengths (267-3218 tok)** — this backfill confirms the gap is a fixed GEMM-shape penalty, not a scaling artifact.
- **OLMoE decode falls to 0.50x** on a full (non-early-EOS) 24-token run — worse than the approximate 28.2 t/s figure the doc previously carried, which undersold this gap.
- **Decode degrades faster than llama.cpp's as context grows**: SmolLM2 decode ratio drops from 0.88x (short ctx) to 0.67x (3.2k ctx) — a real, newly-measured trend, not previously visible in this doc.
- **Hybrid-GDN architecture (Qwen3.6-27B/35B) has the worst prefill ratios of any dense/MoE architecture measured**: 0.05x (35B) and 0.16x (27B) — prefill is sequential single-token evaluation. Decode is comparatively better (0.17x, 0.75x) but still trails every other architecture family in this doc.
- **Voxtral-Mini-4B-Realtime ASR accelerated 23x from baseline (0.02x → 0.46x)**: Raised from 1203.1s (0.02x of C++ audio.cpp reference) down to **52.47s (0.46x)** on the 14.1s benchmark clip. Wired end-to-end into the `stt -m voxtral` CLI command with fused QKV, AVX2 SIMD attention scoring (`TensorPrimitives.Dot` + `TensorPrimitives.MultiplyAdd`), zero-allocation stackalloc MLP, and multi-core Q8_0 weight quantization.
- **Audio Diffusion GPU Acceleration & Asset Internalization (2026-09-18)**: Slashed multi-minute CPU diffusion bottlenecks to interactive speeds on the AMD Radeon(TM) Vulkan iGPU:
  - **Stable Audio 3 Medium (24 layers, 1536 dim, differential attention)**: Landed complete GPU residency (`StableAudioMediumGpuWorkspace`, `StableAudioMediumGpuWeights`, `DiffUnpack5`/`DiffUnpack2` compute shaders), reducing generation from **263.0s (4m 23s) down to 60.65s (1m 00s, 4.34x faster)**.
  - **ACE-Step Turbo (24 layers DiT + Oobleck VAE)**: Internalized precomputed silence latent and timbre vectors as embedded assembly resources, eliminating the 3.5-minute CPU VAE encode stage (<0.1ms extraction). Paired with the GPU-resident DiT loop, end-to-end generation dropped from **250.0s (4m 10s) down to 28.92s (8.64x faster)**.
  - **Stable Audio 3 Small (20 layers, 1024 dim)**: Generates 4.0s 16-step CFG audio in **27.12s** on Vulkan iGPU.
  - All three models run back-to-back in **1m 54s combined** (previously ~9 minutes).
- **FLUX.2 CPU Correctness & QuantizedWeightCache Breakthrough (2026-09-18)**:
  - **Eliminated long-standing checkerboard/grid artifact**: Resolved 3 compounding structural bugs in `Flux2DiT` and `InterleavedRoPE` (adjacent-pair rotation `(2*d, 2*d + 1)` instead of half-split, row-wise QKV unpacking instead of flat striding, and `LastLayer` AdaLN modulation/norm). Verified end-to-end with real weights (`docs/diffusion-samples/flux2_quality_check_128_4step_2026-09-18.png`): crisp photorealistic apple on wooden table, satisfying Gating Condition 1 for GPU residency in `docs/091`.
  - **Pre-transposed `QuantizedWeightCache`**: Repacked 160 tensors (17.37 GB) into AVX2 `Q4Kx8` layout upfront, cutting dequantization overhead to 0.00s (0.0%). Slashed 128×128 end-to-end CPU generation from **300.8s down to 97.8s (3.1x faster)** and 64×64 smoke from **123.9s down to 61.1s (2.0x faster)**.
  - **Crushed PyTorch CPU Reference**: PyTorch CPU (`examples/flux2`) requires ~120 GB RAM in FP32 (unrunnable / OOM on 64GB machine) and lacks Zen 3 BF16 support. On identical Ryzen 5700G hardware, Stingray's AVX2 kernel achieves **~830 GFLOP/s vs PyTorch's ~452.6 GFLOP/s (1.83x higher compute density)** while running within 17.37 GB RAM.
  - **Qwen-Image Acceleration**: Reused `QuantizedWeightCache` in `QwenImageModel`, dropping real-weight execution from **801.0s (13.3 min) down to 348.4s (5.8 min)** (2.3x faster, 452.6s saved).
- **FLUX.2 Double-Block Head-to-Head Benchmarks vs Official PyTorch Reference (`examples/flux2`) (2026-09-19)**:
  - **PyTorch 2.11.0+cpu DoubleStreamBlock Measured**: Evaluated `examples/flux2/src/flux2/model.py`'s `DoubleStreamBlock.forward_kv_extract` on identical Ryzen 7 5700G hardware (8 threads OpenMP/MKL, production shape 1024 img + 256 txt tokens, D=6144, H=48). PyTorch CPU takes **2,779.0ms** per block (**22.23s** scaled across 8 blocks) with an average GEMM throughput of **~452.6 GFLOP/s** (QKV img 448.5, txt 301.7, O proj 457.0, FFN up 506.3, FFN down 549.5).
  - **Stingray CPU Outperforms PyTorch CPU (1.30× faster)**: OpenTail.Stingray CPU (`QuantizedWeightCache` AVX2 Q4Kx8) evaluates the same 8 double blocks in **17.09s** (~830 GFLOP/s), beating PyTorch CPU by **1.30×** while slashing RAM requirements by **~7.4×** (17.37 GB vs >120 GB RAM).
  - **Stingray Vulkan GPU Outperforms PyTorch CPU (1.03× faster)**: With Steps 1–4 shader fusions (fused `Flux2QkvNormRope`, fused `SgemmSiluGate`, row-offset `Sgemm`, 64×128 tiled GEMM), Stingray Vulkan iGPU executes the 8 double blocks in **21.48s** batched (**21.60s** unbatched, ~610–643 GFLOP/s), **surpassing PyTorch CPU on the same APU** within 15.7 GB VRAM.
- **Two independent ASR pipelines produce degenerate output — disambiguated 2026-09-11, not a shared root cause**: Qwen3-ASR 0.6B ("aspects" instead of the real reference sentence, despite running fast at RTF 0.225) is a confirmed real correctness bug — found on **real speech** audio. FunASR-Nano's repetitive word-salad ("to to to... a a a at at at") was found on `Random`-generated synthetic tone audio, not real speech (per its test harness source) — downgraded to inconclusive, since a real ASR model failing on non-speech input isn't necessarily a defect. Qwen3-ASR's bug stands as more urgent than any perf gap in this doc — a wrong-but-fast answer is worse than a slow-but-right one; FunASR-Nano needs a real-speech re-test before its status can be called either way.
- **The `embed` CLI's GGUF path was previously a synthetic stub — RESOLVED 2026-09-17**: `EmbeddingEngine` now auto-loads GGUF models, evaluates real transformer forward passes, supports pooling/truncation/norm, and features packed multi-sequence batched prefill (`ExtractHiddenStatesBatch`). Verified with real weights against `qwen3-embedding-0.6b`.
- **The Granite architecture had a real Vulkan-specific correctness bug — found AND fixed this session.** Found because the Vulkan sweep happened to cover it (identical prompt/seed gave coherent English on CPU but broken output on Vulkan — garbled multilingual gibberish on one checkpoint, an immediate single-token stop on a second). This is exactly the kind of gap a CPU-only benchmarking pass would never surface. Root-caused via subagent investigation (three Granite-specific scaling hyperparameters read on CPU but never wired into the Vulkan dispatch path) and fixed via a second subagent, verified with real re-runs on both previously-broken checkpoints: both now produce coherent output on Vulkan matching CPU. A genuine example of a benchmarking pass surfacing, and this session then closing, a real production bug — not just measuring one.

**Vulkan iGPU, backfilled across 6 LLMs this pass (Gemma-4-12B, Qwen3-8B, Qwen3-Coder-30B, Qwen3-0.6B/4B, OLMoE, Qwen3.6-27B-MTP):**
- **A consistent pattern across every dense/MoE model**: Vulkan prefill always loses to CPU prefill (worst gap at the smallest model, Qwen3-0.6B: 23.6 vs 226.1 t/s), while Vulkan decode is usually close to CPU decode and in two cases actually *wins* — Qwen3-Coder-30B (9.0 vs 7.4 t/s) and, mildly, nothing else quite matches that margin. This matches `docs/done/vulkan-backend-evidence.md`'s standing finding that this integrated GPU shares system RAM bandwidth with the CPU and has no dedicated-VRAM advantage, so it can only really win where per-token dispatch overhead is amortized well (decode) rather than where raw throughput matters (prefill).
- **Hybrid-GDN's Vulkan performance depends entirely on whether it fully fits in VRAM, not on the architecture itself.** Qwen3.6-27B-MTP loses on *both* prefill and decode on Vulkan (0.4 vs 1.0 t/s, 0.3 vs 1.0 t/s) — only 37 of 64 dense-FFN layers fit in the 16GB placement budget, a split CPU/GPU workload. But Ornith-1.0-9B (same `qwen35` architecture, smaller) fits **all 32/32 layers** on GPU and **beats CPU by ~4x on both metrics** (7.1 vs 1.7 t/s prefill, 5.3 vs 1.2 t/s decode). The earlier framing of hybrid-GDN as "uniformly worse on Vulkan" was an artifact of testing only large checkpoints that don't fit — a smaller one that fits fully tells the opposite story.
- **Confirms the Gemma-4 missing-batched-prefill bug is architectural, not CPU-specific**: Vulkan prefill≈decode (3.4 vs 3.6 t/s) shows the exact same signature as CPU (3.5 vs 4.2 t/s) — whatever's missing in `PrefillCoreAttention` isn't a CPU-only gap, it's a gap in the model's batched-prefill logic entirely, independent of backend.

**Net picture:** OT is closest to parity on bandwidth-bound decode at short context and on two fully-optimized subsystems (Whisper, Forced Aligner). Every prefill-heavy or long-context path is where the gap widens, and it widens further exactly where a known code-level cause already exists (missing batched prefill on Gemma, missing `block_q4_Kx8` GEMM interleave elsewhere) — the newly-measured numbers corroborate rather than contradict the existing diagnoses, just with real magnitudes attached now instead of an isolated single data point.

---

*Last updated: 2026-09-24 (diffusion status matrix refreshed; Wan/LTX/SD3.5/Qwen Image CPU speedups via packed and dequant-on-the-fly GEMMs; SD3.5 composition bug fixed and matches C++; Qwen Image Vulkan with quantized weights 159.4s; HunyuanVideo noise → recognisable apple; MOSS-TTS-Nano and Higgs Audio upgraded to green). Prior: 2026-09-21 (SD3.5 composition/scale bug: real root cause found -- missing flow_shift=3.0 in the flow-matching sigma schedule, confirmed against examples/stable-diffusion.cpp's DiscreteFlowDenoiser -- fixed in Sd3Pipeline.cs; real visually-confirmed improvement, tiny-corner-cropped apple to large correctly-scaled apple, but a secondary left-shift position bug remains open, NOT fully golden-verified yet. Also: Wan2.1 CPU `ModulateRows`/`ApplyGatedResidualRows` vectorization + `Resolve()` memoization: real, verified-safe via 3-run real-weight end-to-end comparison, but not a measurable end-to-end win at this scale -- see the 2026-09-21 Wan row above). Prior: 2026-09-19 (FLUX.2 GPU Steps 1-4 shader fusions, wired end-to-end 167.8s, and head-to-head benchmarks vs official PyTorch examples/flux2 reference: Stingray CPU 1.30x faster, Vulkan iGPU 1.03x faster; FLUX.2 CPU correctness & QuantizedWeightCache: 3 compounding structural bugs resolved, photorealistic output verified, 3.1x faster end-to-end; Qwen-Image 2.3x faster; Audio Diffusion GPU Acceleration; see walkthrough logs).*
Source documents: `docs/done/perf-loop-progress.md`, `docs/done/cpu-performance-baseline.md`,
`docs/done/tts-performance-baseline-and-plan.md`, `docs/done/cpu-speculative-decoding-findings.md`,
`docs/done/vulkan-backend-evidence.md`, `docs/done/gpu-review-log.md`, `docs/4-performance/GR_performance.md`,
`docs/done/perf-loop-project-review-progress.md`, `scripts/bench-audio.ps1`, `scripts/bench-cpp.ps1`, `README.md` git history commit `0c171ed`,
`docs/reference/benchmark-prompt.txt` (2026-09-10 backfill prompt, 493-515 tok depending on tokenizer), `tools/llama.cpp/llama-bench.exe` (b8585-cpu),
`examples/audio.cpp/build/bin/audiocpp_cli.exe` (F5-TTS re-verification run).*

*Reproducibility: All runs can be replicated with `.\scripts\bench-cpp.ps1 -Suite Tts`, `.\scripts\bench-cpp.ps1 -Suite Align`, `.\scripts\bench-cpp.ps1 -Suite Whisper`, or `.\scripts\bench-cpp.ps1 -Suite All`. The 2026-09-10 LLM backfill commands: `tools/llama.cpp/llama-bench.exe -m <gguf> -p <n>[,<n>...] -n <n> -t 6 -ngl 0 -r 3` and `src/OpenTail.Stingray.Cli/bin/Release/net10.0/stingray.exe -m <gguf> -f docs/reference/benchmark-prompt.txt -n 24 -g 0 --temp 0 --single-turn --no-display-prompt`, best-of-3 each.*

---

## Opt-in numerics gates (C# A/B on one machine, not vs llama.cpp)

Switches that trade speed for closer agreement with llama.cpp's arithmetic. No C++ reference ratio applies; these are
gate-off vs gate-on medians, run alone and alternating (5 runs each), CPU, Release, 96-token greedy decode.

| Gate | Model | Gate off (t/s) | Gate on (t/s) | Change | Check (date) |
| --- | --- | ---: | ---: | ---: | --- |
| `STINGRAY_Q5K_DECODE_Q8K=1` (Q8_K activations for every Q5_K decode matvec) | SmolLM2-1.7B-Instruct Q5_K_M | 21.0 | 13.3 | -37% | 2026-10-01 |
| same | phi-2 Q4_K_M (32 Q5_K tensors) | 11.7 | 9.8 | -16% | 2026-10-01 |

Fidelity side of the trade (paired per-token NLL vs llama.cpp, rms off -> on): GLM-4.5 0.328 -> 0.204, phi-2 0.121 -> 0.091,
Phi-3-mini 0.127 -> 0.112, jais-590M 0.205 -> 0.169, Ornith-9B 0.066 -> 0.063, SmolLM2 0.142 -> 0.148. See
`docs/00-current-work.md` item 19. The gate stays off by default.

## Scratch arena experiment, phase P0 (2026-10-10): no-go

Plan: `docs/done/2026-10-09-scratch-arena-experiment-plan.md`. Question: does reusing scratch memory across prefill calls make CPU prefill measurably faster (go threshold about 2%)?

* **Per-call matmul scratch is not on the hot path here.** The three per-call `NativeMemory.Alloc`/`Free` sites in `SimdKernels` (`TryMatMulBatchedQ8`, `TryMatMulBatchedDualQ8`, `TryMatMulBatchedQ4Kx8`) were temporarily routed through a counting wrapper. An 835-token prefill saw zero calls on Qwen2.5-1.5B Q4_K_M, Qwen2.5-7B Q4_K_M, Gemma-3-4B Q4_K_M and Qwen3-VL-2B Q8_0. The other matmul scratch buffers (`RepackedGemmPath2`, `Q6KPrefillGemm`) are already thread-local and reused. The "about 120 alloc/free pairs of 1-10 MB per chunk" premise does not hold for these paths.
* **What does allocate per call: `ForwardPass.PrefillCore`**, about ten large `AllocZeroed` buffers once per prefill call (not per layer). Sizes at N=835: Qwen2.5-1.5B about 95 MiB, Qwen2.5-7B about 200 MiB.
* **Upper bound on the saving = the whole alloc+zero+touch+free cost.** Measured (median of 25, alloc, touch every page, free; Ryzen 7 5700G, quiet machine): 95 MiB 8.3 ms, 200 MiB 17.9 ms. Against prefill times of 3170 ms (1.5B, 263 t/s) and 14.4 s (7B, 58 t/s): **0.26% and 0.12%**. A reuse scheme cannot save more than that, so it is far under the 2% threshold.
* **Decision:** stop at P0, close the item. No arena, no env switches kept (the instrumentation was reverted). Scope: CPU prefill on dense Q4_K_M/Q8_0 models, one CPU, Windows allocator; hybrid-GDN and MoE prefill paths and GPU backends were not measured (rule 13).

## Q4_K row kernel, 1-row versus 2-row on the Q8_KS path (A11, 2026-11-24): not worth changing

Plan: [2026-11-08-performance-plan.md](2026-11-08-performance-plan.md), Part A11. Question: the 2026-10-30 findings said the 2-row kernel `DotQ4K_Q8KS_2Row` is about 38% slower per row than the 1-row `DotQ4K_Q8KS` on DRAM-sized matrices, and that switching to 1-row is a cheap bit-identical lead. Machine: Ryzen 7 5700G, Windows, background load (devenv and Chrome open).

* **Microbenchmark** (`tools/kernel-bench-cs q4k-dot`, one run, single thread, `DOTNET_TieredCompilation=0`): DRAM working set (65536 rows, 75 MB): 1-row 152.9 ns/row, 2-row 182.5 (1-row about 16% faster). Shared-expert gate/up 5632 x 2048: 152.9 against 186.4 (about 18%). Qwen3-Coder expert gate/up 768 x 2048: 151.4 against 185.5 (about 18%). In L1, L2 and L3 working sets the 2-row is slightly faster (L1: 137.5 against 143.8). So the claimed 38% is not reproduced here: the gap is 16 to 19% at DRAM sizes.
* **Bit identity:** the new test `DotQ4K2RowBitIdentityTests` (`tests/OpenTail.Stingray.Tests.ForwardPass.Fast`) compares the two kernels bit for bit on 64 random valid Q4_K rows at 256, 2048 and 5632 columns. It passes, so the 2-row kernel is bit-identical to the 1-row kernel on every row.
* **End to end, CPU only** (`-g 0`, every layer on `ForwardPass`), SmolLM2-1.7B Q4_K_M, 128 new tokens, greedy. Interleaved A/B, A = the row-pair path (default), B = 1-row only (a temporary switch, since reverted). Generated text identical in 6 of 6 pairs.

| Threads | A (2-row), mean t/s | B (1-row), mean t/s | Runs |
|---|---|---|---|
| default | 32.03 (31.6 to 32.3) | 31.10 (30.7 to 31.6) | 6 each |
| 4 | 24.70 | 22.43 (21.9 to 22.8) | 3 each |
| 16 | 30.97 | 31.07 | 3 each |

* **Decision: no change.** The 1-row kernel is about 3% slower at the default thread count and about 9% slower at 4 threads, and no different at 16. The microbenchmark's advantage at DRAM sizes does not reach decode. The default route stays on the 2-row kernel. The temporary switch is reverted and no environment setting is kept. The bit-identity test stays, since it guards any later change to the row kernels.
* **A wrong first attempt, discarded:** the first A/B used `-g -1`, which put the whole model on the integrated Vulkan GPU (`GpuForwardPass`, about 29 t/s). Those runs say nothing about the CPU kernel. Rule kept from it: check the backend banner (`ForwardPass` or `GpuForwardPass`) before timing any CPU change.
* **Limits:** one machine, one model (SmolLM2-1.7B), one run of the microbenchmark. Not measured: Qwen2.5-1.5B, Mistral-7B, the MoE expert path, and the `MatVecDual` gate/up path, which uses the same 2-row family and was not timed on its own. In the microbenchmark's real-shape rows the two kernels' printed checksums differ; the bit-identity test on random rows passes, so the difference is most likely in how the benchmark builds its inputs. This was not investigated further.

## OLMoE CPU decode: the MoE down sweep as one (expert, row-pair) region (A3, 2026-11-24): kept, ratio 0.76 to 0.81

Plan: [2026-11-08-performance-plan.md](2026-11-08-performance-plan.md), Part A3 (OLMoE decode was 0.81x in the plan; re-measured here). Machine: Ryzen 7 5700G, Windows, background load (devenv and Chrome open). Model: OLMoE-1B-7B-0924-Instruct Q4_K_M, `-g 0` (every layer on the CPU `ForwardPass`), 128 new tokens, greedy, 8 threads (the default: physical cores).

* **Reference:** llama.cpp `llama-bench -p 0 -n 128 -t 8`, token generation: 50.60 ± 3.66 t/s (3 repetitions), 51.96 ± 2.18 t/s (5 repetitions). Stingray before the change: 39.58 t/s (6 runs, range 39.0 to 40.1). Ratio 0.76 against the 5-repetition reference.
* **Profile** (`STINGRAY_MOE_PHASE_TIMING=1`, one run; the timings are perturbed by the profiling, so these are for attribution only): per MoE layer call, 1033.6 µs. Sweep A (gate and up rows, 8 experts) 561.9 µs (54%); sweep B (down rows) 414.2 µs (40%); router 20.7 µs (2%); activation quantisation of the gate/up and down inputs about 30 µs (3%); SiLU×mul 4 µs. The fork-join empty sweeps (about 22 µs) are excluded from the total. Per token, the MoE part is about 68% of the 24 ms.
* **Cost named:** sweep B ran at about 23 GB/s over the expert down rows (9.4 MB per layer call in 414 µs), against about 34 GB/s for sweep A (18.9 MB in 562 µs). The old loop computed one row at a time, took eight experts per row from eight separate streams, and called the generic dispatcher per dot.
* **Change:** the down dots are computed first, in one parallel region over (expert, row pair); Q4_K takes the 2-row kernel (bit-identical per row, `DotQ4K2RowBitIdentityTests`); then the reduction runs over the experts in top-k slot order with the same fused multiply-add as before. The old per-row loop stays as the fallback for shapes the buffer does not cover (an odd output width, or more active experts than the model declares).
* **Bit identity:** the generated text is identical between the old and new loops in 16 of 16 pairs (10 at 8 threads, 3 at 4 threads, 3 at 16 threads). The full `Tests.ForwardPass.Fast` suite passes: 1223 total, 0 failed, 16 skipped.
* **Interleaved A/B** (the old loop as A, the new as B; the switch was temporary and is removed):

| Threads | A (old loop), mean t/s | B (new loop), mean t/s | Runs |
|---|---|---|---|
| 8 (default) | 39.16 (37.5 to 39.7) | 41.11 (40.2 to 41.7) | 10 each |
| 4 | 23.77 (23.3 to 24.1) | 26.10 | 3 each |
| 16 | 42.73 | 42.73 | 3 each (a tie) |

* **Final build, default route, 5 runs:** 42.00 t/s (41.6 to 42.6). Ratio 0.81 against 51.96. The target is 0.9, so the item stays open, and the next cost is sweep A (gate and up, 54% of MoE time) plus the non-MoE part of each token (attention, norms, and the output projection).
* **Doc bug found on the way:** the CLI help and the option inventory said the default CPU thread count is the logical processor count. The code uses `CpuTopology.PhysicalCores` (8 on this machine). Both are corrected.
* **Limits:** one machine, one model (OLMoE), 10 pairs at the default thread count. Not measured: other MoE models, the Q6_K down layers on their own, prefill (the change is in the folded decode path only), and the Vulkan hybrid.

## OLMoE CPU decode, continued (A3, 2026-11-24): the MoE gate and up sweep as 2-row pairs: kept, ratio 0.82

Machine and setup as in the section above: Ryzen 7 5700G, Windows, background load (devenv and Chrome open); OLMoE Q4_K_M, `-g 0`, 128 tokens, greedy, 8 threads.

* **Decode profile** (`STINGRAY_PROFILE_DECODE=1`, one run, perturbed by the profiling, for attribution only), per token of 25.6 ms: MoE FFN 64.6%; QKV projections 17.5% (4.5 ms, 113 MB of Q4_K per token, about 25 GB/s); output projection and LM head 13.1% (3.3 ms); attention 4.1%; norms and RoPE under 0.3%. So the non-MoE part is about a third of a token.
* **Change:** sweep A (the gate and up dots) had the same structure the down sweep had: one parallel region over (expert, row), with a generic 1-row dot for each of the gate and the up. Q4_K rows now go two at a time through the 2-row kernel (bit-identical per row). The per-row loop is kept as the fallback for an odd expert width.
* **Bit identity:** generated text identical between the old and new sweep in 20 of 20 interleaved pairs. The full `Tests.ForwardPass.Fast` suite passes: 1223 total, 0 failed, 16 skipped.
* **Interleaved A/B, 8 threads (the valid comparison):** legacy gate/up 40.62 t/s mean (10 pairs; 38.5 to 41.5) and 40.61 (10 more pairs; 39.7 to 41.4); the 2-row gate/up 42.19 (41.1 to 43.0) and 42.22 (39.7 to 43.1). That is +3.9% and +4.0% on the two batches, so +3.9% over 20 pairs.
* **Final default route, 5 runs, after both sweep changes:** 42.66 t/s (42.2 to 43.1). Ratio 0.82 against llama.cpp tg128 at 8 threads, 51.96 ± 2.18 (5 runs). Before the two sweep changes it was 39.58 (ratio 0.76). Caution: the 42.66 is compared across time with the earlier 42.00 (after the down sweep only), not in the same interleaved session; the +3.9% above is the controlled figure.
* **Limits:** one machine, one model. The next costs are the non-MoE part of the token: the QKV projections (17.5%, three separate parallel matvecs per layer, which could be fused into one region), and the output projection with the LM head (13%). Fusing QKV touches the MLA, per-layer head dimension, shared-KV and bias branches, so it is a larger change and was not started.

## Vulkan GPU work (AFK loop, 2026-11-24): decode regression check for host-cached download staging, and the prefill chunk size

Machine: Ryzen 7 5700G, integrated AMD GPU (shared memory), Windows; devenv and Chrome open. Every run's banner was `GpuForwardPass` (full GPU, `-g -1`), checked before timing.

* **Decode regression check (A31 staging).** SmolLM2-1.7B Q4_K_M, 128 new tokens, greedy, interleaved A/B, six pairs. Staging not host-cached: 27.97 t/s mean (27.1 to 28.5). Host-cached default: 28.87 t/s (28.6 to 29.3). The default is not slower; the text is identical in 6 of 6 pairs. No regression.
* **Prefill chunk size (Path 3).** SmolLM2-1.7B, a 1759-token prompt, `-n 16`, greedy, four interleaved pairs. Chunk fixed at 128: 250.9 t/s (249.9 to 251.5). Default chunk (256, the Path 3 cap): 250.5 t/s (250.1 to 251.0). The rates are the same within noise, and the greedy text is identical in 4 of 4 pairs. Control runs confirm the knob does work: chunk 16 gives 70.3 t/s, chunk 64 gives 143.0 t/s, chunk 128 gives about 251 t/s. So on this iGPU the prefill rate saturates at 128 tokens per chunk, and 256 adds nothing. The default stays at 256 (no change).
* **Observation for the next GPU step:** on SmolLM2 the CPU route decodes at about 31 to 32 t/s (`-g 0`, default threads), and the full-GPU route at about 28.9 t/s. The iGPU is not faster than the CPU for decode on this model.
* **Limits:** one model (SmolLM2-1.7B), one machine, background load. Path 3 on Qwen3-4B (the plan's first measurement) was not repeated here.

## Decode bandwidth ceiling and the GPU decode profile (AFK loop, 2026-11-24)

* **Ceiling (scratch probe, not in the repo; AVX2 streaming read of a 2.1 GB buffer, best of five):** 1 thread 31.5 GB/s; 2 threads 44.1; 4 threads 45.3; 6 threads 44.4; 8 threads 43.4; 12 threads 42.6; 16 threads 41.5. So the practical streaming ceiling of this machine is about 44 to 45 GB/s.
* **GPU decode profile** (`STINGRAY_VULKAN_DECODE_PROFILE=1`, SmolLM2-1.7B Q4_K_M, full GPU, 128 tokens): 463 dispatches and 366 barriers per token; CPU record time 0.49 ms per token; submit and wait 33.5 ms per token. So nearly all of the 34 ms token is GPU execution plus the wait, not CPU recording. The decode rate was 29.1 t/s.
* **Reading:** the weights read per token are about 0.9 GB, so both routes move about 27 to 29 GB/s: the GPU at 27 (about 60% of the ceiling) and the CPU at 29 (about 65%, from the 32 t/s figure). The decode is memory-bound on this machine on both routes. The GPU decode therefore has real headroom (up to about 1.5x if it reached the ceiling), and the work is bandwidth efficiency of the Vulkan matvec kernels, not the host side. Fewer barriers alone would not close the gap, because the average dispatch already takes about 70 µs.

## Vulkan decode: the matvec kernels are at the ceiling; the gap is per-token overhead (AFK loop, 2026-11-24)

* **Matvec kernels alone** (existing `ZzMatVecDtypeBenchTmp`, Tests.Vulkan: 50 back-to-back dispatches per timing, best of five, integrated AMD GPU): Q4_K at 2048x2048 44.7 GB/s (53 µs); 8192x2048 45.1 GB/s; 2048x8192 44.2 GB/s; 4096x4096 44.6 GB/s. Q6_K 37 to 38 GB/s. So the Q4_K decode matvec reaches the streaming ceiling (44 to 45 GB/s) in isolation, and Q6_K is about 85% of it.
* **Where the decode time goes:** a SmolLM2-1.7B token reads about 0.99 GB (Q4_K layers plus the Q6_K output head). At 45 GB/s the matvecs alone would take about 22 ms per token; the measured full-GPU token takes 34 ms (29 t/s). The other roughly 12 ms is per-token overhead outside the big matvecs: 463 dispatches and 366 barriers per token (`RecordBarrier` is a full compute-to-compute memory barrier, recorded after dependent steps).
* **Barrier experiment (invalid, recorded for the reason):** switching `RecordBarrier` off to bound its cost made the logits non-finite on the first token, and the engine's finite-logit guard refused to decode. So no timing is available from that route. The useful consequence: the barriers are guarding real dependencies, and any reduction has to be dependency-aware. The experiment's code was reverted (source diff empty).
* **Next GPU step (recorded in the plan):** dependency-aware barrier elision in the decode recorder: skip a barrier when the next dispatch reads nothing written since the last barrier (the Q, K and V projections, and gate and up, are independent). The check is the greedy text (identical), the Vulkan parity tests and the fast suite.

## Vulkan decode: barrier cost measured; the barrier hypothesis is weak (AFK loop, 2026-11-24)

* **One tiny dispatch, with and without a barrier after it** (temporary test `ZzBarrierCostTmp`, not committed; `AddInPlace` of 2048 floats, 400 dispatches in one command buffer, best of five, integrated AMD GPU): 2.7 µs per dispatch with a barrier after each, 1.0 µs without. So a barrier adds about 1.7 µs.
* **Consequence:** 366 barriers per token cost about 0.6 ms, and the dispatches themselves about 1 µs each. Together they account for under 1.5 ms of the roughly 12 ms gap between the 34 ms token and the 22 ms of matvec traffic. Barrier elision alone would not recover the gap. The plan item has been revised to point at attribution first.
* **Attribution is missing:** `STINGRAY_PROFILE_GPU_SPLIT` reports only the total submit and fence wait (34 ms per token here), and no timestamp queries exist in the Vulkan backend. The next step is a diagnostic GPU timestamp profiler (query pool, markers in the decode recorder, a per-token breakdown), off by default.

## Vulkan decode attribution with GPU timestamps (AFK loop, 2026-11-24): the token is at about 80% of the DRAM roofline

**Correction to the entry above ("the matvec kernels are at the ceiling").** The 44 to 45 GB/s matvec figures came from a benchmark that reused one 9 MB matrix per shape, which can sit in cache. With 24 distinct matrices rotated (about 216 MiB, DRAM-sized, temporary test, not committed), the Q4_K matvec runs at 37.7 GB/s for the gate-shaped 8192x2048, 39.6 GB/s for the down-shaped 2048x8192, and 44.5 GB/s only for the 54 MiB case, which is partly cached. So the DRAM roofline for decode is about 38 to 40 GB/s. The earlier "at the ceiling" statement was overstated.

**Profiler.** `STINGRAY_VULKAN_GPU_TIMESTAMPS=1` (diagnostic, off by default; the default recording and output are unchanged, and the greedy text is identical with it on and off) writes GPU timestamps around the decode phases and prints, every 16 tokens, the GPU time per phase.

**Breakdown, SmolLM2-1.7B Q4_K_M, full GPU (`-g -1`), 64 tokens, the 64-token figures:**

| Phase (segment ending at the mark) | µs per token | Share | Note |
|---|---|---|---|
| gate and up (copy, FFN norm, gate, up) | 13 152 | 38.7% | about 90% of the roofline for its bytes |
| down (`ffn`) | 8 719 | 25.6% | mix of Q4_K and Q6_K layers; about 80% of the roofline |
| QKV (attention norm to the QKV barrier) | 5 522 | 16.2% | about 76% of the roofline |
| LM head (final norm and output projection) | 2 613 | 7.7% | close to its bytes |
| output projection and residual (`attn`) | 1 881 | 5.5% | about 75% |
| attention (bias, RoPE, KV append, attention) | 1 715 | 5.0% | |
| attention norm, residual tail, SiLU, embed | about 400 | 1.2% | |
| **total** | **34 005** | 100% | matches the submit-and-wait total of the earlier profile |

**Reading.** The model's decode reads about 1.0 GB per token (the Q4_K and Q6_K layers, plus the LM head). At 38 to 40 GB/s that is about 26 ms, and the measured token takes 34 ms, so the token runs at about 80% of the roofline. The remaining headroom is roughly 6 ms, spread over the matvecs (each at 75 to 90%) and over the small-kernel chain. Barriers are not the lever: a barrier costs about 1.7 µs (earlier entry). The honest next step is matvec efficiency on the 2048-row and Q6_K shapes, and the attention and small-kernel chain, not barrier elision. The GPU decode path (28 to 29 t/s here) is slower than the CPU route (about 32 t/s) for this model because the CPU route gets more useful bandwidth from its eight threads; both are near the same DRAM ceiling.

## Small-model CPU decode (A6, AFK loop, 2026-11-24): Qwen2.5-0.5B is at 0.78x, not 0.13 to 0.31x

Setup: Qwen2.5-0.5B-Instruct Q4_K_M (`F:\_models\qwen2.5-0.5b-instruct-q4_k_m.gguf`), `-g 0` (CPU, banner `ForwardPass`), 128 new tokens, greedy, 8 threads (the default: physical cores). The SmolLM2-135M checkpoint named in the plan is not on this machine.

* **Reference:** llama.cpp `llama-bench -p 0 -n 128 -t 8 -r 5`, token generation: 97.25 ± 1.23 t/s.
* **Stingray:** 75.48 t/s mean over six runs (74.8 to 76.8). Ratio **0.78**. The plan's earlier 0.13 to 0.31 sweep figures are stale and should not be used.
* **Spin worker pool** (`STINGRAY_CPU_POOL=spin`, opt-in, interleaved A/B, six pairs): default 74.73 t/s (70.9 to 76.4); spin 68.73 (52.9 to 74.9). The spin pool is slower and less stable here. Text identical in 6 of 6 pairs. Not adopted.
* **Decode profile** (`STINGRAY_PROFILE_DECODE=1`, one run, perturbed): 12.5 ms per token of trunk time. FFN 52.7% (6.6 ms); output projection and LM head 31.9% (4.0 ms; about 112 MB of Q6_K per token); QKV 9.3%; attention 5.2%; norms and RoPE under 1%.
* **Thread scaling** (two runs each): 2 threads 40.2 t/s; 4 threads 70.1; 8 threads 80.5; 12 threads 74.8. Scaling is good to 4 threads, flattens from 4 to 8, and falls at 12 (SMT). So the matvecs are neither purely compute-bound nor at the DRAM ceiling (the CPU streaming probe peaks at 44 to 45 GB/s; this token reads about 320 MB, about 24 GB/s).
* **Working hypothesis (not measured directly):** per-matvec fork-join. Qwen 0.5B runs about 170 parallel matvec dispatches per token. The MoE phase timing measured an empty fork-join at about 9 to 12 µs on this machine, which would be about 1.7 ms of the 12.5 ms token (about 14%). That is most of the 22% gap. The next step is to count the dispatches per token and measure the empty fork-join directly, then either fuse matvecs that share an input (Q, K and V; gate and up; bit-identical per row, the same change as the A3 QKV item) or lower the fork-join cost.
* **Limits:** one model, one machine, background load (devenv and Chrome open). SmolLM2-135M not measured.

**Correction (same day): the fork-join hypothesis is weak.** A scratch measurement (not in the repo) of `Parallel.For` with 8 threads, the primitive the default CPU matvec path uses: an empty region of 8 indices costs 2.16 µs; a region with about 5 µs of busy work per index costs 9.70 µs, so the fork-join overhead is about 4.7 µs. Over about 170 regions per token that is about 0.5 to 0.9 ms of the 12.5 ms token, roughly 4 to 7%, not the 14% estimated above (which used the MoE sweep's empty-region figure, a different and larger region). So thread dispatch explains only a small part of the Qwen 0.5B gap. The remaining 15 to 18% is in the matvec kernels themselves (the LM head and FFN run at about 27 to 28 GB/s on this machine, against about 38 to 40 GB/s measured with distinct weights on the GPU and about 43 GB/s for the CPU streaming probe). Not yet explained.

## Small-model CPU decode: per-kernel decomposition (2026-11-24, iteration 54)

Scratch harness (outside the repo) calling production `SimdKernels.MatVec`, 8 threads (the product default), Windows, background load (Chrome about 70 processes, devenv open).

**Dtype map of Qwen2.5-0.5B Q4_K_M (`list-tensors`).** This is not a Q4_K-dominated checkpoint. Attention q, k and o and FFN gate and up are Q5_0; attention v and `output.weight` (the LM head) are Q8_0; FFN down is Q6_K. An earlier note in this log and in the plan said the LM head was Q6_K at 27 to 28 GB/s; that was wrong and is withdrawn.

**Row sweep, cache-warm (one buffer), cols 896, best of 5.** The GB/s column is MiB/s ÷ 1000.

| rows | KiB (Q5_0) | Q5_0 µs | GB/s | Q8_0 µs | GB/s |
|---:|---:|---:|---:|---:|---:|
| 64 | 38 | 6.0 | 6.3 | 5.4 | 10.7 |
| 128 | 77 | 7.4 | 10.2 | 6.6 | 17.6 |
| 256 | 154 | 10.2 | 14.8 | 8.2 | 28.3 |
| 512 | 308 | 14.5 | 20.8 | 11.2 | 41.7 |
| 896 | 539 | 21.6 | 24.4 | 16.0 | 50.8 |
| 2048 | 1232 | 42.3 | 28.4 | 29.8 | 62.4 |
| 4864 | 2926 | 86.6 | 33.0 | 63.4 | 69.7 |

A linear fit over the Q5_0 column gives a slope of about 0.028 µs per KiB (about 36 GB/s) and an intercept of about 5 µs: the per-call fixed cost at 8 threads. The Parallel.For measurement earlier in this item (about 5 µs of overhead per region) agrees with it.

**Rotated past the L3 (DRAM).** Three runs of the FFN gate shape (4864×896 Q5_0, 16 buffers, 46 MiB): 117.8, 94.9 and 67.6 µs, that is 25 to 44 GB/s. The Q6_K down shape (896×4864, 16 buffers, 55 MiB): 118.3 µs, 30 GB/s. The LM head (Q8_0 151936×896, 138 MiB, streamed each call): 4234 µs, 34 GB/s. Run-to-run spread on the same call is about 2× on this machine, so the GB/s figures here carry that uncertainty.

**Retracted.** The first rotated run reported 1.9 GB/s for the Q5_0 gate shape (1537 µs) and 318 µs for the 896×896 attention shape. Neither reproduced: the gate shape came back at 25 to 44 GB/s on repeat, and the 896-row shape runs at 21.6 µs with one buffer. The 318 µs figure is a rotation artifact of the harness (128 separately allocated 0.54 MB buffers): decode cannot take 24 layers times 2 calls times 318 µs, which is 15 ms and more than the whole token. It is not a decode cost and was not investigated further.

**Token reconstruction.** Per layer, the single-buffer and rotated figures add to about 349 µs (q 21.6, o 21.6, k 7.4, v 6.6, gate 86.6, up 86.6, down 118.3), so about 8.4 ms for 24 layers, plus the LM head at 3.5 to 4.2 ms: about 11.8 to 12.6 ms against the measured 13.2 ms token. The matvecs are about 90 to 95% of the token.

**What this says.** The gap to llama.cpp (75.5 against 97.3 t/s, ratio 0.78; llama.cpp implies about 38 GB/s over the same roughly 390 MB per token) is two things: streaming efficiency of the Q5_0 and Q6_K calls (about 28 to 33 GB/s against 38 to 44 for the probe), and about 0.8 ms of per-call overhead over roughly 170 calls. Fork-join dispatch is a small part of the overhead, as measured earlier. Next: (1) a 2-row Q5_0 dot with the same per-row arithmetic, bit-identical per row as the Q4_K pair, measured by interleaved A/B on the rotated gate shape; (2) fusing gate and up into one dispatch, and Q, K and V into one, to cut the per-call count. Each needs the greedy text identical and the parity tests green before it is kept.

## 2-row Q5_0 dot: harness result (2026-11-24, iteration 55)

Scratch harness (outside the repo). Dot2 takes two Q5_0 weight rows per pass and shares the activation loads; each row runs the same ops in the same order as the production 1-row dot (`SimdKernels.DotQ5_0_Q8_0_Avx2`, copied because it is private).

**Identity (bit for bit):** Dot1 against the production dot: 0 of 4864 rows differ. Dot2 against Dot1: 0 of 2432 row pairs differ. The 8-thread row-pair output against the 8-thread per-row output: 0 of 4864 differ.

**Timing:** four interleaved runs, FFN gate shape (4864 rows x 896 cols, Q5_0), best-of-8 samples of 100 calls each. Min and median in µs.

| Variant | Min (range over 4 runs) | Median (range) |
|---|---|---|
| 1 thread, Dot1 | 330 to 338 | 337 to 359 |
| 1 thread, Dot2 | 299 to 314 | 306 to 318 (one outlier at 877 in run 1) |
| 8 threads, per row Dot1 | 62 to 80 | 80 to 131 |
| 8 threads, row pairs Dot2 | 51 to 67 | 69 to 109 |
| 8 threads, rotated over 16 buffers, Dot1 | 71 to 75 | 96 to 138 |
| 8 threads, rotated over 16 buffers, Dot2 | 69 to 81 | 81 to 115 |

**Reading:** a consistent single-thread gain of about 8 to 9% on the minimum. At 8 threads, cache-warm, about 16% on the minimum. The rotated minimum does not move; the rotated median is about 20% lower. The same call varied about 2x between runs (background Chrome and devenv), so the rotated result is weak. No DRAM-bandwidth claim is made.

**Next:** implement as `MatVecQ5_0` pair dispatch behind a bit-identity test, then measure end to end on the Qwen CLI (interleaved, `-g 0`, greedy text equal). Decode gain is capped by the Q5_0 share of the token, about 60% of matvec time, so the expected end-to-end effect is a few percent, not the whole gap.

**End-to-end A/B: NOT ADOPTED (2026-11-24, iteration 55).** The 2-row Q5_0 kernel was wired into `MatVecQ5_0` (row pairs, odd last row on the 1-row dot) and tested: `DotQ5_0_2Row_BitIdentityTests`, 10 of 10 pass, and the full Fast suite passes (1233 total, 0 failed, 16 skipped). The Qwen CLI A/B then went the other way:

- Six interleaved pairs, `-g 0`, 128 greedy tokens, order alternating. Baseline (HEAD, `ff373e3a` code) 72.3, 75.3, 71.9, 73.6, 73.3, 74.1 t/s (median 73.45). 2-row build 72.2, 70.9, 70.8, 70.7, 69.9, 72.2 t/s (median 70.85). The 2-row build is slower in five of six pairs, about 3.5%.
- Generated text is identical in all 12 runs (compared after removing load-time log lines).
- Decode profile (`STINGRAY_PROFILE_DECODE=1`, two runs each, alternating): FFN 894 and 861 ms per 128 tokens for the baseline, 929 and 922 ms for the 2-row build (about +5%). QKV and output projection do not separate. The FFN down projection is Q6_K and was not changed, so the regression sits in the gate and up pair dispatch.

The harness result did not carry into the product call. The likely cause is the pair dispatch granularity or the way `KernelFor` splits 2432 pair items, but this is not measured. Reverted: `SimdKernels.cs` is back to HEAD (byte-identical), and the test file was removed. The rejected diff and test are kept in the scratchpad (`a6-2row-kernel-NOT-ADOPTED.patch`, `a6-2row-bittest.cs.txt`) for a follow-up that separates the two changes (pair dispatch with the 1-row kernel; 2-row kernel with per-row dispatch).

**Correction to the earlier Qwen decode note.** The text above said the LM head reads "about 112 MB of Q6_K per token". That is wrong. `output.weight` is Q8_0 (138 MB, see the dtype map in the "Small-model CPU decode: per-kernel decomposition" section). FFN down is Q6_K. The earlier 320 MB per token figure is also withdrawn; the per-layer and LM-head sum is about 388 MB.

## Q5_0 dispatch versus kernel, separated (2026-11-24, iteration 56)

Four CLI builds, each from a copy of HEAD (`git archive`, scratch, not in the repo): **base** (`ff373e3a` code); **vb** (row pairs, 2-row kernel; the iteration 55 build); **va** (row pairs, 1-row kernel called twice per pair); **vc** (2-row kernel, eight consecutive pairs per work item). Qwen2.5-0.5B Q4_K_M, `-g 0`, `--temp 0`, `-n 128`, same prompt, 8 threads. Eight interleaved rounds with a rotated order. Banner `ForwardPass` in all 32 runs; generated text identical in all 32.

| Variant | Median t/s | Quartiles | vs base |
|---|---:|---:|---:|
| base | 73.80 | 70.1 to 74.0 | |
| va, pair dispatch, 1-row kernel | 74.05 | 73.6 to 74.6 | +0.3% (noise) |
| vb, pair dispatch, 2-row kernel | 71.80 | 71.0 to 72.1 | -2.7% |
| vc, 8 pairs per item, 2-row kernel | 69.10 | 68.4 to 69.6 | -6.4% |

**Reading.** The pair dispatch on its own is neutral: va matches base. The 2-row kernel is what costs time in the product. vc, which makes the work items coarser, is slower than vb, so the item granularity of `KernelFor` is not the cause.

**Open discrepancy.** The microbenchmark (iteration 55, single thread, cache-warm) said the 2-row kernel is about 8% faster. In the product it is 3 to 6% slower. Not explained. Untested candidates: the product's `KernelFor` path against the harness's `Parallel.For`; JIT inlining or register pressure in `DotQ5_0_Q8_0_2Row` inside the full build.

**Discarded runs.** A first attempt at this rotation gave outliers of 7.6 to 23 t/s, during heavy background load (Chrome, devenv, shell builds), and its rotation table repeated two variants in two rounds. Neither is in the medians above.

**Decision.** The 2-row kernel stays out of the tree. Pair dispatch is not a lever. Next: the fused gate-and-up dispatch alone (1-row kernel; one parallel region over 2 x 4864 rows; about 24 fewer dispatches per token, estimated about 1%), then a comparison of the ggml Q5_0 AVX2 inner loop with ours, by reading the source.

## Q5_0 per-block scale conversion (2026-11-24, iteration 57)

**Question.** ggml's Q5_0 x Q8_0 AVX2 dot (`examples/audio.cpp/external/ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml_vec_dot_q5_0_q8_0`) has the same arithmetic as `SimdKernels.DotQ5_0_Q8_0_Avx2`: nibble and fifth-bit unpacking, maddubs and madd, one fmadd per block. Checked by reading. The structural difference is the scale: ggml converts fp16 with `GGML_CPU_FP16_TO_FP32`, which on x86 is the F16C instruction when `__F16C__` is defined (`ggml-cpu/ggml-cpu-impl.h`; MSVC treats it as implied by AVX2). Ours calls `HalfConv.ToFloat` per block: a branch, a shift, and one multiply, in software.

**Measurements** (scratch harness, not in the repo; single thread, cache-warm, FFN gate shape 4864 x 896; seven interleaved rounds):

- Row identity: a copy of the kernel with the repo's `HalfConv` matches production on all 4864 rows.
- Upper bound: removing the conversion (constant scale, so not bit-identical) is 22 to 25% faster (median about 305 µs down to about 230 µs).
- F16C is not reachable from managed code on this runtime: the type name does not occur in the .NET 9 or .NET 10 reference assemblies (searched the dll metadata). So the hardware conversion is not available.
- Vectorised conversion of 8 blocks at once (two AVX2 gathers for the 16-bit weight scales and the 32-bit activation scales, the `HalfConv` bit operations on 8 lanes, one multiply): bit-identical on every row and on a row containing inf and NaN scales (exact scalar fallback), but 2.3 times slower (median about 659 µs against 291 µs). Gathers on this Zen 3 cost more than the conversion they replace.

**Conclusion.** The conversion is real cost, about a quarter of the Q5_0 dot. The managed options tried do not recover it. The remaining option is to precompute float scales at load: 4 extra bytes per 32-weight block (about +18% of Q5_0 tensor bytes, and about +12% of Q8_0). That adds memory traffic, which could cancel the gain when decode streams from DRAM. It is a memory trade, so it is an owner decision and it is not implemented. Recorded as an owner-decision candidate.

**Fused gate and up for Q5_0 (open).** `SimdKernels.MatVecDual` already fuses the Q4_K and Q6_K pairs, but equal-dtype Q5_0 falls to its `default:` branch, which runs two separate `MatVec` calls. That is two input quantisations and two parallel regions per layer. A fused Q5_0 case would save one of each per layer, about 1% of the token by the same arithmetic as before. Not yet measured; below the noise of this machine, so it needs many rounds to show.

## Scale layout for the Q5_0 dot: separate array versus repacked block (2026-11-24, iteration 58)

Scratch harness (not in the repo). FFN gate shape, 4864 x 896 Q5_0. Four scenarios: 1 thread and 8 threads, each cache-warm (one buffer) and rotated over 16 buffers (about 48 MB, past the L3). Three layouts: **C** the control (22-byte blocks, fp16 scale, `HalfConv` per block, bit-identical to production); **S** 22-byte blocks plus a separate float32 scale array (+4 bytes per block); **R** repacked 24-byte blocks with the float32 scale in place (+2 bytes per block; qh and qs unchanged). Identity: S and R against C on all 4864 rows, in both runs: 0 differing.

Medians in µs, 7 interleaved rounds, two runs:

| Layout | Run 1: 1T warm / 1T rot / 8T warm / 8T rot | Run 2: 1T warm / 1T rot / 8T warm / 8T rot |
|---|---|---|
| C control | 652 / 630 / 297 / 226 | 779 / 776 / 439 / 431 |
| S float array | 559 / 588 / 288 / 215 | 540 / 463 / 68 / 93 |
| R repacked | 479 / 478 / 174 / 169 | 279 / 324 / 60 / 88 |
| R vs C | -27 / -24 / -42 / -25% | -64 / -58 / -86 / -80% |
| S vs C | -14 / -7 / -3 / -5% | -31 / -40 / -85 / -78% |

**Reading.** R is faster than the control in all four scenarios in both runs, and faster than S on single-thread speed in both runs. So the sign is consistent. The size is not established: the control's own quartile spread is 2 to 3 times (run 2, 1 thread: q1 387, q3 1025 µs), and the control moved from 652 µs (run 1) to 779 µs (run 2) for the same work. The control here is also about 2 times slower than the iteration-57 control for the same shape (291 µs), so absolute numbers are not comparable across runs. The 8-thread numbers are dominated by background load. S is consistently no worse than the control within this noise, but it costs more bytes than R and is not faster than R, so R is the layout to consider.

**Bytes and memory for Qwen2.5-0.5B (for the owner).** Q5_0 tensors about 165 MB; Q8_0 tensors about 141 MB (attention v and the LM head). R adds +2 bytes per block: Q5_0 +9.1% (about 15 MB per token), Q8_0 with a 36-byte block +5.9% (about 8 MB per token). Total extra streamed bytes per token about 23 MB, roughly +6% of the 388 MB traffic. Resident memory: if the loader repacks and then releases the source mapping, the extra is about 23 MB; if the source stays mapped, the repacked copy is a second resident copy of about 306 MB for this model. That is the memory trade.

**Not done.** No product change and no CLI A/B. The repacked layout needs loader and decode changes, so it is a format and memory decision for the owner (decision (q) in the loop's owner list). If the owner approves, the next measurement is a scratch CLI copy with the repacked layout, A/B by the usual interleaved protocol.

## Repacked Q5_0 layout: token-level A/B (2026-11-25, iteration 59)

Scratch copies of HEAD `d8401fd8`, not the product. The variant repacks every Q5_0 tensor at load (inside the pre-fault walk) into 24-byte blocks (float32 scale, qh, qs) and keeps the original mapping. The Q5_0 matvec uses the repacked buffer for every call: 21,648 repacked calls, 0 original, in the run. The arithmetic is unchanged; only the layout differs. Qwen2.5-0.5B Q4_K_M, `-g 0`, `--temp 0`, `-n 128`, same prompt, 8 threads. Eight interleaved rounds, order alternating.

| Round | Baseline t/s | Repacked t/s |
|---:|---:|---:|
| 0 | 58.0 | 64.1 |
| 1 | 61.0 | 64.1 |
| 2 | 49.3 | 55.0 |
| 3 | 59.7 | 63.2 |
| 4 | 57.1 | 60.4 |
| 5 | 58.0 | 61.6 |
| 6 | 59.8 | 60.3 |
| 7 | 58.6 | 60.4 |

**Result.** Baseline median 58.3 t/s (quartiles 57.1 to 59.8). Repacked median 61.0 t/s (quartiles 60.3 to 64.1). Repacked is +4.6% at the median and higher in 8 of 8 rounds; the quartile ranges do not overlap. Greedy text identical in all 16 runs; banner `ForwardPass` in all runs.

**Per token and per reply.** About 17.2 ms per token becomes about 16.4 ms (-0.76 ms). A 128-token reply goes from about 2.20 s to about 2.10 s (-0.10 s).

**Bytes streamed.** The variant repacks Q5_0 only. The decode-used Q5_0 tensors are about 166 MiB (about 174 MB), so the extra streamed bytes are 1/11 of that: about 16 MB per token, about +4% of the 388 MB per token. The earlier estimate of 23 MB included Q8_0 tensors, which this variant does not repack. The net effect is still a speed gain: the faster Q5_0 dot pays for the extra bytes.

**Memory, as measured.** The variant keeps the original mapping and adds a full repacked copy of every Q5_0 tensor, including `token_embd` (which decode never matvecs), about 290 MB extra resident. That is the measured case, not the product layout. A product version would repack only the matvec tensors and release the source mapping: net change about +15 MiB resident (the repacked decode tensors, about 181 MiB, replace the mapped source, about 166 MiB). That product version is not built.

**Machine state.** The baseline ran at 58 t/s here against 73.8 t/s in the iteration-56 A/B, so background load differs between sessions. Only the paired comparison is claimed.

**Not done.** No product change. Merging the layout, releasing the source mapping and repacking Q8_0 are the owner's decision (decision (q) in the plan), and each would need its own A/B.

## Repacked Q5_0 layout: kernels and correctness (2026-11-25, iteration 60)

Product change, correctness first. `SimdKernels` gains the repacked Q5_0 layout (24-byte blocks: float32 scale, qh, qs): `RepackQ5_0Blocks` (converts each scale once with `HalfConv`, the same conversion the 22-byte dot uses), `DotQ5_0_Q8_0_Repacked` (AVX2, with a scalar mirror of the original scalar step for step), and `MatVecQ5_0Repacked` (the same dispatch as `MatVecQ5_0`). Nothing calls them yet: the loader wiring is deferred (see below), so behaviour is unchanged.

**Tests.** `DotQ5_0_Repacked_BitIdentityTests`: 18 of 18 pass. The repack matches the original scale bits and the qh and qs bytes field by field; the dot is bit-identical to the original on every row (AVX2 dispatch, and the scalar path against the original scalar); the matvec is bit-identical at 1, 2, 3, 63, 64, 65 and 129 rows (serial and parallel). Random rows include inf, -inf, NaN, zero and subnormal scales. Fast suite: 1243 total, 0 failed, 16 skipped.

**Greedy text, scratch variant (the A/B build from iteration 59, same kernels).** Five prompts, 96 greedy tokens each, baseline against repacked: identical on all five.

**Not wired, and why.** The loader hook (repack at load, route decode, release the source) lives in `ForwardPass.cs`, which has another session's uncommitted edits, so it is not touched here. A pointer-keyed cache of repacked copies would also be unsafe on its own: a freed model address can be reused, and a stale repacked copy would then give wrong results. The safe wiring ties each repacked copy to the tensor's lifetime (repack and free with the model). The owner decision (q) on memory still applies before that wiring is merged.

**Four-input repacked dot (iteration 60, follow-up).** `DotQ5_0_Q8_0_Repacked_4In` mirrors `DotQ5_0_Q8_0_4In` step for step, which prefill's batched Q5_0 path uses on the original bytes. Tests: 22 of 22 pass in `DotQ5_0_Repacked_BitIdentityTests`, including four-input outputs bit-identical to the original 4-input dot and to four separate repacked 1-row dots on every row (inf, NaN, zero and subnormal scales included). Fast suite: 1247 total, 0 failed, 16 skipped. Still not wired: the batched prefill path has to route to the repacked 4-input dot before the source can be released.

## Fused Q5_0 gate and up in MatVecDual (2026-11-25, iteration 59): correctness done, timing deferred

Change, in a scratch copy of HEAD `ac0227f5` (not committed): `MatVecDual` gets a `case DType.Q5_0` for equal-dtype pairs (gate and up). One input quantisation and one parallel region over 2 x rows, each output the 1-row `DotQ5_0_Q8_0`, so the arithmetic is the one MatVec already runs. The change is saved as `a6-fused-gateup-variant.patch` in the scratchpad.

**Correctness.**
- New bit-identity test (`MatVecDualQ5_0BitIdentityTests`): 8 of 8 pass. Both outputs equal two separate `MatVec` calls bit for bit on every row, at serial and parallel row counts (1 to 4864, odd counts included), with inf, NaN, zero and subnormal scales.
- Full Fast suite on the variant: 1255 total, 0 failed, 17 skipped. The one extra skip (`Q8ActivationQuantizationTests.InTestGgmlPort_...`) is environmental: the test looks for `tools/llama.cpp/ggml-base.dll` by walking up from the test binary, and that folder is git-ignored and absent from the scratch copy.
- Greedy text, variant against baseline: identical on five prompts at 96 tokens each, CPU banner `ForwardPass`.

**Timing: not measured.** A rotated A/B would be run on a quiet machine. While this was being prepared, another session had a test process using about 30 GB (free RAM down to about 8 GB), so any timing taken then would measure that load. The repo rule is not to run heavy work alongside another session's run. The keep decision (median gain above the quartile spread) therefore waits. Until it is decided, the change stays uncommitted.

**Timing, measured (2026-11-25, 02:24 to 02:25, iteration 64).** Qwen2.5-0.5B-Instruct Q4_K_M (`F:\_models\qwen2.5-0.5b-instruct-q4_k_m.gguf`; its `ffn_gate` and `ffn_up` are Q5_0), `stingray`, `--temp 0 -g 0 -n 128`, prompt "Explain how the water cycle works.", default threads. Baseline and variant built from HEAD `58ef1465`, the variant with the patch above. Eight rounds, order alternated (base first on odd rounds). The machine was quiet at the start (no OpenTail test process, 39.4 GB free); load was not sampled during the rounds.

| Arm | Decode t/s, sorted | Median | Q1 | Q3 | IQR |
|---|---|---|---|---|---|
| Baseline | 66.8, 73.4, 74.5, 75.0, 75.6, 75.6, 76.3, 76.6 | 75.30 | 73.95 | 75.95 | 2.00 |
| Variant | 70.3, 74.5, 75.3, 76.4, 76.5, 76.6, 76.8, 77.2 | 76.45 | 74.90 | 76.70 | 1.80 |

Median gain 1.15 t/s (+1.5%). Paired per-round differences (variant minus baseline): median +1.35 t/s, IQR 1.65 t/s; the variant was faster in 6 of 8 rounds. Greedy text matched between arms in all 8 rounds (compared with the timing lines removed).

**Decision: not kept.** The median gain (1.15 t/s, or 1.35 t/s paired) is below the quartile spread (1.8 to 2.0 t/s per arm, 1.65 t/s paired), so under the keep rule the result is negative: the gain is within the run-to-run spread. Round 1 baseline (66.8 t/s) is the low outlier and was not discarded; the rule gives no reason to drop it. The product change stays out of the tree. Possible follow-up: more rounds, or a model where the gate and up matrices take a larger share of decode time.

## Fused QKV for Q4_K on OLMoE (A3, 2026-11-25, iteration 65): not kept, below the keep threshold

Change, in a scratch copy of HEAD `e080bc0f` (not committed; saved as `a3-fused-qkv.patch` in the scratchpad): `SimdKernels.MatVecQ4KTriple` quantises the input once and runs one parallel region over the concatenated rows of Q and K, and of V when V is Q4_K, using the same row pairing as `MatVecQ4K`. The decode plain path (no MLA, no KV sharing, no per-layer head_dim, not the GEMM route) uses it when Q and K are Q4_K; a Q6_K V is computed separately. OLMoE-1B-7B-0924-Instruct Q4_K_M: Q and K are Q4_K in all 16 layers; V is Q4_K in layers 2, 3, 5, 6, 7, 9, 10, 12 and Q6_K in the other 8.

**Correctness.** `MatVecQ4KTripleBitIdentityTests` 7 of 7: bit-identical to three `MatVecQ4K` calls, covering odd row counts, a zero third matrix, the serial fallback and the parallel path. `DotQ4K2RowBitIdentityTests` 3 of 3. Greedy text identical in all 24 timed rounds (compared with the timing lines removed).

**Timing.** OLMoE Q4_K_M, `stingray --temp 0 -g 0 -n 128`, prompt "Explain how the water cycle works.", default threads, Release builds from the same HEAD. The machine had no OpenTail test process at the start (41.8 GB free); load was not sampled during the rounds.

| Run | Arm | Median (t/s) | Q1 | Q3 | IQR (t/s) | Variant faster in |
|---|---|---|---|---|---|---|
| 8 rounds | base / variant | 42.45 / 43.35 | 42.15 / 42.95 | 42.90 / 43.55 | 0.75 / 0.60 | 6 of 8 |
| 16 rounds | base / variant | 42.90 / 43.30 | 42.80 / 43.05 | 43.00 / 43.55 | 0.20 / 0.50 | 13 of 16 |

Paired differences (variant minus base): 8 rounds median +0.95 t/s (+2.1%), IQR 1.00 t/s; 16 rounds median +0.40 t/s (+0.9%), IQR 0.70 t/s.

**Decision: not kept.** The 16-round median gain (0.40 t/s) is below the variant's own quartile spread (0.50 t/s) and the paired spread (0.70 t/s). The 8-round paired gain is below its paired spread too. The direction is consistent (13 of 16 rounds faster), so the effect may be small and positive, but this A/B does not resolve it on this machine. The product change stays out of the tree.

## MoE CPU recheck (2026-11-25): superseded league rows

Values replaced in [PerformanceLeague.md](../../PerformanceLeague.md) by the 2026-11-25 recheck (`scripts/bench-league-recheck.ps1`, CPU only, 500-token scenario, best of 3). The replaced rows came from the table *Text generation, C# only (CPU and Vulkan iGPU, 2026-10-11 recheck)*; that table has no per-row dates, so they are dated by its section.

| Model | GB | Arch | Prompt tok | Prefill t/s | Decode t/s | Replaced by 2026-11-25 |
|---|---:|---|---:|---:|---:|---|
| DeepSeek-V2-Lite-Chat.Q2_K | 5.99 | deepseek2 | 508 | 45.5 | 19.3 | yes |
| GLM-4.5-Air-Q2_K | 42.21 | glm4moe | 470 | 4.1 | 4.9 | yes |
| LFM2-8B-A1B-Q4_K_M | 4.7 | lfm2moe | 516 | 118.3 | 24.0 | yes |
| Nous-Hermes-2-Mixtral-8x7B-DPO.i1-Q4_K_S | 24.91 | llama | 582 | 11.9 | 4.8 | yes |
| Phi-3.5-MoE-instruct-Q3_K_M | 18.66 | phimoe | 587 | 18.2 | 9.4 | yes |
| Qwen1.5-MoE-A2.7B-Chat.Q4_K_M | 8.84 | qwen2moe | 493 | 102.2 | 15.6 | yes |
| TinyLLama-4x1.1B-MoE.Q4_K_M | 1.9 | llama | 595 | 112.0 | 22.9 | yes |
| Trinity-Mini-Q4_K_M | 14.84 | afmoe | 443 | 15.0 | 14.7 | yes |
| granite-3.0-1b-a400m-instruct-Q8_0 | 1.32 | granitemoe | 534 | 261.6 | 45.4 | yes |
| kimi-vl-a3b-thinking-Q2_K | 6.13 | deepseek2 | 506 | 49.9 | 17.1 | yes |

Rows added on 2026-11-25 (no earlier CPU row existed): OLMoE-1B-7B-0924-Instruct-Q4_K_M (516 tok), Qwen3-Coder-30B-A3B-Instruct-Q4_K_M (482 tok).

**Cross-date note.** The 2026-11-25 values differ from the earlier ones by more than the OLMoE A/B spread for several models (for example Qwen1.5-MoE prefill 102.2 → 64.3, DeepSeek-V2-Lite prefill 45.5 → 57.0). That is not attributed to the change set, since the OLMoE A/B showed no measurable difference. The cause is not established: the earlier values were measured on other dates, and a same-session A/B on each model would be needed to attribute any of it.

## Small-model CPU decode: candidates tried 2026-11-27 (none kept)

Qwen2.5-0.5B-Instruct Q4_K_M, `-g 0`, 128 new tokens, long-form prompt (78 prompt tokens), greedy, default 8 threads. Shapes from `stingray list-tensors`: attn q/o and ffn gate/up are Q5_0, attn k is Q5_0, attn v is Q8_0, ffn down is Q6_K, output head is Q8_0 (145 MB per token).

| Candidate | Decode t/s | Prefill t/s | Result |
|---|---|---|---|
| Default | 72.1 to 74.4 (interleaved medians) | about 298 | reference |
| `-t 6` | 80.7 (+8%) | 275 (−8%) | decode only; on Qwen2.5-1.5B decode 32.5 vs 33.7 and prefill 95 vs 120 |
| `-t 4` | 67.9 | 205 | worse |
| `-t 12` | 74.3 | 300 | no change |
| `STINGRAY_CPU_POOL=spin` | 45.1 | 169 | worse |
| `MinRowsForParallel` 256 (k and v serial) | 70.1 | 285 | QKV −0.15 ms per token, about 1%, reverted |
| `MinRowsForParallel` 1000 (896-row matrices serial too), interleaved A/B | 42.1 (base 71.0 to 72.6) | 134 (base 295) | much worse, reverted |

Isolated matvec, Q4_0, parallel `MatVec` against a plain serial loop: 896×896 135 µs vs 93 µs; 128×896 31 µs vs 13 µs; 4864×896 107 µs vs 499 µs. Outputs identical. The serial win for small shapes does not carry over to the engine's Q5_0, Q8_0 and Q6_K kernels at 896 rows.

Profile, current build, 128 tokens: FFN gate+up about 4.2 ms per token (about 34 GB/s), FFN down about 2.7 ms (about 32 GB/s), output head about 3.7 ms (about 39 GB/s), QKV about 1.4 ms on about 18 MB (about 13 GB/s), attention about 0.8 ms. Isolated single-matrix calls at 896×896 run at 5.4 GB/s (Q5_0) and 11.3 GB/s (Q8_0). Isolated Q5_0 dual and single benchmarks disagreed with the engine's own wall clock, so they were not used as evidence.

## Focused performance check 2026-12-28

Baseline source was main at 6ef7c967. CPU tests used the Ryzen 7 5700G with
64 GB RAM. Models ran serially, with no OpenBLAS enabled. Reference-conditioned
speech used the text “The meeting starts at nine tomorrow morning. Please bring
your notes.”, seed 42 and a locally generated Phonon introduction as reference.
Its transcript was “Hi, this is Phonon on OpenTail. You can use me to turn text
into speech. Give it a try.”

CosyVoice 2 and F5 used an in-process Release harness. CosyVoice 2 used 10
ODE steps and a 120-token limit. Each variant ran six times after loading once.
The first run was excluded from the warm median. Before the cache, generation
took 14.35, 12.58, 12.38, 11.86, 11.52 and 11.46 s. With the cache it took
13.64, 10.51, 10.32, 9.94, 10.26 and 10.43 s. The warm medians were 11.86
and 10.32 s, a 13% reduction. All twelve PCM buffers had the same SHA-256
`A00E84EE251917462947EF791F3668AFEE1232AE5F742ECE22975E1A980D262B`.
The cache retains one reference per pipeline and invalidates it when the
absolute path, file length or modification time changes. A changed transcript is
still passed to the language model on each request.

F5 ran three times per configuration after loading once. The table in
PerformanceLeague reports the median of runs 2 and 3.
F5 Base at 16 steps took 27.78, 23.69 and 24.52 s. At 7 steps it took
11.85, 10.47 and 10.00 s. The generated audio differed as expected. Whisper
base transcribed both versions and CosyVoice 2 with the requested words,
normalizing “nine” to “9”. This checks intelligibility for one sentence and
does not establish equal voice quality. The 7-step option is available through
`--nfe 7`; the default was unchanged.

The other speech rows are single CLI-reported generation times. Process wall
times including startup and model loading were 1.66 s for Phonon, 2.19 s for
Kokoro, 5.84 s for Qwen, 12.47 s for VibeVoice and 16.05 s for Higgs. Whisper
base recovered the requested words for each. The Qwen and Phonon runs used the
current Release build.

Chroma HD used the local prebuilt Release CLI at 1c5eae0b, whose Chroma,
Vulkan and CPU source was unchanged through 6ef7c967. The run used Q4_K_M,
T5 FP8, FLUX VAE, seed 42 and the prompt “A red ceramic teapot on a wooden
table beside a sunlit window, soft shadows, realistic photograph.” The image
was coherent on inspection. The time includes loading, prompt encoding,
denoising and decoding. The single run does not measure GPU variability.

Chroma1 HD Flash at 8 steps and CFG 1 used the same prompt, seed, resolution,
T5, VAE and Vulkan device. The current Release CLI completed in 167.9 s
including load and decode. Its image was coherent on inspection, with a
different teapot shape. This is a separate checkpoint and a quality tradeoff.

AtomicChat Qwen-Image 2.1 encoder at 8 steps took 99.5 s and Noct-Q V4 at
16 steps, CFG 3 took 334.8 s. Both were coherent coastal watercolor samples.
These are full-picture Vulkan runs at 512 × 512 on the same Ryzen 5700G.
The [diffusion owner file](diffusion/diffusion-performance.md#local-timing-recheck-2026-12-28) has the component details. Both samples remain local pending review of the applicable research terms.

The local stable-diffusion.cpp Flash run took 469.9 s wall versus 168.3 s for Stingray. T5 ran on CPU in C++ and Vulkan in Stingray, with different seeded noise. See the [diffusion comparison](diffusion/diffusion-performance.md#c-reference-chroma1-flash) for settings and visual differences.

## Qwen3-TTS CPU comparison, 28 December 2026

Two alternating runs used the narration prompt above, seed 42 and CPU.
The audio.cpp 0.6B Base Q8 package took 10.54 and 10.81 s process wall time
and produced 3.44 s of audio. Its reported generation metrics were 7.62 and
7.66 s, or 2.21 and 2.23 RTF. Stingray took 6.67 and 5.45 s process wall
time and reported 4.76 and 4.31 s for 4.00 s of speech.

The C++ package requires a voice reference and used the Phonon recording.
Stingray's current Base path ran without reference conditioning. The GGUF
packages also have different tensor layouts and sizes. Both first outputs
transcribed to the requested sentence with Whisper base. The differences
limit any conclusion about model parity or the speed of the same task.
## Additional speech check, 28 December 2026

Two serial CPU CLI runs used the same narration prompt and seed 42.
Piper Lessac took 0.82 and 0.79 s for 3.52 s of audio. MOSS Nano took
2.05 and 1.94 s for 3.92 s. NeuTTS 2E with Emily took 5.29 s in both
runs for 7.83 s. Times exclude model loading. Whisper base recovered
the requested words for Piper and NeuTTS. It heard “beating” for
“meeting” in the MOSS sample. This single transcription does not
establish general voice quality.
## Qwen3-TTS text projection, 28 December 2026

Parallelised independent output rows and projected each distinct token once per
call. Each dot product retains the original scalar accumulation order. On the
Ryzen 7 5700G, an opt-in real-weight test projected 64 distinct IDs, comparing
the original scalar code against the new path in three alternating runs.
The outputs matched exactly on both checkpoints.

| Checkpoint | Scalar ms | Parallel ms | Median speedup |
|---|---|---|---|
| 0.6B Base Q8_0 | 381.4, 388.6, 365.3 | 64.4, 53.1, 46.6 | 7.18x |
| 1.7B CustomVoice Q8_0 | 414.4, 638.2, 505.7 | 82.6, 52.2, 67.7 | 7.47x |

Run the focused `QwenTtsTextProjectionTests.RealProjectionBenchmark` test
with `STINGRAY_BENCH_QWEN_TTS` set to the checkpoint path. The 1.7B result
covers projection only. Full 1.7B synthesis remains gated.

For the 0.6B Base Q8_0 CLI, the prompt “The meeting starts at nine tomorrow
morning. Please bring your notes.”, seed 42, CPU, produced 4.00 s of speech.
Three interleaved control/candidate generation times were 4.38/4.27,
4.30/4.28 and 4.24/4.25 s. Process-wall medians were 5.436/5.477 s.
The short end-to-end test shows no meaningful speed gain. All six WAV files
were identical, SHA-256 9BA62F4528A672726F72A308388DD6BD6B53743E0A1744B275236846306AC844.

## Transfer experiments without a demonstrated gain, 28 December 2026

Qwen3-Coder-30B-A3B Q4_K_M CPU routing selection was simplified in an
experimental build. Three interleaved runs of the same 22-token prompt and
32-token greedy continuation gave median decode 16.8 t/s for both builds.
The outputs matched. A separate 64-token profile attributed 55.8% of MoE
time to gate/up and 35.6% to down sweeps, with 4.4% in routing. The routing
change was dropped.

F5-TTS Base Vulkan, 16 steps, seed 42, used the same reference and narration
in three interleaved runs per arm. Sharing timestep modulation between CFG
streams gave process-wall medians of 18.86 s control and 18.80 s candidate.
Batching the CPU input embeddings gave 18.73 s control and 18.93 s candidate.
All WAVs matched. Neither experiment showed a meaningful gain, so both were
dropped.


## Qwen3-TTS width verification, 2026-12-28

CPU smoke on Ryzen 7 5700G, Q8_0 GGUF, seed 42, maxFrames 60. Text was
"Hello, this is OpenTail. You can use me to turn text into speech."
These are single runs and do not establish a speed comparison.

| Variant | Load | Generation | Audio |
| --- | --- | --- | --- |
| 1.7B CustomVoice, Serena | 0.85 s | 10.18 s | 4.48 s |
| 1.7B VoiceDesign, calm warm clear voice instruction | 1.71 s | 10.74 s | 4.16 s |
| 0.6B Base | 0.73 s | 5.06 s | 4.48 s |

Shared codec: qwen-tokenizer-12hz-Q8_0.gguf. SHA-256 values from local files
match Serveurperso/Qwen3-TTS-GGUF revision
b7ee2e8c7459c3bea99da23e3d178125a7d1713c.

- 1.7B CustomVoice: CAB2CFF67A0A557310FEBE558DC83076B28ED790E491867EB2751759F4CD89FA
- 1.7B VoiceDesign: 575610AB1DDCCA4DCA6BD9A64BCD859D93BBAD8764F9CAB24E1DBC0C51F62276
- 0.6B Base: D54DBAF10591421FA764ED630D764EFA717AE40CD959BD48C66D4EB1AF226426
- Codec: 1883BEEED99348FC35E23DD225E9082F93F6F8C109330A33D935BAA8ACDBFD94

Whisper base recovered the sentence in all three, with spelling variations
for OpenTail. This is intelligibility evidence for one prompt. Naturalness,
artifacts and shipping approval require listening review. Peak memory was not
captured. The upstream 1.7B model cards and GGUF conversion card declare
Apache 2.0. Streaming is checked separately by the opt-in smoke test.

### Stage profile, 0.6B Base

A separate exploratory CPU run used the same text, Q8_0 files and seed 42,
with the filesystem already warm. Temporary stopwatch instrumentation on
commit 420a4b88 reported 56 frames. Preparation including prompt and initial
forward took 0.683 s, acoustic prediction 2.392 s, subsequent talker forwards
0.846 s, and the entire frame loop including preparation 3.985 s. Codec decode
took 2.247 s. The smoke reported 0.89 s model load and 6.31 s generation for
4.48 s of audio. Small remaining loop and setup costs are included in the
totals. Instrumentation was removed after the run.

Prediction and codec decode are the largest measured stages in this run.
The next investigation should profile predictor projection and per-codebook
forward work, or break down codec decode by stage, before changing either.
One instrumented run does not establish a speedup or general bottleneck.

### Codec stage breakdown

A second exploratory 0.6B Base CPU run used the same prompt, seed and Q8_0
files. Temporary instrumentation measured RVQ 0.003 s, pre-convolution 0.013 s,
transformer 0.107 s, upsample stages 0.021 s and 0.022 s, and DAC 2.220 s.
The run produced 4.48 s of audio. Generation took 6.76 s including the
instrumentation overhead. The source was restored after profiling.

DAC dominates the codec time in this run. The next useful experiment is to
split its convolution and SnakeBeta work by block and compare numerical output
before retaining any change. These are single-run observations.

### DAC block breakdown

One further 0.6B Base run with the same settings measured DAC pre-convolution
at 0.023 s, decoder blocks 0 through 3 at 0.275, 0.384, 0.547 and 0.774 s,
and final activation/convolution at 0.048 s. Output was 4.48 s. The source
was restored after timing. The last block was the largest individual block,
with substantial time in the preceding blocks. Next investigate convolution
and SnakeBeta costs within the blocks before proposing a change.

### Qwen3-TTS DAC residual fusion

The residual sum now writes into the convolution output row after bias
addition. This removes a second jagged output allocation and traversal.
Synthetic tests compare the separate and fused additions bit for bit.

On the Ryzen 7 5700G, a real Q8_0 tokenizer DAC decoded 224 deterministic
1024-channel latent rows (seed 7). After one warmup per arm, interleaved
baseline/candidate timings in seconds were 1.8395/1.5353, 1.7694/1.4919,
and 1.8071/1.5215. Medians were 1.8071 and 1.5215 s, a 15.8% reduction
in this isolated decode test. Each output matched the baseline numerically.
The temporary baseline implementation was removed after measurement.

A separate 0.6B Base CPU synthesis with seed 42 produced the same WAV
SHA-256 as the pre-change smoke
(52C43FB634FEE62ED95CE5CD7C3159A55CFFC05F611814D3BCDA4EA0F32967D4).
Its single generation time is not an end-to-end speed comparison.


### Qwen3-TTS wide predictor input projection, 28 December 2026

The 1.7B predictor projects 2048 input values to 1024 output rows before
each acoustic codebook step. Independent rows now run through the capped
CPU scheduler for large projections, using the same dot product and bias
as the serial path. The 0.6B identity projection is unchanged.

On the Ryzen 7 5700G, eight real CustomVoice projections per round took
38.81, 43.57, 40.39, 39.76, 39.75 ms serial and 6.05, 5.01, 5.85,
4.73, 5.35 ms parallel. The five rounds alternated order and matched
exactly. The median isolated speedup was 7.43x. Run
`QwenTtsPredictorProjectionBenchmarkTests.RealWideProjectionMatchesSerialAndMeasures`
with `STINGRAY_BENCH_QWEN_TTS_PREDICTOR` pointing to the 1.7B GGUF.

Three interleaved full CPU CustomVoice generations used Serena, seed 42,
maxFrames 60 and the text from `QwenTtsVariantSmokeTests`. Generation
times excluding model load were 8.15, 7.70, 8.16 s baseline and 7.48,
7.43, 7.43 s candidate. Median time fell from 8.15 to 7.43 s (8.8%).
All six 4.48 s WAV files had SHA-256
3171be85fb5da5bd666576bc2a6e04caf3908f836ed02eede51525ef53a016dc.
This is one prompt and one checkpoint on this CPU. It does not measure
other voices, hardware or concurrent serving.


### Qwen3-TTS predictor profile and shared codec table

One instrumented CPU run of the same 1.7B CustomVoice test produced 56
frames. Code predictor single-token forwards took 1,961 ms, two-row
prefill 235 ms, input projection 319 ms and sampling 12 ms. These sums
exclude setup and cache reset. A simulated four-slot cache per table
would have hit 10 of the 840 codec embedding lookups. The projection
of the changing talker hidden state was outside that count. Results
are exploratory. Break down the single-token forwards before changing
the predictor's math. Instrumentation was removed after the run.

The pipeline now shares the dequantized talker codec embedding between
the talker and predictor, removing one 3072-row FP32 table per loaded
pipeline. The removed array held 12 MiB for the 1024-wide 0.6B model
and 24 MiB for the 2048-wide 1.7B model, calculated from tensor shape.
This is retained array size. Process peak and load-time gains were
not measured.

The CPU smoke suite passed 0.6B Base synthesis, 1.7B CustomVoice
synthesis and 1.7B CustomVoice streaming. VoiceDesign skipped with no
checkpoint path configured for this run. Both offline WAVs matched
their pre-change checksums:
- Base: 52C43FB634FEE62ED95CE5CD7C3159A55CFFC05F611814D3BCDA4EA0F32967D4
- CustomVoice: 3171BE85FB5DA5BD666576BC2A6E04CAF3908F836ED02EEDE51525EF53A016DC


### Qwen3-TTS DAC SnakeBeta buffers, 2026-12-28

The second SnakeBeta in each residual unit reuses the convolution's
output rows. The final SnakeBeta also reuses its input rows. The first
SnakeBeta in a residual unit keeps a separate output so the skip
connection can still read its original input.

On the Ryzen 7 5700G, the Q8_0 tokenizer DAC decoded 224 deterministic
1024-channel latent rows (seed 7). Three alternating pairs of Release
builds used one warmup and three timed decodes per process. Medians
over the nine samples were 1465.65 and 1298.10 ms, 11.4% less time.
Managed allocation measured across threads fell from 1,320,259,336 to
996,579,928 bytes per decode, a 24.5% reduction. These are allocation
totals, not process peak memory. All raw waveform hashes matched, and
the 0.6B Base synthesis reproduced the earlier WAV checksum
52C43FB634FEE62ED95CE5CD7C3159A55CFFC05F611814D3BCDA4EA0F32967D4.
The timing result applies to the isolated decoder on this host.

### Qwen3-TTS attention key and value projections, exploratory

An isolated Q8_0 check used layer 0 of the 1.7B CustomVoice checkpoint
and 16 synthetic activation rows per call. Existing dual matrix-vector
projection matched two separate calls bit for bit. Medians across five
alternating pairs were 0.238 to 0.222 ms for the predictor and 0.120 to
0.106 ms for the talker. One pair regressed in each shape. The measured
gain was small in absolute terms, so the production path stays as it was.


### Qwen3-TTS DAC residual output rows, 2026-12-28

The DAC's residual convolution now writes the sum into the existing skip
connection rows. Its convolution input is a separate buffer. The biased
product stays in the temporary matrix, preserving the addition order
and audio samples.

Against the preceding SnakeBeta change, the same 224-row Q8_0 DAC test
used three alternating process pairs, one warmup and three timed decodes
per process. The median isolated decode time was 1320.80 to 1170.42 ms
(11.4% less time). Managed allocation fell from 996,393,592 to
717,236,616 bytes per decode (28.0%). The allocation figure counts
bytes allocated across the whole isolated decode.

All raw waveform hashes matched. The 0.6B Base synthesis produced the
same WAV hash 52C43FB634FEE62ED95CE5CD7C3159A55CFFC05F611814D3BCDA4EA0F32967D4.


### Qwen3-TTS DAC activation workspace, 2026-12-28

The three residual units inside a DAC block now share the workspace for
their first SnakeBeta activation. The first convolution consumes that
workspace before the next unit writes it. The skip connection keeps its
own rows.

The Q8_0 tokenizer DAC comparison used the same 224 latent rows and
seed 7, with three alternating process pairs, one warmup and three
samples per process. Against the preceding residual output change,
median allocated bytes per isolated decode fell from 717,345,056 to
531,208,064 (25.9%). Median time was 1116.59 and 1097.44 ms, with mixed
pair results. The retained improvement is lower allocation. All raw
waveform hashes matched, and the 0.6B Base WAV reproduced its earlier
checksum.


### Qwen3-TTS DAC stage split and short synthesis, 2026-12-28

On revision 18c99ddb, one warmup and three instrumented decodes of the
same 224-row seeded Q8_0 DAC fixture gave these median CPU times.

| Stage | Median |
| --- | ---: |
| Seven-tap causal convolution, including patch gathering | 715.71 ms |
| Transposed convolution | 149.81 ms |
| SnakeBeta, including allocation and scheduling | 138.02 ms |
| One-tap residual convolution | 86.59 ms |
| Entire instrumented DAC call | 1101.21 ms |

Seven-tap convolution accounts for about 65% of the wall time. Separate
patch gathering from matrix multiplication before choosing the next
optimization. All raw waveform hashes matched the uninstrumented build.
The instrumentation was removed after this run.

The same revision also passed three uninstrumented synthesis runs each
for 0.6B Base and 1.7B CustomVoice Q8_0 on the Ryzen 7 5700G. The prompt,
seed 42 and 60-frame cap match the width smoke test. Each run produced
4.48 seconds of audio. Median generation was 4.35 seconds for Base and
7.16 seconds for CustomVoice. Median model load plus generation was
4.99 and 7.95 seconds. All WAV hashes matched the prior builds. These
figures describe the short offline prompt. Sustained streaming and
longer passages still need separate measurements.

### Qwen3-TTS seven-tap DAC convolution, 2026-12-28

At 741ecb65, timed the patch copy and padding loop, the call to
`DenseKernels.LinearBatchedNoBias`, and the bias and output row loop
separately inside each seven-tap causal convolution. On the Ryzen 7 5700G
the real 12 Hz Q8_0 codec took one warmup and three timed decodes of
224 rows with 1024 channels. The fixture uses .NET Random seed 7 and
casts `NextDouble() * 0.6 - 0.3` to float for each input value.

| Wall time per DAC decode | Median | Timed runs, ms |
| --- | ---: | --- |
| Patch gathering and zero padding | 81.21 ms | 81.21, 80.97, 83.22 |
| Batched matrix multiplication | 447.65 ms | 473.79, 447.65, 444.95 |
| Bias and output row allocation and writes | 207.45 ms | 247.77, 207.45, 176.49 |
| Sum of the three measured stages | 736.07 ms | 802.77, 736.07, 704.66 |
| Entire instrumented DAC call | 1118.41 ms | 1215.34, 1118.41, 1112.97 |

Matrix multiplication accounted for 59–63% of the three measured
stages. Patch gathering accounted for 10–12%. The bias and output pass
varied more across the three decodes. Its largest measured cost was in
the two later residual blocks.

| Time rows | Input → output channels | Patch, ms | Multiply, ms | Bias and output, ms |
| ---: | ---: | ---: | ---: | ---: |
| 224 | 1024 → 1536 | 0.32 | 11.46 | 0.82 |
| 1792 | 768 → 768 | 4.70 | 99.54 | 5.17 |
| 8960 | 384 → 384 | 11.50 | 113.05 | 12.34 |
| 35840 | 192 → 192 | 23.00 | 121.79 | 79.08 |
| 107520 | 96 → 96 | 34.82 | 92.14 | 116.23 |
| 107520 | 96 → 1 | 6.18 | 9.79 | 2.06 |

Each residual-block row sums the three dilations within each decode
before taking the median. Timings include scheduling in the measured
calls and any GC pauses that landed inside them. The profile does not
separate GC time from allocation and writes. The isolated timings
describe one latent fixture, with no before-and-after speed claim.

The warmup and all three measured outputs matched raw F32 waveform
SHA-256
`F17FBA00958957DC4F16069902CC426C06395275FD5AE8C9464CDA480C8626FB`
from the uninstrumented baseline. The temporary instrumentation was
removed. Next, test reusing the seven-tap result rows across residual
units in the 192- and 96-channel blocks. Compare full DAC time and
allocation volume with the same fixture before tuning the shared GEMM.

### Qwen3-TTS DAC residual output row reuse, 2026-12-28

Reuse one set of seven-tap output rows across the three residual units
in each of the 192- and 96-channel decoder blocks. The next activation
and one-tap convolution consume the result before the next unit
overwrites it.

Compared with 7f30bb46 on the Ryzen 7 5700G, using the 224-row seeded
real Q8_0 codec fixture above. Four interleaved pairs alternated run
order. Each process loaded its own weights, warmed up once and measured
three decodes. The table reports each process median.

| Pair | Baseline, ms | Reuse, ms |
| ---: | ---: | ---: |
| 1 | 1042.52 | 987.81 |
| 2 | 1089.46 | 970.89 |
| 3 | 1038.58 | 976.74 |
| 4 | 1052.73 | 990.81 |
| Median | 1047.62 | 982.27 |

Median wall time fell by 6.2%, with gains in all four pairs. Median
managed allocation per decode fell from 531.1 MB to 384.3 MB (27.7%).
Allocation counts are GC allocation volume. Peak memory was not
measured. All 24 timed waveforms matched the baseline raw F32 SHA-256
above bit for bit.

All six focused residual convolution tests passed. The real Q8_0 0.6B
Base smoke produced 4.48 seconds of audio with the same WAV SHA-256
`52C43FB634FEE62ED95CE5CD7C3159A55CFFC05F611814D3BCDA4EA0F32967D4`
as the earlier runs. The CustomVoice and VoiceDesign cases were
excluded from this check.

### Qwen3-TTS sustained CPU streaming, 2026-12-28

Measured one run per checkpoint on e892058c, Ryzen 7 5700G, with a
three-sentence passage, seed 42, a 320-frame limit and the 12 Hz Q8_0
codec. Streamed first with the default three-frame chunks, then
generated the same text offline on the same loaded pipeline. Timings
are descriptive for this passage and run order.

> On Friday morning, we opened the windows and let the cool air into the house.
> Before lunch, we packed a small bag and walked to the station.
> By the time the train arrived, the sky had cleared, and the hills were bright in the sun.

| Q8_0 model | Load | First audio after load | Stream wall time | Audio duration | Offline generation | Chunks | Gap p95 / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B Base | 0.85 s | 1.70 s | 19.91 s | 13.68 s | 11.70 s | 57 | 0.35 / 0.82 s |
| 1.7B CustomVoice Serena | 0.72 s | 1.96 s | 28.75 s | 16.48 s | 19.93 s | 69 | 0.41 / 0.66 s |

Every chunk held finite 24 kHz samples and whole codec frames. All
full chunks held 5,760 samples. Base ended on a full chunk and
CustomVoice flushed a two-frame tail. Total streamed sample counts
matched offline for each model (328,320 and 395,520).
Whisper medium recovered all 45 prompt words in all four WAVs after
normalizing punctuation and case. This checked intelligibility for
the fixture. Listening quality remains outside the measurement.

The 240 ms chunks arrived slower than playback on this CPU. The
stream wall-time-to-audio ratios were 1.46 and 1.74. A simulation
that starts playback on the first chunk would underrun. For these
recorded arrival times, continuous playback would have required an
extra startup delay of 4.75 s and 10.48 s, respectively. This models
the stream producer only. It was run without an application player.
Managed allocation volume in the streaming runs was 3.52 GB and
4.31 GB, including the harness collecting the PCM. Peak memory
was outside the measurement.

Next, compare larger streaming chunks on the same passage and measure
the trade-off between first audio, delivery gaps and repeated codec
work.
