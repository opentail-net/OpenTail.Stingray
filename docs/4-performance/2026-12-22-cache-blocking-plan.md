# Reuse data while it is in the cache: where else does it pay?

Owner's choice, 2026-12-22, after the convolutions of the voices and the pictures turned out to stream whole rows (or 64 MB of copied patches)
through memory that the processor's 16 MB cache could not hold.

**Rules.** Profile first: a kernel is worth changing only if its stage is a real share of the time from start to finish. Old and new builds alternate
on a quiet PC, at least three runs each. A change stays if it is faster from start to finish (or equal with less code) and the output matches.
Only one job is timed at a time.

## Done

| What | Before | After | Output |
|---|---|---|---|
| Kokoro, work per second of speech | 0.82-1.05 | 0.39-0.43 | [voice plan, section 1](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md) |
| Shared 1-D convolution for DAC, OmniVoice, HiFT, Fish, MeloTTS | see [PerformanceLeague](../../PerformanceLeague.md) | | cosine above 0.9999999 except CosyVoice2 (0.99908, pitch phase rounding) |
| 3x3 convolution of the picture models (`DiffusionOps.Conv2DInBlocks`), 128 to 1280 channels | 41-329 ms | 16-136 ms (1.3 to 2.9 times) | cosine 1.000000000 |
| SDXL-Turbo 512x512, 4 steps, CPU: final decode | 9.5, 10.7 s | 5.5, 5.5 s | at most 1.9% of values differ, by at most 10 of 255 |
| The same picture, steps 2 to 4 | 5.2-6.1 s | 5.1-6.1 s (about 4%) | |
| Attention of the picture and video models, two matrix products per head ([PerformanceLeague](../../PerformanceLeague.md)) | 15-330 ms per call | 2-87 ms | differs by 2e-7 |
| SDXL-Turbo 512x512, 4 steps, with the linear layers and GEGLU too | 33.5, 33.9 s | 29.1-30.3 s | 0.06% of values differ, by 1 |
| SD 1.5 512x512, 4 steps | 41.3, 41.7 s | 32.5-32.6 s | 0.03% of values differ, by 1 |
| Memory of SDXL-Turbo 512x512, 2 steps, integrated graphics: an unpacked copy of every uploaded weight was kept | 22-23 GB, 24.6 s | 13-14 GB, 22.4 s | the same picture, bit for bit |
| Memory of SD 1.5 512x512, 4 steps, integrated graphics: the same | 10 GB, 24.2 s | 6 GB, 24.8 s | the same picture, bit for bit |
| Memory of Stable Audio 3 small's transformer on integrated graphics (F16 file, one 64-frame step on made-up input): the same | 2.67 GB added | 1.14 GB | the same numbers, bit for bit; against the processor cosine 0.9999997 |
| Z-Image-Turbo Q4_0 256x256, 4 steps, CPU, whole picture: its CPU path went around the shared linear layer | 148.2, 138.5 s | 32.2, 33.2 s | mean difference 0.77 of 255, 0.25% of values by more than 10, largest 102: the 8-bit rounding of the inputs is gone |
| Z-Image-Turbo Q4_0 256x256, 4 steps, integrated graphics, whole picture: weights were unpacked to FP16 and copied again in RAM, and the refiner went layer by layer | 72.0, 78.9 s | 30.7, 29.5 s | mean difference from the CPU picture 0.50 of 255; process peak 4 GB, where the weights alone took 33 GB |
| Matrix product of the picture models on a graphics chip, 288 rows of 3840x10240 (Q4_0 / Q4_K / Q3_K): half precision, tiles of 64x128 | 27.1 / 26.8 / 31.4 ms | 18.6 / 20.8 / 22.8 ms | differs by about 1e-3; `SgemmQuant` (chat models) is unchanged |
| Normalise, scale and add between the products, 4096 rows of 3072: one worker per row before, one per value now | 51-54 ms | 3.3-3.9 ms | bit-identical, the normalisers within 6e-7 |
| Both, whole pictures at 512x512, 4 steps, both orders: Z-Image / FLUX.1-schnell (stable-diffusion.cpp: 62.6, 65.2 / 100.0, 102.1 s) | 79.8, 96.2 / 123.2, 143.6 s | 63.7, 67.2 / 109.3, 111.8 s | mean difference 0.21 / 0.66 of 255 |
| Memory of whole pictures at 512x512 on integrated graphics: weights now go from the file straight to the chip, and the file's pages are given back. FLUX.2 Klein 4B / SD 3.5 with T5 / Z-Image | 22.0 / 11.0 / 8.7 GB | 9.8 / 9.7 / 5.7 GB | the same pictures, bit for bit; speed not settled (single runs on a busy PC) |
| Memory of a Qwen3-4B chat on integrated graphics: the same | 7.3 GB | 4.8 GB | the same answer |
| Memory of SDXL-Turbo at 512x512 on integrated graphics: working buffers are used again within a batch | 12.5 GB | 11.3 GB | the same picture, bit for bit |
| ACE-Step's transformer, one step of 10 s of music, CPU (not a whole song) | 11.3-11.7 s | 0.93-1.12 s | largest difference 5e-6 on synthetic input |
| Gemma 3 vision, its real-picture test, start to finish | 147.1 s | 23.8 s | test passes |
| Snake, the wave activation of most vocoders, 25.6 million values: nine copies are now one | 21.9, 22.2 ms | 10.7, 9.4 ms | within 1e-6 of the exact value |
| Stable Audio's decoder, one attention over 1,024 positions (small / medium model) | 1,112 / 18 ms | 30 / 8 ms | within 4e-7 (rms) |
| CLIP-L and CLIP-G, one prompt | 150, 353 ms | 95, 310 ms | within 9e-6 (rms) |
| Memory of the T5 encoders: UMT5, then T5-XXL in the same process | 29.9, 43.6 GB | 4.6, 11.8 GB | within 2e-5 (rms) |
| FLUX.2 Klein's text encoder, one prompt | 11.2 s, 11.4 GB | 5.8 s, 0.8 GB | differs by 8e-6 (rms) |
| Llama 4 vision, one picture tile | 15.9-16.1 s | 2.5 s | differs by 1.2% (rms) on a noisy test picture: the shared path rounds its inputs to F16 as llama.cpp does. Without that rounding, 0.001% |

The packed product (`PackedSgemmF32.GemmQuant`) unpacks each weight once per call, a fixed cost that enough rows repay. On real tensors, against the
product used before, it wins from 8 rows for F16 and Q5_K, from about 32 for Q8_0, Q4_0, Q4_K and BF16, and from 128 for Q2_K and Q3_K
(`QuantizedWeightCache.PackedProductPays`). At 1,056 rows of 4096x4096, F16 went from 975 to 73 ms and Q5_K from 613 to 67 ms. Q4_K repacked in
groups of eight rows is still faster (39 ms) and stays first.

**A bug on the way (2026-12-23, `966bbbb1`, fixed the same night).** `GemmQuant` also cuts wide products by rows, from 768 rows on, and rounded the rows
per task down: one size in seven (769 and 2,560 among them) lost its last rows, for about two hours on `main`. Found because a benchmark compared two
products that must agree to the bit. `Product_CutByRows_WritesEveryRow` now checks 86 sizes, with the output filled with NaN first.

**Half precision needs the real numbers (2026-12-23, found before the commit).** The first half-precision product passed its tests on random data and drew
Z-Image completely black: inside its gated layers values reach 270,000 and results a million, where half precision ends at 65,504. The inputs are now divided by
128 on the way in and the sums multiplied back. `HugeActivations_StayFiniteAndAccurate` checks that range. A speed is only reported once the picture was looked at.

**One half-precision product for all plain weights too (2026-12-23).** fp16, bf16 and fp8 weights now use the same shader body as the quantized ones, 460 lines
fewer in `Shaders.cs`. In a race of single products fp16 went from 17.7 to 13.7 ms (4096x640x2560) and from 3.60 to 1.36 ms (16x1536x9216), bf16 from 23.2 to 18.8 ms, fp8
from 93.4 to 75.9 ms. SD 1.5 at 20 steps: 86.2, 83.6 s before, 78.4, 77.5 s after; SDXL-Turbo level.
This chip's driver cut half-precision numbers off instead of rounding them, which made fp16 results 0.03% too small. `SpirvFloat16Rounding` asks for
rounding to the nearest where the driver offers it. The numbers are right now, and the speed did not change much (bf16 4 to 5% slower, still ahead of the old one).

## Steps

- [ ] 1. Merge the voices' shared kernel; time OmniVoice and Fish Speech from text to finished speech, old against new, then against audio.cpp.
- [ ] 2. Pictures. Done 2026-12-22: SDXL and SD 1.5 steps profiled; linear layers, attention, GEGLU changed; Wan's decoder, HunyuanVideo, LTX and the
  upscaler use the fast 3x3 (Wan's frames crashed on a shared cache, fixed). Open: profile the decoders of FLUX/Z-Image, Qwen-Image, HunyuanVideo and LTX and
  their transformers. Largest shares left: linear layers (59% of an SDXL step), 3x3 (54% of an SD 1.5 step, 77-80% of the VAE decode, near the
  processor's peak already), reading the weights in the first step (3 to 7.5 s).
- [x] 3. Voices that still have their own loops: VibeVoice, Higgs, QwenTTS, Mimi, the OmniVoice semantic encoder. All on the shared kernels (2026-12-23);
  QwenTTS and Fish Speech now share one codec transformer, `CodecTransformerKernels`. Times are in [PerformanceLeague](../../PerformanceLeague.md).
- [x] 4. Search models. "Little to gain" was wrong: Qwen3-Embedding-0.6B Q8_0 went from 320-350 to 420-495 tokens/s (1.2 to 1.4 times, two
  alternating rounds). Against the fastest of three llama.cpp CPU builds here, in its embedding mode at `-t 16`, two rounds: 408-422 against
  354-362 on 128 tokens (about 1.16 times), 385-399 against 377-382 on 512 (level). Its Vulkan build on this PC's own graphics reaches 500-600.
  - They never write, so nothing has to match a step-by-step result, and prompts can use the float product (`ForwardPass.ReadsOnly`).
  - Weights are unpacked eight values at a time, bit for bit as before (Q8_0, Q4_K, Q5_K, Q6_K). The product takes 8 to 40% less time.
  - It is used from 24 tokens on: below that int8 is as fast or faster.
  - It is also more exact. The reranker's one undecided test score is 0.1416 on the F16 file; on the Q8_0 file it was 0.166, is now 0.140,
    and llama.cpp gives 0.196.
  - Chat models can choose it with `STINGRAY_CPU_PREFILL_FLOAT=1`; the default is unchanged. SmolLM2-1.7B Q4_K_M: 104 to 133 tokens/s, perplexity
    6.944 to 6.919 (2,048 tokens of wikitext, last half). `STINGRAY_CPU_PREFILL_FAST_GEMM=1` reaches 193 at 6.989. Qwen3-4B Q8_0: 54.6 to 64.0, where
    the other switch does nothing. Both can change the wording of an answer.
  - BERT-style search models (bge-m3, bge-reranker-v2-m3 and others share `TransformerEncoder`), 2026-12-25: bge-m3 Q8_0 from 603 to 862 tokens/s (1.43 times) with its
    peak memory from 4,661 to 4,458 MB. Worst cosine between an old and a new vector 0.99999999999, largest difference in a value 5e-7. Of the 73 tests on the real files 67 ran and passed; 6 were skipped.
    - Attention was a loop of its own; it is `PackedAttention` now, which reads queries, keys and values side by side from one buffer.
    - The tanh form of GELU, which GGUF files use, went through `MathF.Tanh` one value at a time. It is `SimdKernels.GeluInPlace` now, for EmbeddingGemma too.
    - `PackedSgemmF32` copies the rows of a tile together where a product has at least 1,024 rows and a width that is a multiple of 1,024: the same bits, 2 to 10% faster.
  - The same models take a third of the memory at the same speed, bit for bit (2026-12-25, later). bge-reranker-v2-m3 Q8_0, 16 pieces of 1,200 characters, three rounds in turn: its own
    memory 3,420 → 1,200 MB, 7.0 to 7.2 s before and 7.3 to 7.5 s after. bge-m3: 3,150 → 1,050 MB, a page 651 to 658 → 650 ms, a question 38 to 39 → 35 ms. jina-v2-base: 700 → 285 MB.
    - Weights stay in the file's own type (`PackedLinearF32.Stored`), and so does the word table. Matrices under a million weights stay floats: unpacking them for a question of ten tokens took
      all-MiniLM 7.7 ms instead of 2.6, to save 60 MB. ModernBERT and EmbeddingGemma load the same way.
    - A reranker's candidates all went into one batch: 70 pieces, 50,000 tokens, 2 GB of working arrays a question, of which the server's garbage collector kept several (18.9 GB seen). A batch
      now ends at 8,192 tokens and the arrays are used again. 2,048 is 10% slower, 4,096 3%, larger gains nothing.
    - What made stored weights slower was not the unpacking (0.10 ns a weight for Q8_0) but how the work was shared: `Parallel.For` hands out ever longer runs of pieces, so with few, large
      pieces some threads still had several to do when the others had none. `SimdKernels.TakeTurns` gives a thread the next piece when it is done with one. Products with 460 to 2,000 rows: stored
      weights up to 25% faster, floats up to 23%; the same with 6,000 rows. Everything on `PackedSgemmF32` has it.
    - BF16 weights were unpacked one value at a time: 0.75 → 0.07 ns a weight with AVX2.
    - Tried and dropped: unpacking two or four blocks of weights before the rows are read (no difference), smaller pieces of 192 or 256 rows (no clear difference).
- [ ] 5. Qwen4: profile reading a prompt (many words at once share the weights, unlike writing). Writing stays with drafting.
  - Profile, 492 tokens, weights in memory: 10.4 s, of which experts 37% (gate and up 23%, down 11%), mixer projections 22%, mixer cores 16% (half of
    it the output projection), hyper-connection mixes 14%. All of these already run many tokens per pass. An expert sees about 17 tokens of such a
    prompt, below the 24 from which the float product pays.
  - The first prompt after a start took 49 s, 39 s of it in the experts: the 35 GB file was still being read from its SATA drive.
  - Done: the Q4_K product for four inputs, same bits, 31 to 42 GMAC/s on one core and about 200 to 260 on 16 threads. The experts take 11% less time and
    the prompt goes from 48.6-49.7 to 51.6-52.1 tokens/s (three alternating rounds). The same rewrite of the Q8_0 product gained 1 to 7% and changed bits: dropped.
- [ ] 6. One kernel in place of the copies in Audio and Diffusion, if it costs no speed. Done 2026-12-23: transposed and depthwise convolution, attention
  (`PackedAttention`), conformer and HuBERT blocks, codec transformer. FLUX, HunyuanVideo, LTX and Qwen-Image already use the shared linear layer.
  Not worth changing: MOSS-TTS's prompt (short, and it would need a second copy of the weights), and Parakeet's Q5_K and Q6_K weights (no such file here to check with).
- [ ] 7. More models, found by reading the code and the records (2026-12-23). Measure each before changing it; the order is by expected gain.
  - [x] VoxCPM2 (2026-12-26): both language models read their Q8_0 weights in place, the converter reuses its arrays and the patch encoder keeps its weights as
    stored: 11.5 → 7.0 GB of memory with the same sound ([results](../3-product-and-runtime/2026-12-26-voices-without-a-command-plan.md)).
  - [x] Leftover rows in the shared FP32 product (2026-12-26): it takes six rows at a time and did the rest one by one. Now two to five go together, with the same bits.
    Four runs each by turns, medians: 4 rows 28 to 67% faster, 5 rows 28 to 89%, 11 rows 27 to 38%, 22 rows 9 to 19%; 6, 96 and 600 rows unchanged. Every model
    whose number of rows is no multiple of six gains a little.
  - [ ] OmniVoice: the language model runs on full-size weights. 31 s against 16-17 s for audio.cpp on 2026-09-25; **15.1 s against 17.2-19.0 s on 2027-01-01**, the same test, after the shared changes since.
  - [x] RVC: 9.2-9.7 s to 7.5 s, level with audio.cpp (7.7 s); it was 19.8 s in September, and shared changes since then had already halved it.
  - [x] VITS voices (Piper, MeloTTS, MMS-TTS, RVC): their relative attention is on the shared one (2026-12-23): 1,400 frames 850-990 → 7-9 ms a call. Time small kernels with `DOTNET_TieredCompilation=0`: before .NET has optimised them, vector calls looked 10 times slower than they are.
  - [x] QwenASR's audio encoder and Kokoro's text encoder keep one packed copy of each layer (2026-12-23): 30 s of sound 980-1,030 → 740 ms with 0.7 GB less; Kokoro 125 → 78 ms.
  - [x] Pictures for Qwen4 (2026-12-23): the model reads a picture's tokens together instead of one at a time (23.9 → 6.0 s for 256), the encoder takes 2.5 s instead of 7.0, and a picture already read is not read again (first word after 0.3 s instead of 30.2). Prompts with pictures now count the picture's tokens on the default engine too.
    Its Conv1d is now the shared one, and its 3x3 is that same Conv1d with the rows laid end to end. The sound differs by at most 0.00008.
  - [x] Whisper (2026-12-23): the encoder now takes 200 ms (tiny) to 6.0 s (large-v3), whisper.cpp 205 ms to 8.6 s. Writing a word is level, except on tiny (8 against 3 ms).
  - [x] Voices that generate one step at a time (2026-12-23): `HeadKvCache` keeps each head's keys and values together and shares the heads between
    threads once there are enough of them. Parler 3.1 → 1.9 s per second of sound, Bark 87 → 40 s for 10.6 s (its fine stage and prompts also moved to `PackedAttention`).
    Dia 55 → 47 ms a step. MusicGen and AudioGen gain 5 to 9% on made-up weights; no checkpoint here to hear them with (heard and timed with the real ones on 2027-01-01, [results](audio/2027-01-01-voices-ours-and-cpp.md#musicgen)). VoxCPM2's second language
    model moved too, for less code: its speed is unchanged.
    Whisper writes a word in 11.0 instead of 12.6 ms (small). Its old softmax could overflow: with tiny, made-up sound gave NaN scores by word 200.
  - [ ] Voxtral: writing is 18-19 of its 30 s, one row at a time; about 1.2 times audio.cpp's time (2026-10-02).
