# Voices: our speed beside the C++ programs

Started on 2027-01-01 at the owner's wish: every voice should carry a C++ time as well as ours, because the difference shows where we are behind.

**Seconds of work per second of speech, without loading the model. Lower is faster.** Ryzen 7 5700G, processor only, one program at a time, files in memory.

| Voice | Ours | C++ | Who is ahead | C++ program | C++ runs |
|---|---|---|---|---|---|
| NeuTTS 2E | 0.68 | 1.88 and 1.83 | **ours, 2.7 to 2.8 times** | audio.cpp | 8.0 s for 4.24 s, 8.0 s for 4.40 s |
| Kokoro 82M, Q8_0 | 0.34 | 0.97 and 1.04 | **ours, 2.9 to 3.1 times** | CrispASR | 4.8 s for 4.90 s, 5.0 s for 4.78 s |
| Piper (lessac, medium) | 0.23 | 0.51 and 0.51 | **ours, 2.2 times** | CrispASR | 2.1 s for 4.11 s, 1.9 s for 3.70 s; its spoken AI notice left out; words garbled |
| VibeVoice 1.5B, Q8_0 | **1.93 to 2.07** (2027-01-01; 2.38 to 2.47 that morning) | 4.76 and 4.24 | **ours, 2.0 to 2.5 times** | audio.cpp | 17.8 s for 3.73 s, 20.9 s for 4.93 s (seed 1); both clips have wrong words |
| Fish Speech S2 Pro, Q8_0 | 5.5 | 9.1 | **ours, 1.7 times** | s2.cpp | 36.0 s for 3.95 s, one sentence |
| MeloTTS | 0.37 to 0.39 (2027-01-01) | 0.63 and 0.60 | no fair comparison | CrispASR | 1.6 s for 2.53 s, 1.4 s for 2.40 s; both clips are noise, and its model is English v2 while ours is zh_en |
| Chatterbox Turbo, Q4_K | **1.26 to 1.30 and 1.18 to 1.20** (2027-01-01; 1.57 to 1.67 and 1.44 to 1.50 that morning) | 1.9 to 2.4 and 1.76 to 1.79 | **ours, about 1.5 times** | CrispASR | 7.6 to 9.5 s for 4.00 s, 8.1 to 8.2 s for 4.60 s |
| OmniVoice | 3.4 to 3.7 | 4.84 and 4.78 | **ours, 1.3 to 1.4 times** | audio.cpp | 16.3 s and 16.1 s for 3.36 s, one sentence, seeds 21 and 42 |
| VibeVoice 7B, Q8_0 | **5.89** (2027-01-01; 6.81 that morning), one sentence | 9.89 | **ours, 1.7 times** | audio.cpp | 64.6 s for 6.53 s (seed 1), one sentence, its first words wrong |
| VoxCPM2, Q8_0 | **1.85 to 1.88** (2027-01-01; 2.56 to 2.67 that morning) | 2.50 to 2.74 | **ours, 1.3 to 1.5 times** | audio.cpp | 4 runs, in turn with ours: 10.8 and 14.0 s for 4.32 and 5.12 s, 11.7 and 12.3 s for 4.32 and 4.64 s |
| Higgs Audio v3 4B, Q8_0 | 2.89 | 3.06 and 3.16 | level, ours slightly ahead | audio.cpp | 12.2 s for 4.00 s, 12.9 s for 4.08 s |
| MOSS Nano 100M, Q8_0 | **0.16 to 0.19** (2027-01-01; 0.49 to 0.55 that morning) | 0.20 to 0.24 | **ours, about 1.3 times** | audio.cpp | 12 runs, in turn with ours: 0.67 to 0.91 s for 3.20 to 3.84 s |
| XTTS-v2, Q8_0 | **0.58 to 0.67** (2027-01-01; 2.56 and 2.88 that morning) | 0.88 to 0.94 | **ours, 1.3 to 1.6 times** | audio.cpp | 4 runs, in turn with ours: 3.0 and 3.3 s for 3.48 s, 3.6 and 3.6 s for 3.85 s |
| Bark Small | **3.79 to 3.97** (2027-01-01; 4.07 to 4.77 that morning), full precision | 2.77 and 2.77, Q8_0 | **C++, about 1.4 times** | CrispASR | 21.9 s for 7.92 s, 20.4 s for 7.36 s; one clip lacks its second sentence, the other has wrong words |

Not measured yet: Phonon 31M, Qwen3-TTS, Parler, Kyutai, CosyVoice 2, Dia, F5-TTS.

**Orpheus 3B, Q4_K_M, the speech tokens only** (CrispASR cannot read our file, so llama.cpp ran the language model without the sound decoder). Three runs each, in turn, 2027-01-01:

| | Tokens per second | Whole clip, seconds of work per second of speech |
|---|---|---|
| llama.cpp, processor, 8 threads | 19.3 to 19.6 | - |
| Ours, processor (our default since 2027-01-01) | 17.2 to 17.4 | 4.85 to 4.95 |
| Ours, integrated graphics (`--backend vulkan`) | 15.4 to 15.5 | 5.42 to 5.50 |

## What the gaps show

- **MOSS Nano: closed on 2027-01-01, ours is now ahead.** audio.cpp had made it about 16 times faster between its versions of 5 September (3.32 and 3.73) and 31 December 2026, and passed us. Its other voices
  moved by no more than about a fifth, up or down.
  - *What audio.cpp changed:* the old version kept nothing between frames and read the prompt and all speech so far again for each one; in the small network that writes the 16 codes of a frame it also began again for every code. The new one has a key/value cache in both
    (`global_transformer.cpp`, `local_frame_decoder.cpp`). We have had both caches since September.
  - *What we changed:* (1) both networks calculate with the file's own 8 bits (`DenseMatrix.FromQ8`) and round their inputs to 8 bits, as audio.cpp does, where we unpacked about 340 MB and 570 MB of floats for every frame; (2) a whole frame is written with the thread pool
    awake (`SimdKernels.ForWriting`); (3) the go-on question no longer reads its row twice; (4) the sound goes through the codec layer that Fish Speech and Qwen3-TTS use (`CodecTransformerKernels`), with a position table, where ours had turned, normed and bent every row on one thread.
  - *40 frames (3.2 s of speech), processor, in a program that has already run once:*

    | Stage | Before | After change 1, 3, 4 | audio.cpp, 31 December |
    |---|---|---|---|
    | Prompt | 192 to 205 ms | 56 to 59 ms | |
    | Large network | 447 ms | 125 ms | |
    | Small network, 16 codes | 495 to 506 ms | 146 to 167 ms | |
    | The codes together | about 1140 ms | about 340 ms | 570 and 590 ms |
    | The sound | 439 to 453 ms | 84 to 85 ms | 140 ms |
  - *Whole clips*, both sentences, seeds 42 and 1, three rounds: started anew each time 0.49 to 0.55 before, 0.17 to 0.21 after changes 1, 3 and 4, 0.16 to 0.19 with change 2. In a program that stays open (a server) 0.52 before, 0.12 after. Highest memory 0.93 to 1.01 GB before, 0.63 to 0.69 GB after.
    The sound of a long clip (24 s) takes 1.07 s where it took 8.9 s.
  - *Is it as good?* The sound stage gives the same samples for the same codes, to 0.000003 over 3.2 s and 0.00005 over 24 s. The networks' results move a little with the rounding, so a seed says the sentence differently than before. Twelve clips each (six seeds, both sentences), exact words by
    Whisper base: ours now 10, ours before 8, audio.cpp 11; by Whisper medium ours now 11. The test against audio.cpp's own first logits and token passes.
- **Next (owner, 2027-01-01, top of the list): the same for the voices of the same shape.** Found by reading the code; nothing here is measured yet. For each: times and highest memory before and after, words checked, and a change stays only if it is measured faster.
  - [x] **XTTS-v2** (2027-01-01): 2.56 and 2.88 to **0.67 and 0.58 to 0.60**, highest memory 2.7 to 1.5 to 1.7 GB, loading 6.6 to 1.7 s. [Below](#xtts-v2).
  - [x] **Bark Small** (2027-01-01): 4.58 to 4.77 to **3.79 to 3.97** in full precision, the sound files the same byte for byte, highest memory 4.2 to 3.3 GB; 8 bits 2.78 to 3.03 to 2.31 to 2.58. Neither 8 nor 16 bits
    could be shown to speak as well, so full precision stays the default. [All of it](../../3-product-and-runtime/2026-12-18-bark-tts-plan.md#speed-pass-2027-01-01).
  - [x] **Kyutai** (2027-01-01): 2.66 to **2.16** and 2.68 to **2.33** s per second of speech, the sound files the same byte for byte, memory level at 6.1 to 6.2 GB.
    Its small network runs 32 times a frame and reads 2.7 GB for it, so the speed of the memory limits the rest. [Stages and the 8-bit mode](../../done/2026-12-18-kyutai-tts-plan.md#second-performance-pass-2027-01-01). No C++ time yet.
  - [x] **Chatterbox Turbo** (2027-01-01): 1.57 to 1.67 to **1.26 to 1.30** and 1.44 to 1.50 to **1.18 to 1.20** (three rounds, old and new in turn), memory level at 1.5 to 1.7 GB. Its GPT-2 is the shared one now and reads the 4-bit matrices where
    they lie in the file; the choice of a token sorts once instead of twice. Writing the codes went from 2.4 to 2.9 s to 1.6 to 1.7 s; the sound takes 2.5 to 2.6 s as before. Of 16 clips each (seeds 1 to 8) Whisper base read all back word for word before and after; naturalness 3.73 and 3.65 of 5, within the spread
    between seeds (0.4 to 0.5). Not done: the first 376 rows of every prompt, the built-in voice, are always the same. Kept between sentences they would save a server most of 0.55 s a sentence, for about 75 MB.
  - [x] **VoxCPM2** (2027-01-01): 2.56 to 2.67 to **1.85 to 1.88**, the sound files the same byte for byte, highest memory 5.3 to 4.7 GB. A longer text 2.63 to 1.78, copying a clip of 16 s 5.08 to 2.54. [Below](#voxcpm2).
  - [ ] **MusicGen and AudioGen** (music and sounds, one shared network): floats, pool not kept awake. No checkpoint found in the model folders.
  - Not of this shape: Orpheus, NeuTTS, Qwen3-TTS, Higgs and VibeVoice write with the main engine, which does both already; Kokoro, Piper and MeloTTS do not write step by step.
- <a id="xtts-v2"></a>**XTTS-v2: now ahead.** Copying the Kokoro sample clip, processor, 8 threads; each row is the two sentences (seed 42, seed 1):

    | | Seconds of work per second of speech | Highest memory |
    |---|---|---|
    | Ours, that morning | 2.56, 2.88 | 2.7 GB |
    | Ours, Q8_0 (default now), two rounds | 0.67 and 0.67, 0.58 and 0.60 | 1.5 to 1.7 GB |
    | Ours, bfloat16 (`STINGRAY_TTS_XTTS_Q8=16`), two rounds | 0.78 and 0.82, 0.78 and 0.78 | 2.0 GB |
    | audio.cpp, its Q8_0 package, two rounds | 0.88 and 0.94, 0.92 and 0.94 | not measured |
  - *What we changed:* (1) the GPT-2 that writes the sound codes is the one Bark uses (`Gpt2Network`): the prompt goes through at once, each head's keys and values lie together, the threads stay awake, the matrices are 8 bits; (2) the reference clip goes through the shared matrix, attention and convolution
    kernels instead of loops over single values: 2.3 to 2.6 s became 0.53 s; (3) `model.pth` is read as it is, without the earlier conversion.
  - *Stages now* (narration, Q8_0): the clip 0.53 s, the codes 1.56 s, the sound 0.81 s. A clip is read once as long as the program stays open.
  - *Is 8 bits as good?* By the rule that Bark's formats failed: 32 clips each (two sentences, seeds 1 to 16).

    | | Every word right (Whisper base) | Predicted naturalness (UTMOS, of 5) | Another first choice, of 301 steps | The same codes as sound |
    |---|---|---|---|---|
    | float32 | 31 of 32 | 4.05 | - | - |
    | bfloat16 | 30 of 32 | 4.08 | 2, by at most 0.008 logits | 0.04 dB apart |
    | Q8_0 | 31 of 32 | 4.04 | 1, by 0.009 logits | 0.16 dB apart |

    audio.cpp's clips were read back word for word in 16 of 16 (seeds 1 to 8), with 4.15 for naturalness. The checks against the original (PyTorch) pass in every stage; float32 is within 0.0000013 of it.
- **Bark Small: what is left is the precision.** CrispASR runs an 8-bit model in 0.39 GB, we run the full-precision checkpoint in 3.3 GB. In 8 bits (`STINGRAY_TTS_BARK_Q8=1`) ours takes 2.31 to 2.58 against its 2.77, but of 32 clips 28 had every word right, where full precision had 30.
  CrispASR's words were wrong or missing in both of its clips.
- **Chatterbox Turbo, started from the project folder.** Then `ChatterboxOnnxDecoder` finds `examples/Chatterbox-turbo-cpp/models/conditional_decoder.onnx` and ONNX Runtime does the decoding: 1.16 to 1.38 s per second of speech, but
  7 s of loading, 11.2 to 12.7 s in all. From any other folder our own code runs: 0.6 s of loading, 5.9 to 6.6 s in all (CrispASR 8.0 to 9.9 s). The table has our own code.
- **Orpheus, choice of device (done, 2027-01-01).** On this computer the processor is about 12% faster than the integrated graphics, which we used to choose by default. Now the processor is the default when the graphics chip shares its memory; `auto` and `--backend cpu` give the same file.
- **Orpheus, llama.cpp is about 12% faster on the processor.** Rearranging the weights when loading is not the reason: without it (`--no-repack`) llama.cpp is as fast (18.9 and 20.0 tokens/s, with it 18.3 and 19.5). Our own
  rearranged route (`STINGRAY_CPU_DECODE_VIA_GEMM=1`) gives 17.1 and 17.4 with 8 threads, our default 17.4 and 17.9. With 4 threads llama.cpp keeps its speed (17.5 to 20.0) and we fall to 15.3, so its sums cost less for each thread.
  It scales the inputs in blocks of 256, we in blocks of 32, which is more exact. Whether that explains all of the difference has not been measured.
- <a id="voxcpm2"></a>**VoxCPM2: now ahead.** Two sentences, seeds 1 and 2, processor, old and new and audio.cpp in turn. For each 0.16 s of speech, in a program that has already run:

    | Stage | Before | After |
    |---|---|---|
    | Sound network, nine passes | 290 to 293 ms | 212 to 215 ms |
    | Language network | 52 to 53 ms | 39 ms |
    | Patch encoder | 19 ms | 9 ms |
    | Residual network | 11 ms | 11 ms |
    | Projections between them | 6 ms | 2 ms |
    | Together | 380 ms | 272 to 276 ms |
  - *What we changed:* (1) the sound network and the patch encoder keep their weights in the file's 8 bits, in the order in which the kernel reads them (`PackedLinearF32.InQ8`), and turn them into floats a few at a time in the processor's own cache. The sound network read 830 MB of floats in each of its nine
    passes and now reads 233 MB, for the same bits; 12 layers and 22 rows take 21 ms instead of 27. From about 100 rows on a float copy is as fast or faster; (2) the language network no longer scores all 73,448 words at every step, which nobody read; (3) each projection is worked out only where
    it is used, where every step had worked out all of them twice; (4) everything known (text, clip, what was said before) goes through both language networks in one go: 14 rows in 139 ms instead of 527; (5) attention runs on all threads, and the rows that tell the time are kept.
  - *Is it as good?* One sentence gives the same file byte for byte. From about 24 rows on, the prompt is read with floats instead of 8-bit inputs, so a longer text or a copied clip comes out slightly different. Of a text of 61 words with four seeds each, Whisper base read all back
    word for word before and after; naturalness 4.32 before and 4.25 after, with seeds from 4.11 to 4.43. Three copied clips were right as well.
  - *Tried and not kept:* the thread pool kept awake (290 to 296 ms, slower here); other block sizes in the kernel; the input rows woven together (slower).
- **VibeVoice** had change (2) to make too: its second pass is only asked for its state and scored 152,000 words each time. 1.5B 2.38 to 2.47 to **1.93 to 2.07**, 7B 6.81 to **5.89**, the files the same byte for byte.
- **Tried for all voices: one thread to a core.** Windows puts eight new, busy threads on fewer than eight cores (a loop of plain products: 37 to 40 billion a second, 61 to 66 when each thread is tied to a core). In our own pool the threads have spread out by themselves: tied to their cores, MOSS Nano took 0.58 to 0.61 s instead
  of 0.61 to 0.64, Chatterbox Turbo and XTTS-v2 the same, SmolLM2 wrote 3% faster. A tied thread has to wait when another program wants its core, so this was not kept. Large products (22 to 1500 rows) with 8 threads on 8 cores take as long as with 16 anywhere.

## How it was measured

- **audio.cpp** is its version of 31 December 2026 (`4b3ff2cc`), built here in release mode for the processor. All its voices were timed on 2027-01-01. The older times with its version of 5 September (`5e64ee6`) are in this page's history.
- **The sentences** are those of the Nautilus voice cards: "The meeting starts at nine tomorrow morning. Please bring your notes." (narration) and "Wow, that was a wonderful surprise! I can't believe we made it."
  (expression). OmniVoice was compared on a sentence of its own, see the [log](../PerformanceLeague-LOG.md).
- **C++:** `audiocpp_cli --backend cpu --threads 8 --metrics`, its own `wall_ms`, the same model file as ours, seed 42. One run a sentence.
  `examples/CrispASR`, revision `f9678a44`, `--gpu-backend cpu -t 8`, from the end of loading to the finished file by its log; `examples/s2.cpp`, revision `bf17508`, 8 threads, the times it prints.
- **Words:** Whisper base reads the C++ clips back correctly, except those of VibeVoice 1.5B and 7B, Piper, MeloTTS and Bark Small. Ours were checked for MeloTTS, Chatterbox Turbo, Orpheus and Bark Small, and are correct; for MOSS Nano see above.
- **Ours** are the times on the cards (narration, seed 42 where the voice takes one), from December 2026, unless a date says otherwise. They were not taken on the same day as the C++ ones. Some cards carry older, slower times: MeloTTS says 2.27, Chatterbox Turbo 2.01, Orpheus 7.7 and Bark Small 4.8; for these four today's times are used.
- A voice says a sentence at its own pace, so compare the time for each second of speech and not the seconds alone. Differences below a fifth mean little.
