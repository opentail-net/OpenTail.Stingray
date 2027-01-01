# Voices: our speed beside the C++ programs

Started on 2027-01-01 at the owner's wish: every voice should carry a C++ time as well as ours, because the difference shows where we are behind.

**Seconds of work per second of speech, without loading the model. Lower is faster.** Ryzen 7 5700G, processor only, one program at a time, files in memory.

| Voice | Ours | C++ | Who is ahead | C++ program | C++ runs |
|---|---|---|---|---|---|
| NeuTTS 2E | 0.68 | 1.88 and 1.83 | **ours, 2.7 to 2.8 times** | audio.cpp | 8.0 s for 4.24 s, 8.0 s for 4.40 s |
| Kokoro 82M, Q8_0 | **0.25 for 7.4 s of speech, 0.34 to 0.35 for 2.0 s** (2027-01-01; 0.28 to 0.29 and 0.49 to 0.52 that morning, the same samples) | 0.97 and 1.04 | **ours, about 3 to 4 times** | CrispASR | 4.8 s for 4.90 s, 5.0 s for 4.78 s |
| Piper (lessac, medium) | 0.23 | 0.51 and 0.51 | **ours, 2.2 times** | CrispASR | 2.1 s for 4.11 s, 1.9 s for 3.70 s; its spoken AI notice left out; words garbled |
| VibeVoice 1.5B, Q8_0 | **1.93 to 2.07** (2027-01-01; 2.38 to 2.47 that morning) | 4.76 and 4.24 | **ours, 2.0 to 2.5 times** | audio.cpp | 17.8 s for 3.73 s, 20.9 s for 4.93 s (seed 1); both clips have wrong words |
| Fish Speech S2 Pro, Q8_0 | 5.5 | 9.1 | **ours, 1.7 times** | s2.cpp | 36.0 s for 3.95 s, one sentence |
| MeloTTS | 0.37 to 0.39 (2027-01-01) | 0.63 and 0.60 | no fair comparison | CrispASR | 1.6 s for 2.53 s, 1.4 s for 2.40 s; both clips are noise, and its model is English v2 while ours is zh_en |
| Chatterbox, the original (v3), copying a voice, text network in 8 bits | **1.87 to 1.94** (2027-01-01, new) | 4.33 to 4.52 | **ours, 2.3 times** | audio.cpp | 3 runs, in turn with ours, the same files and clip: 23.0 to 25.1 s for 5.32 to 5.80 s; memory 6.0 GB, ours 2.5 GB. That clip is 2.8 s long; with one of 11 s (2 runs each, one after the other) ours takes 2.83 to 3.04 and audio.cpp 5.59 to 5.68 |
| Chatterbox Turbo, Q4_K | **0.96 to 1.01 and 0.85 to 1.01** (2027-01-01; 1.57 to 1.67 and 1.44 to 1.50 that morning) | 1.9 to 2.4 and 1.76 to 1.79 | **ours, 1.8 to 2.4 times** | CrispASR | 7.6 to 9.5 s for 4.00 s, 8.1 to 8.2 s for 4.60 s |
| OmniVoice | 3.4 to 3.7 | 4.84 and 4.78 | **ours, 1.3 to 1.4 times** | audio.cpp | 16.3 s and 16.1 s for 3.36 s, one sentence, seeds 21 and 42 |
| VibeVoice 7B, Q8_0 | **5.89** (2027-01-01; 6.81 that morning), one sentence | 9.89 | **ours, 1.7 times** | audio.cpp | 64.6 s for 6.53 s (seed 1), one sentence, its first words wrong |
| VoxCPM2, Q8_0 | **1.85 to 1.88** (2027-01-01; 2.56 to 2.67 that morning) | 2.50 to 2.74 | **ours, 1.3 to 1.5 times** | audio.cpp | 4 runs, in turn with ours: 10.8 and 14.0 s for 4.32 and 5.12 s, 11.7 and 12.3 s for 4.32 and 4.64 s |
| VoxCPM 1 (0.5B), Q8_0 | **0.84 to 0.91** (2027-01-01, new, the native build) | 1.28 to 1.52 | **ours, 1.4 to 1.7 times** | audio.cpp | 6 runs each, in turn: 8.3 to 10.3 s for 5.8 to 7.6 s, 25.0 to 31.5 s for 18.6 to 20.7 s; ours 4.5 to 6.3 s for 5.0 to 7.4 s, 15.1 to 19.7 s for 16.6 to 22.4 s. Memory 2.3 GB against 2.7. A very short sentence is made up to three times in both, because the model does not stop: 6.6 to 8.8 s against 9.8 to 12.2 |
| Higgs Audio v3 4B, Q8_0 | 2.89 | 3.06 and 3.16 | level, ours slightly ahead | audio.cpp | 12.2 s for 4.00 s, 12.9 s for 4.08 s |
| MOSS Nano 100M, Q8_0 | **0.16 to 0.19** (2027-01-01; 0.49 to 0.55 that morning) | 0.20 to 0.24 | **ours, about 1.3 times** | audio.cpp | 12 runs, in turn with ours: 0.67 to 0.91 s for 3.20 to 3.84 s |
| Supertonic 3, 32-bit | **0.07 to 0.16** in the native build that users download (2027-01-01, new, provisional); 0.07 to 0.20 in the build of the other rows | 0.12 to 0.17 | **ours, 1.3 to 1.8 times** | audio.cpp | 4 runs each (two voices, two seeds), in turn with ours while tests ran on the same computer: 31 to 38 s of speech 0.071 against 0.130, 12 to 14 s 0.073 against 0.129, 6 to 8 s 0.079 against 0.132, 2 s 0.131 against 0.169; the other build 0.076, 0.084, 0.100 and 0.180. Memory 0.50 GB against 0.40 to 0.50 |
| ZONOS3 Mini, Q4_0 experts | **0.17 to 0.25** in the native build that users download (2027-01-01, new); 0.20 to 0.52 in the build of the other rows | 0.24 to 0.28 (0.23 to 0.28 in the rounds before) | **ours, 1.3 to 1.5 times** | audio.cpp | 9 runs each, in turn: 12 s of speech 0.174 against 0.244, 6 s 0.179 against 0.265, 3 s 0.217 against 0.273; the other build 0.208, 0.273 and 0.415, because .NET compiles while it runs. Memory 1.10 to 1.23 GB against 1.43 to 1.44 |
| XTTS-v2, Q8_0 | **0.58 to 0.67** (2027-01-01; 2.56 and 2.88 that morning) | 0.88 to 0.94 | **ours, 1.3 to 1.6 times** | audio.cpp | 4 runs, in turn with ours: 3.0 and 3.3 s for 3.48 s, 3.6 and 3.6 s for 3.85 s |
| Bark Small | **2.96 and 2.98** (2027-01-01; 4.07 to 4.77 that morning), 16-bit floats | 2.77 and 2.77, Q8_0 | **C++, about 1.07 times** | CrispASR | 21.9 s for 7.92 s, 20.4 s for 7.36 s; one clip lacks its second sentence, the other has wrong words |
| Phonon 31M, Q8 | 0.154 to 0.177 (2027-01-01) | 0.168 to 0.179 | about level, ours slightly ahead; **not our own code**: our engine calls the makers' native library | audio.cpp | 2 sentences, 3 seeds each, in turn with ours: 0.69 to 0.83 s for 4.08 to 4.64 s, ours 0.67 to 0.78 s for 4.16 to 4.56 s; all 12 clips word for word. A first round on a busy computer had 0.19 to 0.24 against 0.33 to 0.41 |
| F5-TTS, 16 steps, copying a clip of 4.2 s | 6.5 and 9.6 (2027-01-01) | 10.3 and 15.1 | **ours, 1.6 times** | audio.cpp | 2 sentences, in turn with ours, the same files; **its two clips are not our sentences** (73 words off of 23), ours are word for word. Its F5 does not start on Windows; two lines were added in our test copy. A first round had 14.3 against 9.5 |
| Qwen3-TTS 1.7B, Q8_0 | 1.81 and 2.11 (2027-01-01) | 1.90 and 1.94 | level | audio.cpp | 2 sentences, in turn with ours: 8.1 s for 4.16 s, 12.6 s for 6.64 s, word for word; ours 8.5 s for 4.00 s, 13.2 s for 7.28 s with 3 of 23 words misheard |
| Kitten TTS Mini 0.8 | **0.17 to 0.19 for 9.6 s of speech, 0.24 to 0.26 for 3.0 s** (2027-01-01, new, the native build) | 0.25 to 0.28 (one run 0.44) and 0.26 to 0.31 | **ours, 1.1 to 1.6 times**, least on short sentences | audio.cpp | 6 runs each, in turn with ours, the same 32-bit file. It was given its phonemes, because eSpeak is not on this computer |
| NeuTTS Mini 1, Q8_0 | **0.17 to 0.19 for 6 to 15 s of speech, 0.21 to 0.23 for 1.7 s** (2027-01-01, new, the native build) | 0.24 to 0.29 and 0.48 to 0.52 | **ours, 1.3 to 2.3 times**, most on short sentences | audio.cpp | 9 runs, in turn with ours: 0.85 to 0.88 s for 1.6 to 1.8 s, 1.79 to 1.89 s for 6.1 to 7.0 s, 3.27 to 3.53 s for 12.8 to 14.4 s, all word for word |
| Kale TTS 1 Base, the makers' 32 bits | **0.16 to 0.20 for 8 to 16 s of speech, 0.24 to 0.31 for 2.5 s** (2027-01-01, new, the native build) | - | no C++ program runs it: audio.cpp has only its two smaller relatives | - | ours: ten voices, three texts, one run each on a busy computer |
| Maya1 3B | 7.2 to 7.8, Q4_K_M (2027-01-01, new, the native build) | 12.3 to 13.5, Q8_0 | ours, but with smaller weights: **not the same work** | audio.cpp | 4 runs, in turn with ours: 45.0 to 65.5 s for 3.67 to 4.86 s, word for word like ours. It offers no 4-bit file; two of our runs (9.4 and 14.3) had a build beside them |

**The original Chatterbox depends on both lengths**, because the clip it copies goes through every pass with the speech (2027-01-01, ours):

| | Speech of 2.5 s | 5 to 7 s | 11 to 15 s |
|---|---|---|---|
| Built-in voice (a clip of ten seconds) | 3.30 to 3.36 | 2.19 to 2.22 | 1.81 to 1.86 |
| Copies a clip of 2.8 s | not measured | 1.87 to 1.94 | 1.60 |
| Copies a clip of 11 s, reading it included | not measured | 2.83 to 3.04 | not measured |

Not measured yet: Dia (ours 6.8 and 9.1). **Parler has no fair comparison**: CrispASR made 33 s of other words in 780 s from a sentence that takes ours 7.7 s (3.6 s of speech, 2.1). **No C++ program for Kyutai TTS 1.6B and CosyVoice 2**: audio.cpp, CrispASR, TTS.cpp and cosyvoice.cpp do not have them (they have Kyutai's Pocket TTS and CosyVoice 3).

<a id="music"></a>
## Music and sounds

Ten seconds of music, processor only, 2027-01-01, in turn. Builds and tests ran on the computer at times, so a difference below a fifth means little.

| Model | Ours | audio.cpp | Who is ahead |
|---|---|---|---|
| Stable Audio 3 Small Music, 8 steps, 16-bit weights | **9.1, 9.2 and 13.8 s** with loading (14.5, 14.7 and 25.5 s with the last stage as it was that morning) | 12.3, 12.6 and 14.2 s with loading | **ours, about 1.3 times**, since the last stage was made faster; level in the disturbed round |
| ACE-Step 1.5 Turbo, 8 steps | **23.1 and 23.5 s** after loading (the last stage 9.0 s) | 98.9 and 98.9 s after loading, 28 and 49 s of it in its planner, which ours does not have; the last stage 9.5 s | **ours, 2.1 to 3.1 times** without its planner |
| MusicGen Small, 8 bits | **0.78 and 0.81 s** for a second of music (two rounds of three, 3 s of it; 1.2 to 1.3 that morning on a busier computer, [details](#musicgen)) | 1.36, 1.37, 1.38 and 1.41 (3 s of it) | **ours, 1.7 times**; in turn, on a quiet computer. The 10.9 that stood here was wrong |

**Why Stable Audio's last stage was slow, and what changed:** the small model's decoder took one block of 34 steps after the other, with the tanh and the last convolution value by value on one thread. Now all steps go through a layer at once (`SameAutoencoder`, one class for the small and the medium model, 312 lines where there were 944). The same latent of 173 steps: 11.0 to 12.1 s before, 1.5 to 2.0 s after; the encoder 1.4 to 2.1 before, 0.36 to 0.47 after; the medium model's decoder (random weights, its file is not here) 5.4 before, 3.7 after. The golden tests against the reference pass. On a random latent the two differ by 0.019 at most (cosine 0.999998), which is rounding in a sensitive network: changing that latent by a millionth moves the old decoder's sound by 0.009, and a more exact tanh moves it by 0.072.

**Orpheus 3B, Q4_K_M, the speech tokens only** (CrispASR cannot read our file, so llama.cpp ran the language model without the sound decoder). Three runs each, in turn, 2027-01-01:

| | Tokens per second | Whole clip, seconds of work per second of speech |
|---|---|---|
| llama.cpp, processor, 8 threads | 19.3 to 19.6 | - |
| Ours, processor (our default since 2027-01-01) | 17.2 to 17.4 | 4.85 to 4.95 |
| Ours, processor, since that evening (a run of its own, the old one in turn: 14.3 to 16.7) | 17.8 to 19.3 | 4.34 to 4.72 |
| Ours, integrated graphics (`--backend vulkan`) | 15.4 to 15.5 | 5.42 to 5.50 |

## What the gaps show

- **MOSS Nano: closed on 2027-01-01, ours is now ahead.** audio.cpp had made it about 16 times faster between its versions of 5 September (3.32 and 3.73) and 31 December 2026, and passed us. Its other voices
  moved by no more than about a fifth, up or down.
  - *What audio.cpp changed:* the old version kept nothing between frames and read the prompt and all speech so far again for each one; in the small network that writes the 16 codes of a frame it also began again for every code. The new one has a key/value cache in both
    (`global_transformer.cpp`, `local_frame_decoder.cpp`). We have had both caches since September.
  - *What we changed:* (1) both networks calculate with the file's own 8 bits (`DenseMatrix.FromQ8`) and rounded their inputs to 8 bits, as audio.cpp does (not any more, [see below](#exact-inputs)), where we unpacked about 340 MB and 570 MB of floats for every frame; (2) a whole frame is written with the thread pool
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
  - [x] **Bark Small** (2027-01-01): 4.58 to 4.77 to **3.79 to 3.97** in full precision, the sound files the same byte for byte, highest memory 4.2 to 3.3 GB; 8 bits 2.78 to 3.03 to 2.31 to 2.58. Then 16-bit floats became the default,
    which choose the same codes in all but 0.02% of the steps: in turn with full precision, on a quieter computer, 3.62 and 3.63 to **2.96 and 2.98**, highest memory 3.3 to 2.2 GB. 8 bits were not shown to speak as well. [All of it](../../3-product-and-runtime/2026-12-18-bark-tts-plan.md#speed-pass-2027-01-01).
  - [x] **Kyutai** (2027-01-01): 2.66 to **2.16** and 2.68 to **2.33** s per second of speech, the sound files the same byte for byte, memory level at 6.1 to 6.2 GB.
    Then its large network in 8 bits with exact inputs, in turn on a quiet computer: 2.10 and 2.10 to **1.75 and 1.77**, highest memory 6.0 to 5.0 GB. 32 clips each: every word right in all of them, before and after; naturalness 4.39 and 4.40. So this is the default now.
    Its small network runs 32 times a frame and reads 2.7 GB for it, so the speed of the memory limits the rest. [Stages and the 8-bit mode](../../done/2026-12-18-kyutai-tts-plan.md#second-performance-pass-2027-01-01). No C++ time yet.
  - [x] **Chatterbox Turbo** (2027-01-01): 1.57 to 1.67 to **1.26 to 1.30** and 1.44 to 1.50 to **1.18 to 1.20** (three rounds, old and new in turn), memory level at 1.5 to 1.7 GB. Its GPT-2 is the shared one now and reads the 4-bit matrices where
    they lie in the file; the choice of a token sorts once instead of twice. Writing the codes went from 2.4 to 2.9 s to 1.6 to 1.7 s; the sound takes 2.5 to 2.6 s as before. Of 16 clips each (seeds 1 to 8) Whisper base read all back word for word before and after; naturalness 3.73 and 3.65 of 5, within the spread
    between seeds (0.4 to 0.5).
    **Again the same day, with two faults taken out** that reading the maker's code for the original brought up: its two steps took two passes each and added guidance, although the network was trained without, and its speech encoder had absolute positions where the maker has relative ones. 19 clips before and after, in turn: words right in 18 and **19**, automatic listening score (UTMOS) 3.61 and **4.25** of 5, and about a sixth to a fifth less time: now **0.96 to 1.01** and **0.85 to 1.01** (3 runs each). Not done: the first 376 rows of every prompt, the built-in voice, are always the same. Kept between sentences they would save a server most of 0.55 s a sentence, for about 75 MB.
  - [x] **VoxCPM2** (2027-01-01): 2.56 to 2.67 to **1.85 to 1.88**, the sound files the same byte for byte, highest memory 5.3 to 4.7 GB. A longer text 2.63 to 1.78, copying a clip of 16 s 5.08 to 2.54. [Below](#voxcpm2).
  - [x] **MusicGen and AudioGen** (2027-01-01; music and sounds, one shared network): 1.71 to **1.22 to 1.29** and 5.23 to 5.30 to **2.82 to 2.89** s per second of sound, highest memory 2.5 to 1.8 GB and 7.7 to 5.5 GB, in 8 bits, which fit their prompts as well. [Below](#musicgen).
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
- **Bark Small: what is left is the precision.** CrispASR runs an 8-bit model in 0.39 GB. We ran the full-precision checkpoint in 3.3 GB and, since later on 2027-01-01, its 16-bit floats in 2.2 GB, which choose the same codes in all but 0.02% of the steps. With the words network in 16 bits and the sound network in 8 ours takes
  2.65 to 2.68 against its 2.77, but fewer of 32 clips had every word right (26, full precision 30), so this is not the default. CrispASR's words were wrong or missing in both of its clips.
- **Chatterbox Turbo, started from the project folder.** Then `ChatterboxOnnxDecoder` finds `examples/Chatterbox-turbo-cpp/models/conditional_decoder.onnx` and ONNX Runtime does the decoding: 1.16 to 1.38 s per second of speech, but
  7 s of loading, 11.2 to 12.7 s in all. From any other folder our own code runs: 0.6 s of loading, 5.9 to 6.6 s in all (CrispASR 8.0 to 9.9 s). The table has our own code.
- **Orpheus, choice of device (done, 2027-01-01).** On this computer the processor is about 12% faster than the integrated graphics, which we used to choose by default. Now the processor is the default when the graphics chip shares its memory; `auto` and `--backend cpu` give the same file.
- **Orpheus: about level with llama.cpp since the evening of 2027-01-01**, by scoring only the tokens that can follow while it speaks ([how](2027-01-01-where-cpp-is-ahead-plan.md#1-slower-than-c)). Before that llama.cpp was about 12% faster on the processor. Rearranging the weights when loading is not the reason: without it (`--no-repack`) llama.cpp is as fast (18.9 and 20.0 tokens/s, with it 18.3 and 19.5). Our own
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
- <a id="musicgen"></a>**MusicGen and AudioGen.** 3 s of sound, processor, old and new in turn, seed 42, seconds of work per second of sound:

    | | MusicGen Small | Highest memory | AudioGen Medium | Highest memory |
    |---|---|---|---|---|
    | Before | 1.71 and 1.72 | 2.5 GB | 5.23 and 5.30 | 7.7 GB |
    | 16 bits (`STINGRAY_AUDIOCRAFT_Q8=16`) | 1.43 and 1.52 | 2.3 GB | 4.51 and 4.53 | 7.2 to 7.4 GB |
    | 8 bits (default now) | **1.22 and 1.29** | 1.8 GB | **2.82 and 2.89** | 5.5 GB |
  - *What we changed:* (1) the network's matrices are the shared ones (`DenseMatrix`), which may be 8 bits; both models have one generator, where each had its own copy; (2) a step keeps the thread pool awake and its buffers; (3) the codec's ELU is calculated eight values at a time, in all codecs that use it.
  - *A step is as fast as the memory:* AudioGen reads 3.7 GB for each in 16 bits and takes 84 ms, 2.0 GB in 8 bits and takes 50. Text and sound together take 0.2 to 0.4 s of a clip.
  - *Is it as good?* In 16 bits the scores are the same bit for bit as before (AudioGen's file holds 16 bits). In 8 bits, on the same codes, MusicGen draws another one in 1.36% of the choices and AudioGen in 0.38%. 24 clips of 4 s each (eight prompts, three seeds), scored
    by CLAP (`laion/clap-htsat-unfused`) for how well they fit their prompt: MusicGen 0.441 in 16 bits and 0.444 in 8, AudioGen 0.353 and 0.364, with a spread between clips of 0.14 to 0.15. The prompt that fits best of the eight is the clip's own in 16 and 17 of 24 for music, in 20 and 23 of 24 for sounds.
    The decoder's golden tests against the reference pass in both (cosine 1.000000000 in 16 bits; 0.99987 and 0.999998 in 8).
- <a id="exact-inputs"></a>**8 bits: most of the error came from the inputs (2027-01-01).** A matrix of 8 bits met its input rounded to 8 bits too, as in audio.cpp and llama.cpp. Kept as floats (`SimdKernels.MatMulFloatInputs`) the input costs no time, because a step waits for the weights to arrive from memory, and the result is much closer
  to full precision. It holds for every voice with 8-bit matrices in `DenseMatrix`. The same codes, read by both:

    | | Chance of another code a step: inputs rounded | Inputs as floats |
    |---|---|---|
    | MusicGen | 5.33% | 1.36% |
    | AudioGen | not measured | 0.38% |
    | Bark, words | 0.81% | 0.44% |
    | Bark, sound codes | 1.16% | 0.69% |
    | Kyutai, language network (first choices that change, of 1,344) | 22 | 17 |
    | Kyutai, small network (the same) | 188 | 69 |

  - *XTTS-v2* (8 bits by default) now has 32 of 32 clips read back word for word, before 31; naturalness 4.04 as before. *MOSS Nano* takes as long as before, 0.16 to 0.17.
  - *16-bit floats (F16) instead of bfloat16:* the same size, 0.02% chance of another code in Bark where bfloat16 has 0.2%. So `16` in the switches of Bark and XTTS-v2 means F16 now.
- **Tried for all voices: one thread to a core.** Windows puts eight new, busy threads on fewer than eight cores (a loop of plain products: 37 to 40 billion a second, 61 to 66 when each thread is tied to a core). In our own pool the threads have spread out by themselves: tied to their cores, MOSS Nano took 0.58 to 0.61 s instead
  of 0.61 to 0.64, Chatterbox Turbo and XTTS-v2 the same, SmolLM2 wrote 3% faster. A tied thread has to wait when another program wants its core, so this was not kept. Large products (22 to 1500 rows) with 8 threads on 8 cores take as long as with 16 anywhere.
- **On a busy computer (2027-01-01).** AudioGen, 3 s, 16 bits, beside another voice writing with 8 threads: threads kept awake 6.3 and 6.8, without (`STINGRAY_CPU_POOL=off`) 8.1 and 11.9; at low priority 7.6 and 8.0 against 7.7 and 9.1. Alone it takes 4.5.
  - [ ] Later, an idea that is not measured: in `SpinParkWorkerPool` every job waits until all threads have reported in, also those that had no work. Waiting only for the blocks would not let a thread that Windows has put aside hold up the rest. Beside two other heavy jobs, 5 s of AudioGen took 92 and 134 s in 8 bits, where about 14 is normal.

## How it was measured

- **audio.cpp** is its version of 31 December 2026 (`4b3ff2cc`), built here in release mode for the processor. All its voices were timed on 2027-01-01. The older times with its version of 5 September (`5e64ee6`) are in this page's history.
- **The sentences** are those of the Nautilus voice cards: "The meeting starts at nine tomorrow morning. Please bring your notes." (narration) and "Wow, that was a wonderful surprise! I can't believe we made it."
  (expression). OmniVoice was compared on a sentence of its own, see the [log](../PerformanceLeague-LOG.md).
- **C++:** `audiocpp_cli --backend cpu --threads 8 --metrics`, its own `wall_ms`, the same model file as ours, seed 42. One run a sentence.
  `examples/CrispASR`, revision `f9678a44`, `--gpu-backend cpu -t 8`, from the end of loading to the finished file by its log; `examples/s2.cpp`, revision `bf17508`, 8 threads, the times it prints.
- **Words:** Whisper base reads the C++ clips back correctly, except those of VibeVoice 1.5B and 7B, Piper, MeloTTS and Bark Small. Ours were checked for MeloTTS, Chatterbox Turbo, Orpheus and Bark Small, and are correct; for MOSS Nano see above.
- **Ours** are the times on the cards (narration, seed 42 where the voice takes one), from December 2026, unless a date says otherwise. They were not taken on the same day as the C++ ones. Some cards carry older, slower times: MeloTTS says 2.27, Chatterbox Turbo 2.01, Orpheus 7.7 and Bark Small 4.8; for these four today's times are used.
- A voice says a sentence at its own pace, so compare the time for each second of speech and not the seconds alone. Differences below a fifth mean little.
