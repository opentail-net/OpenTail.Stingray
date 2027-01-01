# Voices: our speed beside the C++ programs

Started on 2027-01-01 at the owner's wish: every voice should carry a C++ time as well as ours, because the difference shows where we are behind.

**Seconds of work per second of speech, without loading the model. Lower is faster.** Ryzen 7 5700G, processor only, one program at a time, files in memory.

| Voice | Ours | C++ | Who is ahead | C++ program | C++ runs |
|---|---|---|---|---|---|
| NeuTTS 2E | 0.68 | 1.88 and 1.83 | **ours, 2.7 to 2.8 times** | audio.cpp | 8.0 s for 4.24 s, 8.0 s for 4.40 s |
| Kokoro 82M, Q8_0 | 0.34 | 0.97 and 1.04 | **ours, 2.9 to 3.1 times** | CrispASR | 4.8 s for 4.90 s, 5.0 s for 4.78 s |
| Piper (lessac, medium) | 0.23 | 0.51 and 0.51 | **ours, 2.2 times** | CrispASR | 2.1 s for 4.11 s, 1.9 s for 3.70 s; its spoken AI notice left out; words garbled |
| VibeVoice 1.5B, Q8_0 | 2.24 | 4.76 and 4.24 | **ours, 1.9 to 2.1 times** | audio.cpp | 17.8 s for 3.73 s, 20.9 s for 4.93 s (seed 1); both clips have wrong words |
| Fish Speech S2 Pro, Q8_0 | 5.5 | 9.1 | **ours, 1.7 times** | s2.cpp | 36.0 s for 3.95 s, one sentence |
| MeloTTS | 0.37 to 0.39 (2027-01-01) | 0.63 and 0.60 | no fair comparison | CrispASR | 1.6 s for 2.53 s, 1.4 s for 2.40 s; both clips are noise, and its model is English v2 while ours is zh_en |
| Chatterbox Turbo, Q4_K | 1.67 to 1.75 and 1.50 (2027-01-01) | 1.9 to 2.4 and 1.76 to 1.79 | **ours, 1.2 to 1.4 times** | CrispASR | 7.6 to 9.5 s for 4.00 s, 8.1 to 8.2 s for 4.60 s |
| OmniVoice | 3.4 to 3.7 | 4.84 and 4.78 | **ours, 1.3 to 1.4 times** | audio.cpp | 16.3 s and 16.1 s for 3.36 s, one sentence, seeds 21 and 42 |
| VibeVoice 7B, Q8_0 | 7.1 | 9.89 | **ours, 1.4 times** | audio.cpp | 64.6 s for 6.53 s (seed 1), one sentence, its first words wrong |
| VoxCPM2, Q8_0 | 2.5 to 2.9 | 3.04 and 3.03 | level, ours slightly ahead | audio.cpp | 12.6 s for 4.16 s, 13.1 s for 4.32 s |
| Higgs Audio v3 4B, Q8_0 | 2.89 | 3.06 and 3.16 | level, ours slightly ahead | audio.cpp | 12.2 s for 4.00 s, 12.9 s for 4.08 s |
| MOSS Nano 100M, Q8_0 | 0.48 to 0.50 (2027-01-01) | 0.20 and 0.20, seed 1: 0.23 and 0.22 | **C++, 2.1 to 2.5 times** | audio.cpp | 0.65 s for 3.20 s, twice; 0.87 s for 3.84 s, 0.75 s for 3.36 s |
| Bark Small | 4.07 and 4.52 (2027-01-01), full precision | 2.77 and 2.77, Q8_0 | **C++, 1.5 to 1.6 times** | CrispASR | 21.9 s for 7.92 s, 20.4 s for 7.36 s; one clip lacks its second sentence, the other has wrong words |

Not measured yet: Phonon 31M, Qwen3-TTS, Parler, Kyutai, CosyVoice 2, Dia, F5-TTS.

**Orpheus 3B, Q4_K_M, the speech tokens only** (CrispASR cannot read our file, so llama.cpp ran the language model without the sound decoder). Three runs each, in turn, 2027-01-01:

| | Tokens per second | Whole clip, seconds of work per second of speech |
|---|---|---|
| llama.cpp, processor, 8 threads | 19.3 to 19.6 | - |
| Ours, processor (our default since 2027-01-01) | 17.2 to 17.4 | 4.85 to 4.95 |
| Ours, integrated graphics (`--backend vulkan`) | 15.4 to 15.5 | 5.42 to 5.50 |

## What the gaps show

- **MOSS Nano: audio.cpp made it about 16 times faster** between its versions of 5 September (3.32 and 3.73) and 31 December 2026, and passed us. The words are right in all four of its clips. Its other voices
  moved by no more than about a fifth, up or down.
  - *What it changed:* the old version kept nothing between frames and read the prompt and all speech so far again for each one; in the small network that writes the 16 codes of a frame it also began again for every code. The new one has a key/value cache in both
    (`global_transformer.cpp`, `local_frame_decoder.cpp`). We have had both caches since September.
  - *Where the time goes now*, for 40 frames (3.2 s of speech), processor, 8 threads:

    | Stage | audio.cpp, September | audio.cpp, 31 December | Ours |
    |---|---|---|---|
    | The codes | 21.2 s for 63 frames | 0.57 and 0.59 s | about 0.99 s: prompt 0.15, large network 0.42, small network 0.42 |
    | The sound | 0.26 s for 63 frames | 0.14 s | 0.41 to 0.44 s |
  - *Why we are slower:* the file holds 8-bit weights and audio.cpp calculates with them; we unpack them to floats. That is about 340 MB to read for each frame in the large network and 570 MB in the small one, near what the memory can deliver in the 10.5 ms that each takes.
  - **Next speed job:** [ ] both networks in the file's own 8 bits; [ ] find out why the sound takes three times as long; [ ] the position waves from a table (now computed anew for every layer, 12 to 19 µs each time, about 4%). Keep only what is measured faster with the same words.
- **Bark Small.** Our own 8-bit mode (`STINGRAY_TTS_BARK_Q8=1`, off by default) takes 2.87 (34.5 s for 11.99 s, its second sentence missing) and 3.27 (16.8 s for 5.13 s), against 4.07 and 4.52 in full precision and CrispASR's 2.77.
  CrispASR runs an 8-bit model in 0.39 GB, we run the full-precision checkpoint in 4 GB (3.4 GB in the 8-bit mode). The two are not the same file, and its words were wrong or missing in both clips, where ours were right.
- **Chatterbox Turbo, started from the project folder.** Then `ChatterboxOnnxDecoder` finds `examples/Chatterbox-turbo-cpp/models/conditional_decoder.onnx` and ONNX Runtime does the decoding: 1.16 to 1.38 s per second of speech, but
  7 s of loading, 11.2 to 12.7 s in all. From any other folder our own code runs: 0.6 s of loading, 5.9 to 6.6 s in all (CrispASR 8.0 to 9.9 s). The table has our own code.
- **Orpheus, choice of device (done, 2027-01-01).** On this computer the processor is about 12% faster than the integrated graphics, which we used to choose by default. Now the processor is the default when the graphics chip shares its memory; `auto` and `--backend cpu` give the same file.
- **Orpheus, llama.cpp is about 12% faster on the processor.** Rearranging the weights when loading is not the reason: without it (`--no-repack`) llama.cpp is as fast (18.9 and 20.0 tokens/s, with it 18.3 and 19.5). Our own
  rearranged route (`STINGRAY_CPU_DECODE_VIA_GEMM=1`) gives 17.1 and 17.4 with 8 threads, our default 17.4 and 17.9. With 4 threads llama.cpp keeps its speed (17.5 to 20.0) and we fall to 15.3, so its sums cost less for each thread.
  It scales the inputs in blocks of 256, we in blocks of 32, which is more exact. Whether that explains all of the difference has not been measured.

## How it was measured

- **audio.cpp** is its version of 31 December 2026 (`4b3ff2cc`), built here in release mode for the processor. All its voices were timed on 2027-01-01. The older times with its version of 5 September (`5e64ee6`) are in this page's history.
- **The sentences** are those of the Nautilus voice cards: "The meeting starts at nine tomorrow morning. Please bring your notes." (narration) and "Wow, that was a wonderful surprise! I can't believe we made it."
  (expression). VoxCPM2 and OmniVoice were compared on a sentence of their own, see the [log](../PerformanceLeague-LOG.md).
- **C++:** `audiocpp_cli --backend cpu --threads 8 --metrics`, its own `wall_ms`, the same model file as ours, seed 42. One run a sentence.
  `examples/CrispASR`, revision `f9678a44`, `--gpu-backend cpu -t 8`, from the end of loading to the finished file by its log; `examples/s2.cpp`, revision `bf17508`, 8 threads, the times it prints.
- **Words:** ours of MOSS Nano were read by Whisper medium (the base model misheard two words of them). Whisper base reads the C++ clips back correctly, except those of VibeVoice 1.5B and 7B, Piper, MeloTTS and Bark Small. Ours were checked for MOSS Nano, MeloTTS, Chatterbox Turbo, Orpheus and Bark Small, and are correct.
- **Ours** are the times on the cards (narration, seed 42 where the voice takes one), from December 2026, unless a date says otherwise. They were not taken on the same day as the C++ ones. Some cards carry older, slower times: MeloTTS says 2.27, Chatterbox Turbo 2.01, Orpheus 7.7 and Bark Small 4.8; for these four today's times are used.
- A voice says a sentence at its own pace, so compare the time for each second of speech and not the seconds alone. Differences below a fifth mean little.
