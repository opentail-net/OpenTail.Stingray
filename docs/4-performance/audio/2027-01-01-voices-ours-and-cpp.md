# Voices: our speed beside the C++ programs

Started on 2027-01-01 at the owner's wish: every voice should carry a C++ time as well as ours, because the difference shows where we are behind.

**Seconds of work per second of speech, without loading the model. Lower is faster.** Ryzen 7 5700G, processor only, one program at a time, files in memory.

| Voice | Ours | C++ | Who is ahead | C++ program | C++ runs |
|---|---|---|---|---|---|
| MOSS Nano 100M, Q8_0 | 0.51 | 3.32 and 3.73 | **ours, 6.5 to 7.3 times** | audio.cpp | 16.7 s for 5.04 s, 11.9 s for 3.20 s |
| NeuTTS 2E | 0.68 | 1.84 and 1.79 | **ours, 2.6 to 2.7 times** | audio.cpp | 7.8 s for 4.24 s, 7.9 s for 4.40 s |
| Kokoro 82M, Q8_0 | 0.34 | 0.97 and 1.04 | **ours, 2.9 to 3.1 times** | CrispASR | 4.8 s for 4.90 s, 5.0 s for 4.78 s |
| VibeVoice 1.5B, Q8_0 | 2.24 | 3.89 and 4.55 | **ours, 1.7 to 2.0 times** | audio.cpp | 14.5 s for 3.73 s, 22.5 s for 4.93 s (seed 1); both clips have wrong words |
| Fish Speech S2 Pro, Q8_0 | 5.5 | 9.1 | **ours, 1.7 times** | s2.cpp | 36.0 s for 3.95 s, one sentence |
| VoxCPM2, Q8_0 | 2.5 to 2.9 | 3.3, 3.5 and 3.8 | **ours, 1.3 times** | audio.cpp | one sentence, seeds 11, 42 and 1, in turn with ours |
| OmniVoice | 3.4 to 3.7 | 4.2 to 4.7 | **ours, 1.2 times** | audio.cpp | one sentence, seeds 21, 42, 1 and 2 |
| Higgs Audio v3 4B, Q8_0 | 2.89 | 2.79 and 2.80 | level | audio.cpp | 11.2 s for 4.00 s, 11.4 s for 4.08 s |
| Chatterbox Turbo, Q4_K | 2.01 | 2.02 and 1.76 | level, C++ perhaps a little | CrispASR | 8.1 s for 4.00 s, 8.1 s for 4.60 s |

Not measured yet: Phonon 31M, Piper, Qwen3-TTS, Parler, MeloTTS, Kyutai, CosyVoice 2, Bark Small, Dia, F5-TTS, VibeVoice 7B, Orpheus 3B.

## How it was measured

- **The sentences** are those of the Nautilus voice cards: "The meeting starts at nine tomorrow morning. Please bring your notes." (narration) and "Wow, that was a wonderful surprise! I can't believe we made it."
  (expression). VoxCPM2 and OmniVoice were compared on a sentence of their own, see the [log](../PerformanceLeague-LOG.md).
- **C++:** `examples/audio.cpp`, revision `5e64ee6`, `audiocpp_cli --backend cpu --threads 8 --metrics`, its own `wall_ms`, the same model file as ours, seed 42. One run a sentence.
  `examples/CrispASR`, revision `f9678a44`, `--gpu-backend cpu -t 8`, from the end of loading to the finished file by its log; `examples/s2.cpp`, revision `bf17508`, 8 threads, the times it prints.
- **Words:** Whisper base reads every C++ clip back correctly, except VibeVoice's two.
- **Ours** are the times on the cards (narration, seed 42 where the voice takes one), from December 2026, unless a date says otherwise. They were not taken on the same day as the C++ ones.
- A voice says a sentence at its own pace, so compare the time for each second of speech and not the seconds alone. Differences below a fifth mean little.
