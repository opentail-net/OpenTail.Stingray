# Where the C++ programs are still ahead: the list to work off

Owner, 2027-01-01: "that's a plan for us to improve on". The figures come from the [voices page](2027-01-01-voices-ours-and-cpp.md) and the [transcription leaderboard](transcription-leaderboard.md), which keep the details. An item is done when a run of both programs in turn shows it, with the same words or a listening check as good as before.

## 1. Slower than C++

- [x] 1.1 **Citrinet** (done 2027-01-01): **about four times as fast as audio.cpp now**, where it took 1.7 to 1.9 times as long before. Whole runs in turn, three rounds, while other work ran (provisional): 483 s of readers in 1.5 to 2.4 s (before 15.6 to 16.2 s, audio.cpp 9.0 to 9.7 s), 644 s of a meeting in 3.1 to 3.4 s (before 22.1 to 23.2 s, audio.cpp 9.4 to 13.3 s). The words are those of before on both, and on the readers those of audio.cpp too.
  - The network: 14.9 to 22.4 s before, 1.3 to 2.0 s after. All parts of a step now take 48 frames at once through the packed matrix product; before, every convolution went over the whole recording channel by channel, and those along time value by value. No logit differs by more than 0.0024 (of 25), and none of the 14,092 rows says something else.
  - One class, `JasperNetwork`, for Citrinet and MarbleNet, which had two copies of it.
  - The spectrum: 2.6 to 4.4 s before, 0.16 to 0.44 s after, on all threads and with a fast transform (`PowerSpectrum`). **All 14 front ends that share it gain from that transform**: per frame 2.3 times as fast at 400 samples (Whisper), 3.4 at 512 (Parakeet, Cohere), 5.7 at 1,024, 21 at 1,920 (CosyVoice), and over 100 times closer to the exact power.
- [x] 1.2 **Orpheus** (done 2027-01-01): 11 to 24% faster, and the sound file is the same byte for byte. Old and new in turn on two sentences: 14.3 to 16.7 tokens per second before, 17.8 to 19.3 after; whole clip 4.99 to 5.84 s of work per second of speech before, 4.34 to 4.72 after. llama.cpp made 19.3 to 19.6 that morning (not run in turn with the new one), so about level.
  - Each step scored all 156,940 tokens, though only the 28,940 from 128000 on can follow while it speaks. Now only those are scored (`ForwardPass.ScoredTokens`), on the processor. Maya1 is built on Orpheus and gets the same; its own time was not measured again.
- [x] 1.3 **Bark Small** (CrispASR, 7%): closed without a change, 2027-01-01. It runs 8 bits, ours 16, because ours got fewer clips right in 8 bits; CrispASR's own words were wrong or missing.

## 2. More memory than C++

- [x] 2.1 **Whisper** (done 2027-01-01): level with C++. On the meeting of 644 s, ours before, ours now, CrispASR: tiny 0.5, 0.33, 0.3 GB; base 0.8, 0.38, 0.4; small 1.5, 0.89, 0.8; medium 3.3, 2.1, 1.9; large-v3 6.0, 4.2, 4.0. The words off are the same at every size, and on 483 s of readers the whole output is the same byte for byte (tiny, base, small). Times level or a little better.
  - The suspicion was wrong: the weights were in 16 bits already. Three other things took the room. The table of words was held in 32 bits as well. The sound's keys and values, half a gigabyte for large-v3, were made anew for every window. A GGUF file's mapped pages counted beside our copy while it was read (`GgufModel.ReadTensor` reads past the mapping now).
  - The largest part on a long recording was none of these: .NET lets used arrays pile up in proportion to those that stay, the weights. `SpentMemory` clears up after each piece, 10 to 20 ms for 30 s of sound. Parakeet, Phonon-2, the CTC models, Cohere and VibeVoice call it too; for Parakeet v3 it makes no difference (1.41 and 1.38 GB).
- [x] 2.2 **Cohere Transcribe 2 Nano** (done 2027-01-01): 1.73 to 1.47 GB on the meeting with the same text, by clearing up after each piece; audio.cpp 1.4.
  - In 8 bits (`STINGRAY_COHERE_Q8=1`): 1.1 to 1.2 GB and about a tenth less time, with the same number of words off on both recordings (48 and 21). On the makers' 28 clips one text differs, by a comma, and 7 of 953 word times, by up to 0.17 s. So the 16 bits of the file stay the default.

## 3. No C++ time yet

- [ ] 3.1 Voxtral Mini 4B Realtime, for the leaderboard (30 to 40 minutes of running).
- [ ] 3.2 Voices.
  - [x] Which C++ program runs each: audio.cpp runs Qwen3-TTS, F5-TTS and Phonon, CrispASR runs Parler and Dia. None that we have runs Kyutai TTS 1.6B or CosyVoice 2, so those two are closed.
  - [x] First times of Phonon and F5-TTS: ours ahead in both ([table](2027-01-01-voices-ours-and-cpp.md)). Still to repeat on a quiet computer. F5-TTS is slow in both (9.5 and 14.3 s for a second of speech).
  - [x] Repeated in turn on 2027-01-01, Qwen3-TTS for the first time: Qwen3-TTS level, Phonon level or slightly ahead, F5-TTS ours ahead ([table](2027-01-01-voices-ours-and-cpp.md)).
  - [x] Parler: no fair comparison. CrispASR did not say our sentence and did not stop: 33 s of other words in 780 s, where ours takes 7.7 s for 3.6 s.
  - [ ] Dia (CrispASR): ours 6.8 and 9.1 s for a second of speech; the C++ run is put off (owner, 2027-01-01, evening: slow C++ timing can wait). A first try does not count: CrispASR stops at 200 steps, so one clip was silent and the other broke off after "tomorrow". `CRISPASR_DIA_MAX_STEPS=1000` lifts that. Ours said both sentences word for word, 6.2 and 6.5 s for a second of speech.
- [x] 3.3 Music and sounds ([table](2027-01-01-voices-ours-and-cpp.md#music)): Stable Audio 3, ACE-Step and MusicGen were repeated in turn on 2027-01-01, ours ahead in all three.
  - [x] Found by it: **Stable Audio's last stage** took 14.1 s against 5.0 in audio.cpp. Now 1.5 to 2.0 s.
  - [x] Found by it: **ACE-Step's last stage** took 26.2 s against 19.5 (both while other work ran). Measured again: 9.0 s, so nothing was wrong.

## 4. Models that we do not have

- [x] 4.1 (done 2027-01-01) The families in audio.cpp that are nearly the same as one we run already (owner, 2027-01-01, before the TensorSharp models): [a plan of its own](../../2-coverage/2027-01-01-easiest-audio-cpp-ports-plan.md), ten models. What is missing altogether: [the coverage page](../../2-coverage/2027-01-01-audio-cpp-coverage.md).

## Order

The owner's, 2027-01-01, for all the lists together: the easy ports (4.1), then the missing times (section 3), then the TensorSharp models (step 6 of the [order of work](../../00-current-work.md)), and then sections 1 and 2 here. Citrinet (1.1) was nearly finished when this was decided, so it was completed first.
