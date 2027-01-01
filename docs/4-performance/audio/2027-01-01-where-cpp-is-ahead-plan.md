# Where the C++ programs are still ahead: the list to work off

Owner, 2027-01-01: "that's a plan for us to improve on". The figures come from the [voices page](2027-01-01-voices-ours-and-cpp.md) and the [transcription leaderboard](transcription-leaderboard.md), which keep the details. An item is done when a run of both programs in turn shows it, with the same words or a listening check as good as before.

## 1. Slower than C++

- [x] 1.1 **Citrinet** (done 2027-01-01): **about four times as fast as audio.cpp now**, where it took 1.7 to 1.9 times as long before. Whole runs in turn, three rounds, while other work ran (provisional): 483 s of readers in 1.5 to 2.4 s (before 15.6 to 16.2 s, audio.cpp 9.0 to 9.7 s), 644 s of a meeting in 3.1 to 3.4 s (before 22.1 to 23.2 s, audio.cpp 9.4 to 13.3 s). The words are those of before on both, and on the readers those of audio.cpp too.
  - The network: 14.9 to 22.4 s before, 1.3 to 2.0 s after. All parts of a step now take 48 frames at once through the packed matrix product; before, every convolution went over the whole recording channel by channel, and those along time value by value. No logit differs by more than 0.0024 (of 25), and none of the 14,092 rows says something else.
  - One class, `JasperNetwork`, for Citrinet and MarbleNet, which had two copies of it.
  - The spectrum: 2.6 to 4.4 s before, 0.16 to 0.44 s after, on all threads and with a fast transform (`PowerSpectrum`). **All 14 front ends that share it gain from that transform**: per frame 2.3 times as fast at 400 samples (Whisper), 3.4 at 512 (Parakeet, Cohere), 5.7 at 1,024, 21 at 1,920 (CosyVoice), and over 100 times closer to the exact power.
- [ ] 1.2 **Orpheus** (llama.cpp, 12%, on the processor). Known: rearranging the weights is not the reason, and llama.cpp loses less with fewer threads. Not measured: whether its scaling of the inputs in blocks of 256, where we use 32, explains the rest.
- [ ] 1.3 **Bark Small** (CrispASR, 7%). It runs 8 bits, ours 16, because ours got fewer clips right in 8 bits. CrispASR's own words were wrong or missing, so this is worth little unless 8 bits can be made as good.

## 2. More memory than C++

- [ ] 2.1 **Whisper**: about twice as much (base 0.8 against 0.4 GB, small 1.5 against 0.8, medium 3.3 against 1.9). To look at first: the file holds 16-bit weights, and ours may keep them as 32-bit floats.
- [ ] 2.2 **Cohere Transcribe 2 Nano**: 1.7 against 1.4 GB on the meeting. 8 bits are still to be tried (box 4.5 of the [speech models plan](../../2-coverage/2027-01-01-popular-speech-models-plan.md)).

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
