# Where the C++ programs are still ahead: the list to work off

Owner, 2027-01-01: "that's a plan for us to improve on". The figures come from the [voices page](2027-01-01-voices-ours-and-cpp.md) and the [transcription leaderboard](transcription-leaderboard.md), which keep the details. An item is done when a run of both programs in turn shows it, with the same words or a listening check as good as before.

## 1. Slower than C++

- [ ] 1.1 **Citrinet** (audio.cpp, 1.7 to 1.9 times as fast; 87 words off in both). Found by reading: the spectrum is made on one thread, and the convolutions along time go value by value. MarbleNet uses the same code and should gain as well.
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
  - [ ] Qwen3-TTS, Parler, Dia (their files for the C++ programs are downloading).
- [ ] 3.3 Music and sounds ([table](2027-01-01-voices-ours-and-cpp.md#music)): Stable Audio 3, ACE-Step and MusicGen have first times. Still to repeat in turn on a quiet computer.
  - [x] Found by it: **Stable Audio's last stage** took 14.1 s against 5.0 in audio.cpp. Now 1.5 to 2.0 s.
  - [ ] Found by it: **ACE-Step's last stage** took 26.2 s against 19.5 (both while other work ran). It took 6.5 s alone in September, so first measure it again.

## 4. Models that we do not have

- [ ] 4.1 The families in audio.cpp that are nearly the same as one we run already (owner, 2027-01-01, after the TensorSharp models): [a plan of its own](../../2-coverage/2027-01-01-easiest-audio-cpp-ports-plan.md), ten models. What is missing altogether: [the coverage page](../../2-coverage/2027-01-01-audio-cpp-coverage.md).

## Order

1. **The missing times (section 3), first** (owner, 2027-01-01: "probably quickest to measure the times *first*"): they show where else we are behind.
2. Citrinet: small, and its causes are known.
3. The TensorSharp models (step 4 of the [order of work](../../00-current-work.md)), whose files download meanwhile.
4. Then the easy ports (4.1), Whisper's memory, and the rest.
