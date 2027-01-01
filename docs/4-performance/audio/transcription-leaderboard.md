# Transcription leaderboard

Which speech recogniser writes down English best, how fast, and how ours compares with the C++ program that runs the same model. Kept up to date (owner, 2027-01-01): a model gets its row here when it is added, and a new line in the [log](#coming-and-going).

**Times and memory are provisional:** Ryzen 7 5700G, processor only, one run each, ours and C++ in turn, other programs running. Time is the whole program with loading. Differences below about 15% mean little.

## English: 40 people reading

One recording of each of the 40 readers of LibriSpeech test-clean, joined: 483 s, 1,226 words, real people, clear sound. **This is the ranking.** Words off are words left out, added and written wrong.

| # | Model | Stored in | Words off, ours | Words off, C++ | Time, ours | Time, C++ | Who is faster | C++ program |
|---|---|---|---|---|---|---|---|---|
| 1 | Parakeet TDT 0.6B v2 | 4 bits | 1.3% (16) | 2.0% (24) | 28.5 s | 60.0 s | **ours, 2.1 times** | CrispASR |
| 2 | Cohere Transcribe 2 (2B) | 16 bits | 1.4% (17) | - | 111.4 s | - | - | audio.cpp |
| 3 | Phonon-2 | 8 bits | 1.6% (20) | 2.0% (24) | 37.2 s | 70.5 s | **ours, 1.9 times** | CrispASR |
| 4 | Parakeet CTC 0.6B | 4 bits | 1.6% (20) | 2.0% (24) | 47.2 s | 101.9 s | **ours, 2.2 times** | CrispASR |
| 5 | Cohere Transcribe 2 Nano | 16 bits | 1.7% (21) | 1.7% (21) | 24.5 s | 31.4 s | **ours, 1.3 times** | audio.cpp |
| 6 | Whisper large-v3 | 16 bits | 1.8% (22) | 118.8% (1456) | 311.1 s | 860.3 s | **ours, 2.8 times** | CrispASR |
| 7 | VibeVoice ASR BitNet 1.5B | weights of three values | 2.0% (25) | - | 125.8 s | - | - | CrispASR |
| 8 | VibeVoice ASR Streaming 1.5B | 8 bits | 2.9% (36) | - | 266.1 s | - | - | audio.cpp |
| 9 | SenseVoice Small | 8 bits | 3.4% (42) | - | 26.3 s | - | - | none here |
| 10 | Whisper medium | 16 bits | 3.7% (45) | 2.4% (30) | 115.9 s | 311.2 s | **ours, 2.7 times** | CrispASR |
| 11 | Whisper small | 16 bits | 3.8% (46) | 3.6% (44) | 48.0 s | 91.7 s | **ours, 1.9 times** | CrispASR |
| 12 | Conformer-CTC Small | 32 bits | 3.8% (47) | 3.9% (48) | 10.0 s | 11.4 s | level | audio.cpp |
| 13 | Whisper base | 16 bits | 5.3% (65) | 5.1% (63) | 14.1 s | 26.1 s | **ours, 1.9 times** | CrispASR |
| 14 | Parakeet TDT 0.6B v3 | 4 bits | 6.2% (76) | 7.6% (93) | 26.0 s | 75.1 s | **ours, 2.9 times** | CrispASR |
| 15 | Citrinet 256 | 8 bits | 7.1% (87) | 7.1% (87) | 1.3 s | 5.2 s | **ours, 4.0 times** | audio.cpp |
| 16 | Whisper tiny | 16 bits | 7.3% (89) | 10.2% (125) | 8.4 s | 13.6 s | **ours, 1.6 times** | CrispASR |
| 17 | Paraformer zh small | 8 bits | 25.0% (307) | - | 8.0 s | - | - | none here |

## A harder one: six people in a meeting

644 s, 1,992 words, six synthetic voices. Every fifth turn starts before the last one has ended, so some words can hardly be heard. It has only 20 different sentences, which come back again and again. That is not how people talk, and it may count against Whisper, which treats repeated words as a sign that it has gone wrong (not tested). So this is a second look, not the ranking.

| Model | Words off, ours | Words off, C++ | Left out, ours and C++ | Time, ours | Time, C++ | Memory, ours | Memory, C++ |
|---|---|---|---|---|---|---|---|
| VibeVoice ASR Streaming 1.5B | 2.3% (45) | - | 32 and - | 410.1 s | - | 6.9 GB | - |
| Cohere Transcribe 2 Nano | 2.4% (48) | 2.4% (48) | 41 and 41 | 31.6 s | 43.8 s | 1.5 GB | 1.4 GB |
| Cohere Transcribe 2 (2B) | 2.6% (52) | - | 49 and - | 131.3 s | - | 6.1 GB | - |
| Parakeet TDT 0.6B v3 | 3.6% (71) | 3.0% (60) | 58 and 48 | 34.4 s | 75.3 s | 1.6 GB | 1.8 GB |
| VibeVoice ASR BitNet 1.5B | 3.8% (76) | - | 65 and - | 173.0 s | - | 3.3 GB | - |
| Whisper small | 4.0% (80) | 4.5% (89) | 70 and 67 | 58.2 s | 123.0 s | 0.9 GB | 0.8 GB |
| Phonon-2 | 4.6% (92) | 3.8% (76) | 70 and 62 | 54.6 s | 105.5 s | 1.9 GB | 2.1 GB |
| Whisper large-v3 | 5.0% (100) | 23.4% (466) | 95 and 48 | 425.9 s | 1365.4 s | 4.2 GB | 4.0 GB |
| Parakeet CTC 0.6B | 6.0% (120) | 10.0% (200) | 100 and 168 | 37.3 s | 170.7 s | 1.4 GB | 6.8 GB |
| Whisper base | 6.2% (124) | 5.3% (105) | 85 and 87 | 19.4 s | 34.7 s | 0.4 GB | 0.4 GB |
| Conformer-CTC Small | 8.2% (163) | 7.9% (158) | 92 and 90 | 8.5 s | 18.8 s | 0.9 GB | 0.3 GB |
| Parakeet TDT 0.6B v2 | 8.7% (174) | 3.1% (61) | 153 and 49 | 37.3 s | 97.3 s | 1.5 GB | 1.8 GB |
| Whisper medium | 9.7% (194) | 10.8% (216) | 185 and 211 | 152.5 s | 311.8 s | 2.1 GB | 1.9 GB |
| Whisper tiny | 11.0% (219) | 16.6% (331) | 114 and 135 | 13.1 s | 18.8 s | 0.3 GB | 0.3 GB |
| Citrinet 256 | 16.0% (318) | 15.9% (317) | 209 and 208 | 1.7 s | 7.0 s | 0.4 GB | 0.5 GB |
| Paraformer zh small | 16.1% (320) | - | 155 and - | 18.4 s | - | 0.3 GB | - |
| SenseVoice Small | 20.2% (402) | - | 395 and - | 39.7 s | - | 0.5 GB | - |

## What goes in, what comes out

Every model takes a WAV file; other sample rates are turned into 16 kHz and stereo into one channel. "Longest piece" is what the model hears at once; longer recordings are cut by us.

| Model | File | Languages | Language | Longest piece | Text | Times | To English | On the server |
|---|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2 Nano | 0.91 GB | 14 | named, or found by itself (it does not say which) | 35 s, cut at quiet places | capitals and punctuation | each word | no | `cohere-transcribe-2-nano` |
| Cohere Transcribe 2 (2B) | 4.3 GB | 14 | the same | the same | the same | each word | no | no |
| Whisper tiny, base, small, medium, large-v3 | 0.08, 0.15, 0.49, 1.5, 3.1 GB | 100 | named; English if not | 30 s, moved on to the end of the last sentence | capitals and punctuation | each sentence | yes | `whisper-base` |
| Parakeet TDT 0.6B v3 | 0.42 GB | 25 European | found by itself | 30 s, cut at quiet places | capitals and punctuation | each word | no | `parakeet-v3` |
| Parakeet TDT 0.6B v2 | 0.40 GB | English | - | the same | capitals and punctuation | each word | no | no |
| Phonon-2 | 0.67 GB | English | - | the same | capitals and punctuation; takes up to 25 names and terms to expect (`--words`; Parakeet TDT does too) | each word | no | `phonon-2` |
| Parakeet CTC 0.6B | 0.38 GB | English | - | the same | small letters only | each word | no | no |
| Citrinet 256 | 0.04 GB | English | - | everything at once | small letters only | none | no | no |
| Conformer-CTC Small | 0.05 GB | English | - | 30 s, cut at quiet places | small letters only | each word | no | no |
| SenseVoice Small | 0.24 GB | Chinese, English, Japanese, Korean, Cantonese | named, or found and said | 30 s, cut at quiet places | small letters only | each piece | no | no |
| Paraformer zh small | 0.08 GB | Chinese, some English | - | 30 s, cut at quiet places | no punctuation | each piece | no | no |
| VibeVoice ASR Streaming 1.5B | 3.3 GB | 10 (only English checked) | found by itself | everything: 3.5 s at a time, and it remembers up to about 40 minutes | capitals and punctuation, **and who speaks** | each 2.9 s | no | no |
| VibeVoice ASR BitNet 1.5B | 1.2 GB | English (others not checked) | found by itself | 60 s, cut at quiet places | capitals and punctuation | each piece | no | no |
| Voxtral Mini 4B Realtime | 8.9 GB | 13 | found by itself | everything at once | capitals and punctuation | none | no | no |

- **Speaker names** (`--speakers`, and `speakers=true` on the server) work with every model that gives times; word times place them best.
- **Streaming** on the server: Whisper writes as the sound comes in; the others read the whole recording first and then send the words.

## Which one to take

| For | Take |
|---|---|
| The fewest mistakes | Cohere Transcribe 2 Nano: among the best on both recordings. On the readers the first six are within six words of each other, which is no real difference |
| The quickest good text, and little memory | Whisper base |
| A language that Cohere does not know, or a translation into English | Whisper small or larger |
| One of 25 European languages without naming it | Parakeet TDT v3 |
| English with names or terms you know beforehand | Phonon-2 with `--words` |
| Who said what, without a second model | VibeVoice ASR Streaming: fewest mistakes on the meeting too, but slow (1.6 to 1.8 times as fast as the speech) and large in memory |
| As quick as possible, mistakes allowed | Citrinet 256: eight minutes in 1.3 s |

## What the board shows

- [x] **Citrinet was slower than in C++**, 1.7 to 1.9 times. Since later on 2027-01-01 it is about four times as fast.
- [x] **Whisper took about twice the memory of the C++ program**; about the same since 2027-01-01, evening ([how](2027-01-01-where-cpp-is-ahead-plan.md#2-more-memory-than-c)).
- [ ] **Parakeet v3 has 73 words off on the meeting today, 71 on the board.** A program built before the evening's work says the same 73, so an earlier change of that day did it. Not looked into.
- [ ] **Parakeet v3 leaves out whole sentences when several people follow each other in one piece**, in both programs, at different places. Ours lost two sentences on the readers; each comes out whole when its recording is read alone. To try: shorter pieces.
- Whisper also leaves out sentences where two people talk at once, in both programs.
- [x] **SenseVoice and Paraformer read a recording of any length in one go** and lost most of it: 182 and 1,113 words off on the readers, 1,446 and 1,682 on the meeting. Cut at quiet places since later on 2027-01-01; the tables show the result.
- [ ] **Parakeet v2 leaves out more of the meeting than CrispASR**: 153 words against 49.
- **Whisper large-v3 in CrispASR repeats itself** on the readers, 1,392 words too many; ours does not.
- **VibeVoice BitNet is for short pieces:** given two minutes at once it ends early, so we give it 60 s at a time.
- CrispASR wrote no text with the 2B of Cohere, and audio.cpp none with Phonon-2 on recordings of this length ("Conformer position limit exceeded").

## Not on the board yet

| Model | Why |
|---|---|
| Voxtral Mini 4B Realtime | runs (`stt -m voxtral`), about two seconds of work for one of sound: 30 to 40 minutes for both recordings, to be measured |
| Qwen3-ASR 0.6B, Nemotron 3.5 ASR | work in the library and its tests ([status](../../STATUS.md)), but have no command and are not on the server |
| Wav2Vec2, Fun-ASR-Nano | the same; Fun-ASR-Nano has no status row either |
| VibeVoice ASR 7B | runs (`stt -m vibevoice`), slower than the speech itself (30 s in 45 s) |
| Whisper large-v3-turbo | its file is not on this machine |

## Coming and going

| Date | What |
|---|---|
| 2027-01-01 | The board begins. New: Cohere Transcribe 2 Nano. The 2B was checked as well: 28 of the makers' 28 texts and 941 of 942 word times (one is off by 0.09 s), with the same code |
| 2027-01-01 | New: Phonon-2, with a list of names and terms to expect. Measured for the first time: Whisper medium and large-v3, Parakeet TDT v2 and CTC, Cohere 2B, SenseVoice, Paraformer. Citrinet measured again after its speed-up |
| 2027-01-01 | New: NVIDIA Conformer-CTC Small, read from NVIDIA's own file. As good as in audio.cpp (47 and 163 words off against 48 and 158); ours takes 0.9 GB of memory, audio.cpp 0.33 GB |
| 2027-01-01 | New: VibeVoice ASR Streaming 1.5B, the best of all on the meeting, and VibeVoice ASR BitNet 1.5B. Ours only; their C++ times can wait (owner). BitNet was first given the eleven minutes of the meeting at once, wrote seven sentences and ended (1,899 words off). In pieces of 120 s: 1,264 off; of 60 s: 76; of 30 s, as CrispASR cuts: 109, and on the readers 39 against 25 |
| 2027-01-01 | Evening: Whisper and Cohere take less memory, with the same words off at every size. Only the memory was measured again; the times are those of the run in turn with C++ |

## How it is measured

[`scripts/bench-transcription.ps1`](../../../scripts/bench-transcription.ps1) runs every model on every recording, ours and C++ in turn, and adds a line to a results file for each.

- **Both texts are written the same way first:** small letters, no punctuation, numbers and short forms in full, British and American spelling alike.
- **The readers:** [LibriSpeech](https://www.openslr.org/12) test-clean, the first recording of 8 to 20 seconds of each reader, in the order of their numbers, with 0.7 s of silence after each.
- **The meeting** was made with ZONOS3 Mini, so its words and turns are known exactly. Both recordings are kept outside the repository.
- **Ours:** the native build that users download, `stingray stt -l en`, at its defaults.
- **C++:** audio.cpp `4b3ff2cc` (31 December 2026) and CrispASR 0.8.29 (`75cfae3a`), the processor with 8 threads, otherwise at their defaults, with the same model file. Cohere alone differs: ours reads the makers' file and audio.cpp its own GGUF, both in the same 16 bits.
- A model was on the web long before the readers' recordings came here: some may have learned from them.
