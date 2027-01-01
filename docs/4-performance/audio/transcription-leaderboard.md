# Transcription leaderboard

Which speech recogniser writes down English best, how fast, and how ours compares with the C++ program that runs the same model. Kept up to date (owner, 2027-01-01): a model gets its row here when it is added, and a new line in the [log](#coming-and-going).

**Still being measured (2027-01-01):** Whisper medium and large-v3, Parakeet TDT v2 and CTC, SenseVoice, Paraformer and the Cohere 2B.

**Times and memory are provisional:** Ryzen 7 5700G, processor only, one run each, ours and C++ in turn, other programs running. Time is the whole program with loading. Differences below about 15% mean little.

## English: 40 people reading

One recording of each of the 40 readers of LibriSpeech test-clean, joined: 483 s, 1,226 words, real people, clear sound. **This is the ranking.** Words off are words left out, added and written wrong.

| # | Model | Stored in | Words off, ours | Words off, C++ | Time, ours | Time, C++ | Who is faster | C++ program |
|---|---|---|---|---|---|---|---|---|
| 1 | Cohere Transcribe 2 Nano | 16 bits | 1.7% (21) | 1.7% (21) | 24.5 s | 31.4 s | **ours, 1.3 times** | audio.cpp |
| 2 | Whisper small | 16 bits | 3.8% (46) | 3.6% (44) | 48.0 s | 91.7 s | **ours, 1.9 times** | CrispASR |
| 3 | Whisper base | 16 bits | 5.3% (65) | 5.1% (63) | 14.1 s | 26.1 s | **ours, 1.9 times** | CrispASR |
| 4 | Parakeet TDT 0.6B v3 | 4 bits | 6.2% (76) | 7.6% (93) | 26.0 s | 75.1 s | **ours, 2.9 times** | CrispASR |
| 5 | Citrinet 256 | 8 bits | 7.1% (87) | 7.1% (87) | 8.2 s | 4.8 s | C++, 1.7 times | audio.cpp |
| 6 | Whisper tiny | 16 bits | 7.3% (89) | 10.2% (125) | 8.4 s | 13.6 s | **ours, 1.6 times** | CrispASR |

## A harder one: six people in a meeting

644 s, 1,992 words, six synthetic voices. Every fifth turn starts before the last one has ended, so some words can hardly be heard. It has only 20 different sentences, which come back again and again. That is not how people talk, and it may count against Whisper, which treats repeated words as a sign that it has gone wrong (not tested). So this is a second look, not the ranking.

| Model | Words off, ours | Words off, C++ | Left out, ours and C++ | Time, ours | Time, C++ | Memory, ours | Memory, C++ |
|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2 Nano | 2.4% (48) | 2.4% (48) | 41 and 41 | 31.6 s | 43.8 s | 1.7 GB | 1.4 GB |
| Parakeet TDT 0.6B v3 | 3.6% (71) | 3.0% (60) | 58 and 48 | 34.4 s | 75.3 s | 1.6 GB | 1.8 GB |
| Whisper small | 4.0% (80) | 4.5% (89) | 70 and 67 | 58.2 s | 123.0 s | 1.5 GB | 0.8 GB |
| Whisper base | 6.2% (124) | 5.3% (105) | 85 and 87 | 19.4 s | 34.7 s | 0.8 GB | 0.4 GB |
| Whisper tiny | 11.0% (219) | 16.6% (331) | 114 and 135 | 13.1 s | 18.8 s | 0.5 GB | 0.3 GB |
| Citrinet 256 | 16.0% (318) | 15.9% (317) | 209 and 208 | 11.5 s | 6.1 s | 0.5 GB | 0.5 GB |

## What goes in, what comes out

Every model takes a WAV file; other sample rates are turned into 16 kHz and stereo into one channel. "Longest piece" is what the model hears at once; longer recordings are cut by us.

| Model | File | Languages | Language | Longest piece | Text | Times | To English | On the server |
|---|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2 Nano | 0.91 GB | 14 | named, or found by itself (it does not say which) | 35 s, cut at quiet places | capitals and punctuation | each word | no | `cohere-transcribe-2-nano` |
| Cohere Transcribe 2 (2B) | 4.3 GB | 14 | the same | the same | the same | each word | no | no |
| Whisper tiny, base, small, medium, large-v3 | 0.08, 0.15, 0.49, 1.5, 3.1 GB | 100 | named; English if not | 30 s, moved on to the end of the last sentence | capitals and punctuation | each sentence | yes | `whisper-base` |
| Parakeet TDT 0.6B v3 | 0.42 GB | 25 European | found by itself | 30 s, cut at quiet places | capitals and punctuation | each word | no | `parakeet-v3` |
| Parakeet TDT 0.6B v2 | 0.40 GB | English | - | the same | capitals and punctuation | each word | no | no |
| Parakeet CTC 0.6B | 0.38 GB | English | - | the same | small letters only | each word | no | no |
| Citrinet 256 | 0.04 GB | English | - | everything at once | small letters only | none | no | no |
| SenseVoice Small | 0.24 GB | Chinese, English, Japanese, Korean, Cantonese | named, or found and said | everything at once | small letters only | none | no | no |
| Paraformer zh small | 0.08 GB | Chinese, some English | - | everything at once | no punctuation | none | no | no |
| Voxtral Mini 4B Realtime | 8.9 GB | 13 | found by itself | everything at once | capitals and punctuation | none | no | no |

- **Speaker names** (`--speakers`, and `speakers=true` on the server) work with every model that gives times; word times place them best.
- **Streaming** on the server: Whisper writes as the sound comes in; the others read the whole recording first and then send the words.

## Which one to take

| For | Take |
|---|---|
| The fewest mistakes | Cohere Transcribe 2 Nano |
| The quickest good text, and little memory | Whisper base |
| A language that Cohere does not know, or a translation into English | Whisper small or larger |
| One of 25 European languages without naming it | Parakeet TDT v3 |

## What the board shows

- [x] **Citrinet was slower than in C++**, 1.7 to 1.9 times, the only one on the board. Since later on 2027-01-01 it is about four times as fast; the tables above still show the times of before and are measured again with the last models.
- [ ] **Whisper takes about twice the memory of the C++ program.**
- [ ] **Parakeet v3 leaves out whole sentences when several people follow each other in one piece**, in both programs, at different places. Ours lost two sentences on the readers; each comes out whole when its recording is read alone. To try: shorter pieces.
- Whisper also leaves out sentences where two people talk at once, in both programs.

## Not on the board yet

| Model | Why |
|---|---|
| Voxtral Mini 4B Realtime | runs (`stt -m voxtral`), about two seconds of work for one of sound: 30 to 40 minutes for both recordings, to be measured |
| Qwen3-ASR 0.6B, Nemotron 3.5 ASR, VibeVoice ASR | work in the library and its tests ([status](../../STATUS.md)), but have no command and are not on the server |
| Wav2Vec2, Fun-ASR-Nano | the same; Fun-ASR-Nano has no status row either |
| Whisper large-v3-turbo | its file is not on this machine |

## Coming and going

| Date | What |
|---|---|
| 2027-01-01 | The board begins. New: Cohere Transcribe 2 Nano. The 2B was checked as well: 28 of the makers' 28 texts and 941 of 942 word times (one is off by 0.09 s), with the same code |

## How it is measured

[`scripts/bench-transcription.ps1`](../../../scripts/bench-transcription.ps1) runs every model on every recording, ours and C++ in turn, and adds a line to a results file for each.

- **Both texts are written the same way first:** small letters, no punctuation, numbers and short forms in full, British and American spelling alike.
- **The readers:** [LibriSpeech](https://www.openslr.org/12) test-clean, the first recording of 8 to 20 seconds of each reader, in the order of their numbers, with 0.7 s of silence after each.
- **The meeting** was made with ZONOS3 Mini, so its words and turns are known exactly. Both recordings are kept outside the repository.
- **Ours:** the native build that users download, `stingray stt -l en`, at its defaults.
- **C++:** audio.cpp `4b3ff2cc` (31 December 2026) and CrispASR 0.8.29 (`75cfae3a`), the processor with 8 threads, otherwise at their defaults, with the same model file. Cohere alone differs: ours reads the makers' file and audio.cpp its own GGUF, both in the same 16 bits.
- A model was on the web long before the readers' recordings came here: some may have learned from them.
