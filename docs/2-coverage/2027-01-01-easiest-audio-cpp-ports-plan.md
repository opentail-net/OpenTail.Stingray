# The easiest models to bring over from audio.cpp

Asked for by the owner on 2027-01-01: which models of audio.cpp are nearly the same as one we already run? This is step 4 of [the current work](../00-current-work.md), before the TensorSharp models.

Source: audio.cpp at `4b3ff2cc`, read only; nothing was built or run for this list. Downloads (30 days) and likes are from Hugging Face on 2027-01-01. "Checked" means that the claim was read a second time in both code bases or in the model's own files. The whole list of models that audio.cpp has and we don't is in the [coverage page](2027-01-01-audio-cpp-coverage.md).

- **A**: the same network with other weights. **B**: the same network with one or two small differences. **C**: one part is new.

## In order

| | Model | What it does | We already run | Kind | What is new to write | Downloads / likes | Licence | Checked |
|---|---|---|---|---|---|---|---|---|
| 1 | **Maya1** (3B) | English voice made from a description, with emotion tags | Orpheus | A to B | The prompt (`<description="..."> text`) and other sampling defaults. The network has Orpheus's sizes (3,072 wide, 28 layers), the sound codes and codec are the same, and GGUF files exist | 11,605 / 949 | Apache-2.0 | yes |
| 2 | **Kitten TTS Mini 0.8** | Small English voice, 8 speakers | Kokoro | B | A reader for its file and voices; two blocks a stage in the decoder instead of three; sizes that our Kokoro decoder has written into the code (512) must come from the file | 71,927 / 167 | Apache-2.0 | partly |
| 3 | **Smart Turn v3** | Hears whether a speaker has finished, from the last 8 seconds | Whisper tiny's encoder | B, a new kind | A pooling head of two layers, padding on the left, an entry point for it | not counted / 233 | BSD-2 | partly |
| 4 | **Phonon-2** | English speech to text with a list of expected words | Parakeet TDT | B | Favouring the listed words; streaming by phrase | 2,170 / 386 | CC-BY-4.0 | no |
| 5 | **VibeVoice ASR, streaming** (7B, 1.5B) | Speech to text while it is spoken | VibeVoice ASR | B | The state between pieces of sound | not read | MIT | no |
| 6 | **VibeVoice ASR BitNet** | The same in very small weights | VibeVoice ASR | C | Weights of three values (-1, 0, 1) and the kernels for them | 69,793 / 215 | MIT | no |
| 7 | **NeuTTS Mini 1** | Voice in 9 languages, English among them | NeuTTS 2E | B | Its 512-wide voice frames and a 96-wide inner path | 24,637 / 1,040 | other | no |
| 8 | **VoxCPM 1** (0.5B) | Voice, 16 kHz | VoxCPM2 | B | The 16 kHz sound decoder | 5,159 / 652 | Apache-2.0 | no |
| 9 | **Kale TTS 1 Base** | English voice, 10 speakers | Kokoro | A | A converter and the list of voices | 212 / 7 | Apache-2.0 | yes |
| 10 | **NVIDIA Conformer-CTC Small** | English speech to text | Parakeet CTC | B | An older front end (four times smaller instead of eight) | 2,006 / 10 | CC-BY-4.0 | no |

The last two are cheap but hardly anybody uses them, so they come last.

## Steps

For every model: read its own config and tensor names first; match the reference step by step; then the words (a recogniser reads the voice, or the error count on the known recordings); one fair timing against audio.cpp; a test on the real files; the coverage page, STATUS and, for a recogniser, the [leaderboard](../4-performance/audio/transcription-leaderboard.md).

- [x] 1. **Maya1** (2027-01-01): `-e maya1`, `Maya1Pipeline`. The ids of a prompt are those of llama.cpp; of 84 sound tokens of llama.cpp, 78 are also our likeliest, and the other six are at most 0.08 behind ours (near ties). Both test sentences with two seeds word for word, as with audio.cpp. 7.2 to 7.8 s of work for a second of speech with 4-bit weights (the other runs had a build beside them), audio.cpp 12.3 to 13.5 with the 8-bit weights that it offers.
- [x] 2. **Kitten TTS Mini 0.8** (2027-01-01): `-e kitten`, `KittenPipeline`, on Kokoro's network. Against the makers' ONNX file, with its 8-bit operators in floating point: text encoder within 0.00005 of 18, all 78 lengths the same, pitch within 0.0001 of 168, finished sound 0.9986 alike (its random noise is the rest). All eight voices on three texts: 24 of 24 clips word for word. eSpeak is not needed: `EspeakEnglish` writes its phonemes from our dictionary.
  - Found on the way: audio.cpp's version doubles the inner frequencies of the last step and starts the overtones at random places, which the makers' network does not; ours follows the makers.
  - Speed, in turn with audio.cpp: 9.6 s of speech in 1.6 to 1.9 s against 2.4 to 2.7 (one of its runs 4.2), 3.0 s in 0.72 to 0.78 s against 0.78 to 0.91.
  - **Kokoro gained from it, with the same samples to the last bit**: a short sentence 1.00 to 1.05 s before, 0.69 to 0.71 after; 7.4 s of speech 2.07 to 2.13 before, 1.82 to 1.83 after. The layers of the sound part are packed once (`PackedConv1d`) and not in every call, the harmonics are worked out side by side, and the dictionary turns a word into sounds only when it is asked for. A remark in the dictionary ("# place, danish") is no longer pronounced, which also helps Piper and MeloTTS.
- [x] 3. **Smart Turn v3.2** (2027-01-01): `SmartTurn` on Whisper's encoder. Two clips cut off at six places each: within 0.002 of the makers' network with the 32-bit weights. Their published 8-bit file is far from its own 32-bit weights at some cuts (0.75 against 0.08), so we use the 32-bit file (32 MB). An answer takes about 0.1 s on a busy processor. It serves the [voice chat](../guides/voice-chat.md) as `semantic_vad`: a finished sentence is answered after 0.2 s of silence and not 0.5, and a pause in the middle of one is waited for. No command of its own, and not timed against audio.cpp.
- [x] 4. **Phonon-2** (2027-01-01): `transcribe -m phonon-2`, `stt -m phonon-2` and the server, on the Parakeet engine without new network code. CrispASR's file (`phonon2-q8_0.gguf`), because audio.cpp's holds the same model in another layout. Four clips word for word as in CrispASR.
  - In turn with CrispASR: 40 readers 20 words off of 1,226 in 37.2 s against 24 in 70.5 s; the meeting 92 of 1,992 in 54.6 s against 76 in 105.5 s. audio.cpp stops at both ("Conformer position limit exceeded").
  - **Its 8-bit weights stay in 8 bits now**, for every Q8_0 layer of the Parakeet engine: 3.53 GB before and 1.92 after on the meeting, with the same words, 52.9 s before and 54.6 after.
  - **Expected words** (`--words`, `hotwords` on the server), for Parakeet TDT too: audio.cpp's rule, with a bonus of 3 instead of 2. With six misheard names, 2 put none right in Phonon-2 and two in Parakeet v3; 3 put two right in both; at 4 Parakeet v3 heard a name nobody said and repeated a word after it. 25 names that never came, in the meeting: 33 places differ from the true text at 2 and 34 at 5, 31 without (Phonon-2).
  - Found on the way: **SenseVoice and Paraformer read a recording of any length in one go** and lost most of it. Cut at quiet places like Parakeet: SenseVoice 182 words off before and 42 after on the readers (125 s before, 26 after), 1,446 and 402 on the meeting (237 and 40 s); Paraformer, a Chinese model, 1,113 and 307 (47 and 8 s), 1,682 and 320 (81 and 18 s). Memory 2.5 to 6.9 GB before, 0.3 to 0.5 after.
- [x] 5. **VibeVoice ASR, streaming, 1.5B** (2027-01-01): `stt -m vibevoice`, `VibeVoiceAsrPipeline`. It hears 3.5 s every 2.9 s, keeps all that it has heard and written, and says who speaks. The same class now runs the 7B that hears everything first; the file says which one it is. Measured: 36 of 1,226 words off on the readers in 266 s, 45 of 1,992 on the meeting in 410 s (the best of all), 6.9 GB.
  - **The sound encoder is twice as fast**, for the three recognisers and the VibeVoice voices: a thread takes some times through a whole block, where each step went over the whole recording before. 10 s of sound through both encoders: 3.0 s before, 1.4 after. The new block is checked against plain loops, whole and in pieces; 50 tests of the voices on their real files pass.
  - Not run: the 7B streaming model (not on this machine). Not on the server.
- [x] 6. **VibeVoice ASR BitNet** (2027-01-01): `stt -m vibevoice-bitnet`, with CrispASR's file. Measured: 25 of 1,226 off in 126 s, 76 of 1,992 in 173 s, 3.3 GB. It gets 60 s at a time: of the whole meeting at once it wrote seven sentences. C++ times for both can wait (owner).
  - **A kernel for weights of three values** (TQ2_0): 18 times as fast as unpacking them, for a row of 1,536 by 8,960; a token takes 18 to 20 ms, 210 before. The older kernel gained nothing because it unpacked value by value. Any model in TQ2_0 gains from it.
  - Its file has no merge table, so that our tokenizer spelt the prompt letter by letter. `VocabularyMerges` works the merges out from the order of the vocabulary: all 151,387 of Qwen's own table, in place, in 0.1 s.
  - It gives the words alone, whichever way it is asked for times and speakers. Asked plainly, it makes the fewest mistakes.
  - The step that rounds a prompt to 8 bits (Q8_K) was a loop over single values; now eight at a time with the same bits, which also serves Q6_K and the other K types.
- [x] 7. **NeuTTS Mini 1** (2027-01-01): `-e neutts-mini`, `NeuTtsMiniPipeline`. Only one of the three files was refused by Hugging Face (error 401), and audio.cpp's packed file holds its content, so copying a voice works.
  - Against audio.cpp on the same input: the network's first answer 0.9999 alike, twelve frames 0.99993 to 0.99998, the finished sound 0.9999 or better in each second, the random numbers the same. With seed 42 both say a sentence in 93,600 samples. After that they part slowly, because audio.cpp also rounds the inputs of its products to 8 bits.
  - In turn with audio.cpp, three seeds, all 18 clips word for word: 1.6 to 1.8 s of speech in 0.37 to 0.39 s against 0.85 to 0.88; 6.1 to 7.0 s in 1.15 s against 1.79 to 1.89; 12.8 to 14.6 s in 2.37 to 2.47 s against 3.27 to 3.53.
  - Copied voices, one made and two human: word for word, pitch 224, 222 and 105 Hz where the recordings have 202, 222 and 96 (audio.cpp 209, 229 and 99); 1.4 to 2.0 s against 2.2 to 3.9.
  - Not here: Chinese, Japanese and Korean, whose writing has to become sounds first.
- [x] 8. **VoxCPM 1, 0.5B** (2027-01-01): `-e voxcpm` with its file, on the VoxCPM2 engine, which reads from the file which of the two it is. 16 kHz, 0.85 GB. New are the sizes out of `config.json`, sums where VoxCPM2 joins with weights, positions in the second network, and a left pad of 6 in the sound encoder.
  - With the same noise as audio.cpp the first 0.08 s of sound are 0.998 to 0.9998 alike; then the two drift apart, as with the other voices.
  - Three texts, three seeds: 8 of 9 clips word for word, 2 of 219 words off (one clip lost "at six"); audio.cpp 9 of 9. **Both often do not stop after a very short sentence** ("The train leaves at six.") and say it again, up to three times, so that 2 to 4 s of speech take 7 to 12 s.
  - In turn with audio.cpp, the native build: 5 to 7 s of speech 0.84 to 0.89 s of work a second against 1.35 to 1.44, 17 to 22 s of speech 0.88 to 0.91 against 1.28 to 1.52. Memory 2.3 GB against 2.7.
  - Copies a voice only together with the clip's words, like the reference; 92 of 92 words right in both programs. A described voice is refused: this model cannot do it.
  - Open: with the same noise a copied voice is 0.99 alike at first, 0.77 to 0.82 from 0.25 to 1.9 s, and 0.98 to 1.00 after that. Not explained; the words are the same.
  - **A mistake in VoxCPM2 found on the way**: the values between its two networks were rounded to 1,000 steps and not to the 9 that its file asks for. Fixed. 6 of 6 clips word for word after it, 4 of 4 before; the sound changes little.
- [x] 9. **Kale TTS 1 Base** (2027-01-01): `-e kale`, `KokoroPipeline.LoadPyTorch`, on Kokoro's network without new network code. The makers' PyTorch file and voices are read as they are, so other models made from Kokoro and published that way run too.
  - Every weight is in its place: 459 of 459, against our Kokoro file in 8 bits. The sound part is at least 0.99998 alike (cosine), the rest, which the makers trained further, at least 0.93.
  - Ten voices, three texts: 29 of 30 clips word for word, 2 of 730 words off (amy said "until the others" for "and tell the others").
  - 2.4 to 2.7 s of speech in 0.59 to 0.80 s, 7.7 to 8.7 s in 1.4 to 1.7 s. No C++ time: audio.cpp has only its two smaller relatives (tiny and nano), which have another sound part.
  - Not here: British reading for amy and jack.
- [x] 10. **NVIDIA Conformer-CTC Small** (2027-01-01): `stt -m conformer-ctc`, on the Parakeet engine, from NVIDIA's own `.nemo` file. New are the front end (two whole convolutions, a quarter of the frames) and the reader of such files.
  - Eight pieces of the readers' recording, 28 s each, the same words as audio.cpp in all eight.
  - Found on the way: our front end counted one more frame, at the very end of the sound, than NVIDIA's own code does. With it the small model made spelling mistakes ("tiian" for "titian"). The older Parakeet models keep that frame, as CrispASR does: without it v3 got 12 words better over both recordings, v2 20 and Phonon-2 16 worse, and CTC stayed the same.
  - Forty readers: 47 of 1,226 words off, audio.cpp 48, in 10.0 s against 11.4 s. The meeting: 163 of 1,992 against 158, in 8.5 s against 18.8 s. One run each, in turn. Memory 0.9 GB against 0.33 GB: not looked into yet.

## Looked at and left out

- **Cohere Transcribe 2.0 (2B)**: would be first, but it already runs here since 2027-01-01 with the code of the Nano.
- **ZONOS3 Small**: shares much with our ZONOS3 Mini, but has 61 billion parameters (its GGUF is 35.6 GB).
- **Pocket TTS** (Kyutai): audio.cpp runs it with the code of Gradium's Phonon. Our Phonon is not our own code: it calls a native library (`ptts_ffi`), so Pocket TTS needs a new network in C#, with the Mimi codec that we have. That would also give us a Phonon of our own. A good next step after this list, not an easy one.
- **Reverb-TTS**: a smaller OmniVoice, non-commercial licence.
- **Kitten TTS 2, Haru, GLM-TTS, Granite Speech 5, Kale Tiny and Nano, Sortformer v2.1**: look like a model that we have but are built differently.
- **Only Danish, Japanese, Russian or Chinese**: Hviske, Edda, Plapre, Haas, Irodori, GigaEdge, Index Echo (English is enough).
- **New kinds of work that share nothing with ours**: splitting a song into voice and instruments (RoFormer, Demucs), wake words. RoFormer brings two models with one network.

## Not looked at closely

LFM3-Audio 2B against our LFM3 sound path, Fluid Speech Pro (Parakeet TDT with one more block), Inflect Micro v2 against our Piper, Voxtral TTS, Voice Isolator, the Zipformer recognisers, the MOSS delay voices, `m5_tts` and some twenty smaller voices. They may hide another easy one; look again when this list is done.
