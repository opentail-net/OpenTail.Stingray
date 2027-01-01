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
- [ ] 4. Phonon-2. First: `src/community_models/parakeet_tdt/routing.cpp:46-49` and how the listed words change the search. The word list could then serve Parakeet too.
- [ ] 5. VibeVoice ASR, streaming.
- [ ] 6. VibeVoice ASR BitNet.
- [ ] 7. NeuTTS Mini 1. The voice encoder for copying a voice was refused by Hugging Face (error 401, 2027-01-01); the model itself is here.
- [ ] 8. VoxCPM 1.
- [ ] 9. Kale TTS 1 Base.
- [ ] 10. NVIDIA Conformer-CTC Small.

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
