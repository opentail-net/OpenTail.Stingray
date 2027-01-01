# Five popular speech models: port plan

Owner, 2027-01-01: "we need a plan to add cover for all these", then "I want the new models to be added more at this stage. Do that first." All five run (2027-01-01); ticked boxes are done, the open ones are extras. Why these five: [what audio.cpp covers beside us](2027-01-01-audio-cpp-coverage.md).

Facts come from the models' own pages and files on Hugging Face and from the source of audio.cpp at `4b3ff2cc`, all read on 2027-01-01. What was not checked is marked *to verify*.

> **English is what counts (owner, 2027-01-01):** "I don't care so much about multilanguage support. Just English is ok. Existing languages are fine to keep." So each model is built and checked in English. A language that comes free with the model stays, marked as not checked; none gets text preparation of its own.

## The order, and why

| # | Model | What we gain | New work | Download for the port |
|---|---|---|---|---|
| 1 | **Chatterbox, the original** (multilingual v3) | the most used voice we lack (4.7 million downloads a month); 23 languages; voice copying | medium: the sound half is largely our Turbo code | 3.2 GB (`t3_mtl23ls_v3` 2.14, `s3gen_v3` 1.06, `ve` 0.006) |
| 2 | **ZONOS3 Mini** | speech in 43 languages, voice copying | large: the most parts that we do not have | 1.2 GB (backbone 0.66, decoder 0.45, speaker 0.05) |
| 3 | **Supertonic 3** | small, fast speech in 31 languages, 10 voices | small: four networks of ordinary layers | 0.4 GB (ONNX), or 0.19 GB in 8 bits |
| 4 | **Nemotron 3 Diarization** | who speaks when, for up to 8 people, beside any transcriber | small network; the speaker memory is the hard part | 0.4 GB, or 0.1 GB in 8 bits |
| 5 | **Cohere Transcribe 2.0**, Nano first, then 2B | speech to text in 14 languages with word times | medium: a Conformer and a small decoder | 0.9 GB (Nano), 4.3 GB (2B) |

The order is the owner's (2027-01-01); the sections below keep the numbers they were written with. They come after the [speed list](../00-current-work.md).

One model at a time, each finished (checked, wired, timed, tidied) before the next. No model needs another one.

**Disk:** F: has 8 GB free and C: 31 GB (2027-01-01). All five with Cohere Nano are about 6 GB; the 2B needs 4.3 GB more. Download one model at a time to `F:\_models`, and look at the free space first.

## Contracts this must satisfy

**A voice (1, 3, 5)** is an `ITextToSpeechPipeline`:

- [ ] `Generate` gives the samples and their own sample rate; empty text gives no samples; it writes `OutputPath` when asked. The same `Seed` gives the same sound.
- [ ] `GenerateStreamAsync` yields sentence by sentence through `TtsStreamingHelper` and stops when cancelled. Text longer than the model can take is cut with `SplitToFit`, never silently dropped.
- [ ] `TtsEngines`: name, other names, `HonorsSeed`.
- [ ] `TtsEngineCatalog.For`: what the voice accepts (named voices, speed, seed, reference clip, instructions). The server refuses what is not listed, so the row must match what the code reads.
- [ ] `TtsEngineRegistry` and `ServerEnvironmentOverrides`: `STINGRAY_TTS_<NAME>` and `_AUX`, with `KnownEnvironmentVariables`, `EnvironmentVariableClasses` and the inventory page (tests compare them).
- [ ] `TtsCommand`: the model search, the engine switch and the help text, with the option inventory page.
- [x] `--language` (done with Chatterbox): `AudioGenerationRequest` had no language. Chatterbox, Supertonic and ZONOS3 need one: add `string? Language`, null for the engine's default, and refuse it at the server for engines that do not read it.

**A transcriber (4)** is an `ISpeechToTextPipeline`:

- [ ] `Transcribe` fills text, segments, and times only when `EnableTimestamps` is set; `Cancellation` is honoured between pieces; `Language` null means detect.
- [ ] `TranscribeStreamAsync` gives segments while sound arrives.
- [ ] `SttCommand`, the server's transcription route and all its formats (json, text, srt, verbose_json, vtt).

**Diarization (2)**, built on 2027-01-01:

- [x] `ISpeakerDiarizer`: samples in, a list of turns out (start, end, speaker number, overlaps allowed). It stays separate from the transcribers, so that it works with every one of them.
- [x] `SpeechSegment` gets `string? Speaker`, null when nobody asked. A segment gets the speaker who talks longest within it, or else the nearest within half a second (`SpeakerNames`).
- [x] CLI `stingray diarize`, and `--speakers` for `stt` and `transcribe`; server `speakers=true` for `json` and `verbose_json`. The other formats and `stream` refuse it.

## The same steps for each model

1. Download, then list the tensors. Every tensor in the file must be read or named as unused.
2. Port one stage at a time. Each stage is compared with the reference's numbers before the next one is written.
3. Check the whole: same words by Whisper for a voice, same text as the reference for a transcriber.
4. Wire the command line, the server and the samples, with tests that need no model for the plain logic.
5. Speed pass: time every stage against audio.cpp's on the same sentences, and remove what stands out. Report memory too.
6. DRY pass into `Primitives/`, then the checks again.
7. STATUS row, guide, and the C++ time in [our voices against the C++ programs](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md).

**References:** audio.cpp at `4b3ff2cc`, built for the processor on this machine, and the makers' own code. Numbers per stage come from the makers' code, run outside the repository; no new Python scripts in the repo. Until a real checkpoint matches an independent reference, a model stays "ported, not verified" and is not advertised (project rule 14).

**Files we can already read:** safetensors, ONNX weights, GGUF, and audio.cpp's own packed GGUF (`AudioCppPackedTensorSource`), which gives ready 8-bit files for 1 to 4.

## 1. Chatterbox, the original

What it is: text goes to a Llama-shaped network of 30 layers, 1024 wide, 503 million values, that writes sound tokens (8,194 kinds). A second network turns them into a spectrogram and a third one into sound. It reads a voice from a clip.

| Part | Have we got it? |
|---|---|
| Text network T3 (30 Llama layers, learned positions, two rows at once for guidance 0.5) | the layers yes (our `ForwardPass`), the input and the guidance no |
| Voice condition: speaker vector, 32-query perceiver, emotion strength | no, small |
| Speech encoder and spectrogram network, 10 steps with guidance 0.7 | yes, from CosyVoice 2: `CosyVoiceFlowWeights`, `CosyVoiceCfmDecoder`. The tensor names are the same after the prefix `flow.` |
| Sound network HiFT | yes, `CosyVoiceHiftWeights`, prefix `mel2wav.` |
| Voice encoder `ve` (1.4 million values, LSTM) | `LstmKernels` yes, the model no |
| CAM++ speaker vector and the speech tokenizer (118 million values) | only through ONNX Runtime for CosyVoice; here the weights are in `s3gen_v3`, so they need our own code |
| Text: 2,454 kinds of token, a language tag; Chinese through a Cangjie table, Korean split into letters. For Japanese (kanji to hiragana), Hebrew (vowel signs) and Russian (stress marks) the maker uses other packages, and goes on without them when they are missing | no |

- [x] 1.1 T3 with the built-in voice (`conds.pt`). With sampling off it writes the maker's own tokens, all 79 of an English sentence and all 69 of a French one (`ChatterboxMultilingualTests`, against the maker's Python code). Those two run at the file's full precision. By default the layers are kept in 8 bits: 0.74% and 0.79% of the chance moves to another token, on 104 German and 142 English tokens.
- [x] 1.2 The spectrogram network's 10 steps with guidance. With the same tokens and noise the spectrogram differs from audio.cpp's by 6.3e-4 of its size.
- [x] 1.3 Whole sentences, in the command line and through the server, English first. All 23 languages speak; the result of one sentence each is under 1.5.
- [x] 1.4 Voice copying, each part against the maker's code on the same clip: both speaker vectors have cosine 1.000000 (rounded to six places), and 70 of 70 and 69 of 69 speech tokens are the same. With our own resampler in front, 0.999975 or better and 68 of 70: the maker uses soxr, which we do not have. audio.cpp is further from the maker here (0.971 for the voice encoder, 47 of 70 tokens).
  - **Two faults of our own came out, and both are fixed:** the shared resampler had no filter when it lowered a rate, so that sound above the new limit came back as false tones (a 10 kHz tone at full strength, going from 24 to 16 kHz). Every recogniser and every copied voice that gets 24, 44.1 or 48 kHz went through it. And the CAM++ spectrogram had its floor at 1e-10 where the maker has 1.19e-7 (cosine 0.983 before), for CosyVoice 2 and 3 as well.
  - [ ] CosyVoice can now drop ONNX Runtime for the same two parts.
- [x] 1.5 The other languages, one sentence each (heard by Whisper medium, built-in voice, one to three seeds). Word for word in at least one clip: German, English, Spanish, French, Italian, Korean, Dutch, Norwegian, Portuguese, Russian, Turkish, Chinese. A word or two off: Polish, Swedish, Greek, Hindi. Several words run together: Swahili. Japanese is right by ear of the recogniser, which writes it in kanji, so it has no score.
  Weak: Finnish, Danish, Hebrew, Arabic. audio.cpp with the same files and the same copied voice is no better in Finnish (21% of the letters wrong, ours 12%) and Danish (14%, ours 12%); it refuses Hebrew, and Arabic was not compared. Malay was nearly right in two clips and wrong in the third, and with a copied English voice wrong in 2 of 3. No further language work (owner, above).
- [x] 1.6 The maker's guard against repeated or cut-off endings is **not** in our version, because the maker took it out with version 3 (`3f35dfc8`, 2026-05-01), lowered the repetition penalty from 2.0 to 1.2, and cuts off the last speech token's sound (40 ms of noise). We do the same. It was built and compared first: over 15 pairs (Whisper medium, UTMOS out of 5) the maker's present settings gave 13 clips word for word and 4.38, the old guard with penalty 2.0 gave 14 and 4.29.
- [x] 1.7 Turbo differed from the maker's code in two places, found while reading for this port. Both are fixed: 19 of 19 clips word for word (18 before), UTMOS 4.25 (3.61 before), 0.85 to 1.0 s of work per second of speech (1.2 to 1.3 before). What was wrong:
  - its two steps use one pass each and no guidance (`basic_euler`); ours takes two passes a step and adds guidance 0.7, so that stage does twice the work;
  - the speech encoder uses relative positions (length 2T-1, shifted); ours gives it absolute ones. CosyVoice 2 had the same fault, corrected in `812220ed`.
- [x] 1.8 Speed and memory: the text network in 8 bits and both guided rows in one pass (34 to 22 ms a token). 1.87 to 1.94 s of work per second of speech and 2.5 GB, audio.cpp 4.33 to 4.52 and 6.0 GB (three runs each in turn, same files, same copied clip of 2.8 s); with a clip of 11 s 2.8 to 3.0 and 5.6 to 5.7. Short sentences in the built-in voice take 3.3, because its ten seconds go through every pass. The spectrogram takes about two thirds of the time; its feed-forward and attention matrices read as one packed piece might save another 10 to 15%, not tried.
- [x] 1.9 CosyVoice 2, which shares the parts that were changed: words level, UTMOS 4.50 (4.53 before), likeness to the clip level (three pairs).

Risks: two rows a token make it slower than Turbo, perhaps twice in that half. Known beforehand, not a fault.

## 2. Nemotron 3 Diarization

What it is: a 128-band spectrogram, 8 frames stacked, a transformer with 31 layers (512 wide, 8 heads, rotary positions, 98 million values), then a small head that gives for each 10 ms how likely each of 8 speakers is talking. Long recordings go in pieces, with a memory of 264 frames that keeps the best examples of each speaker.

| Part | Have we got it? |
|---|---|
| NeMo spectrogram | yes, for Parakeet and Nemotron ASR (the settings *to verify*) |
| Transformer with rotary positions | the pieces yes |
| Upsampling and head | small, new |
| Speaker memory (scores, silence frames, choosing what to keep) | no: about 460 lines in audio.cpp, all rules and order |

- [x] 2.1 Network on the reference's own 24 pieces: cosine 0.999998 or better, no chance differs by more than 0.013. The spectrogram agrees to 9 millionths. audio.cpp rounds the input of each product to bfloat16 and we do not; with and without that rounding our turns are the same, all 56,295 stretches of 10 ms.
- [x] 2.2 Speaker memory over the 24 pieces: identical after each, value for value.
- [x] 2.3 Turns: 99.8% of the speaking time is the same as audio.cpp's (222 turns, 216). Almost all of the difference is in two of the 24 pieces, where a chance stays close to one half for a few seconds. Up to the sixth piece our chances differ from its by at most 0.007; there two candidates for the speaker memory score almost the same, each program keeps another one, and the chances drift apart (0.07 at most up to the 19th piece, 0.35 after it). Of the 166 stretches of 10 ms that change sides, 162 are within 0.05 of one half.
- [x] 2.4 Check against known turns: a meeting of 644 s put together from six synthetic voices, 150 turns, some overlapping. Error 7.2% (missed 4.3, false 1.3, wrong person 1.6), audio.cpp 7.1% (4.5, 1.3, 1.3). 10.7 to 11.3 s, audio.cpp 16.1 to 17.3 s (three runs each in turn, provisional), 0.80 and 0.76 GB.
- [ ] 2.4b The same on a recording of real people with known turns. None is at hand.
- [x] 2.5 Together with Parakeet v3: of 1,935 words 1,878 went to the right person, 48 to another (most of them in three sentences that the model gives to someone else) and 9, at the edge of a turn, to nobody; these now go to the nearest speaker. Whisper gives longer segments and was not scored.
- [x] 2.6 One spectrogram (`SpectralKernels.LogMel`) for Parakeet, Nemotron ASR and this model. Parakeet's text of the meeting is the same as before, 1,935 words.

Risk: a small difference in the memory grows over a long recording, so short clips prove little. The check needs at least ten minutes.

## 3. Supertonic 3

What it is: four networks in ONNX files: how long (3.7 MB), the text (36 MB), the sound in 8 flow steps (257 MB) and the sound itself (101 MB). Voices are small files (M1 to M5, F1 to F5). Text goes in as characters, so it needs no pronunciation dictionary.

| Part | Have we got it? |
|---|---|
| Reading weights from ONNX without ONNX Runtime | yes, as for Piper and MeloTTS |
| ConvNeXt blocks, attention, flow steps | similar parts in F5-TTS, Vocos and VITS |
| Character table, language tags, speed | no, small |

- [x] 3.1 The four networks against the makers' ONNX files, two sentences, voices F1 and M3, each network given the reference's own input: length 2.1154456 s against 2.1154454 and 7.1305957 against 7.1305943; text 119.6 and 120.2 dB; each of the 8 flow steps 101 to 130 dB; sound 105.6 and 102.6 dB. All four in a row, from text to sound: 97.7 and 81.7 dB. A part of the recording is kept as a test fixture (`supertonic3-onnx.bin`), so the tests need neither the ONNX files nor ONNX Runtime.
- [x] 3.2 English (Whisper base and UTMOS, 24 clips each: four texts, voices F1 and M3, three seeds): 21 exact and 3 of 1,146 words off, score 4.45 (F1) and 4.38 (M3); audio.cpp 20 exact, 4 off, 4.49 and 4.35. Four more clips through the server, all exact.
  - The first count had F1 lose "In the evening the" in every long clip. That was Whisper, not the voice: with `--no-timestamps` our recogniser steps a full 30 s at a time and can lose the words on the edge. In its usual mode, which goes on from the last finished sentence, it hears them all.
  - [ ] `stingray transcribe --no-timestamps` could work with timestamps and only leave them out of the answer, so that it no longer loses words at 30 s. To be checked against the original's behaviour first.
- [x] 3.3 Speed, provisional (the computer was busy; ours and audio.cpp in turn): 0.07 to 0.16 s of work per second of speech in the native build, audio.cpp 0.12 to 0.17 ([table](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md)). Memory 1.0 to 0.52 GB with the same sound bit for bit: the weights are packed straight from the file instead of through two copies, and the 60 MB of sample recordings in the file are no longer read (that helps every packed audio.cpp file).
- [x] 3.4 Long text in pieces of at most 300 letters with 0.3 s between them, as the makers do; 8 steps by default, `--nfe` changes it.

Only the ten voices are published, so no voice copying.

## 4. Cohere Transcribe 2.0

What it is: a 128-band spectrogram, a Conformer (24 layers, 768 wide in Nano, rotary positions, normalised queries and keys), and a decoder of 4 layers that looks at it and writes text (16,384 kinds of token). Two small heads give the time of each word.

| Part | Have we got it? |
|---|---|
| Spectrogram, subsampling by 8, convolution part | yes, for Parakeet and Nemotron ASR |
| Attention with rotary positions in a Conformer | built for it |
| Decoder with cross attention | as in Whisper, with rotary positions |
| Word times from the two heads, and the alignment | built for it |

**A very good reference:** the maker ships 28 clips, two for each of 14 languages, with the exact text and word times that the original gives, in both transcript modes.

- [x] 4.1 Nano (2027-01-01): every stage against audio.cpp on two clips, the encoder's result within 0.0006 (its largest value is 0.54), and the same 102 tokens.
- [x] 4.2 The 28 clips: 28 of 28 texts as published.
- [x] 4.3 Word times on the same clips: 953 of 953.
- [x] 4.4 Long recordings in pieces of up to 35 seconds, cut in quiet places: a meeting of 644 s gives the same text as audio.cpp. Without a language the model finds it itself and does not say which.
  - [ ] The "clean" writing mode is not offered: on the makers' clips it changes one of 28 texts, by a comma.
- [x] 4.7 On offer everywhere: `stingray setup`, `transcribe` and `stt`, and the server (whole, streamed, subtitles, speaker names, three requests at once). Its files have the names that every model uses (`config.json`), so a catalogue model can now have its own folder in the model home.
- [x] 4.8 Speed, provisional (the computer was busy; five runs each in turn): the 644 s in 30 to 33 s, once 47; audio.cpp 42 to 52. Peak memory 1.7 to 1.9 GB, audio.cpp 1.5. The weights go from the file to the kernels as they are, which took 2 s off the start and 0.25 GB off a short clip.
- [x] 4.9 Code that Parakeet, Nemotron ASR, Citrinet and MarbleNet had each for themselves is now shared with this model. Parakeet (four files) and Citrinet give the same text and times as the build before on three recordings; the real-file tests of all four pass.
- [x] 4.5 Stored in 8 bits (2027-01-01): a switch, not the default: 27 of 28 texts and 946 of 953 word times, 1.1 to 1.2 GB instead of 1.5 ([results](../4-performance/audio/2027-01-01-where-cpp-is-ahead-plan.md#2-more-memory-than-c)).
- [x] 4.6 The 2B model with the same code, a quick check only (owner, 2027-01-01): nothing had to change. 28 of the makers' 28 texts and 941 of 942 word times; one is off by 0.09 s. It is not in the catalogue; `stingray stt -m cohere --model-file <folder>` runs it.

Left out at first: hotwords, beam search.

## 5. ZONOS3 Mini

What it is: 11 layers, 1024 wide. Nine use Gated DeltaNet and two ordinary attention. Ten of them have a mixture of 64 experts, two at work. Each layer looks back at the results of all earlier ones. It writes 10 sound codes at a time, 15 times a second, and a decoder turns them into 44.1 kHz sound.

| Part | Have we got it? |
|---|---|
| Gated DeltaNet | yes, from Qwen4 (`GdnKernels`) |
| Experts, two of 64, in a narrower space | the routing yes, the narrowing no |
| Looking back over all earlier layers | no |
| Ten delayed codes, sampling with a repeat penalty over 96 steps | similar in Dia and Higgs |
| Decoder (inverse Fourier at several rates) | the transform yes, the network no |
| Speaker vector from a clip (45 MB) | no |
| Numbers and dates read aloud, by language | English yes |

- [x] 5.1 Backbone against audio.cpp (`4b3ff2cc`), which follows the maker's own C++ code. **With sampling off this model only repeats its code for silence**, so the first comparison, made that way, proved nothing and was thrown away. On two drawn sentences:
  - run freely, the likeliest code is the same in 605 of 660 and 887 of 970 cases; all but one of the others are within 2 points of chance; 3% of the chance moves;
  - the cause is audio.cpp's rounding of the inputs of its 8-bit and 4-bit products. With each layer given the reference's own input and ours rounded the same way, all 22 outputs agree to 0.02 to 0.68% (0.02 to 1.53% without) and the likeliest code to 658 of 660, with 0.07% of the chance moved. Ours keeps the exact inputs.
- [x] 5.2 Decoder from the reference's codes: 54.8 and 76.7 dB. Its two inverse Fourier sizes (736 and 2208) go through one matrix product for all columns, which NeuTTS and Bark (through Vocos) now use as well: 25 times closer to the exact sum than before (5e-9 against 1.2e-7), which changes their sound by at most 2 units of 32,768. The other voices compared with the build before (Kokoro, Piper, MeloTTS, MOSS Nano, the original Chatterbox, Orpheus, Kyutai, OmniVoice, VoxCPM2, Higgs) give the same file, bit for bit.
- [x] 5.3 Speech in ready voices (Whisper base and UTMOS, 9 clips each, three texts, three seeds): 7 exact and 5 of 219 words off, score 4.39; audio.cpp 5 exact, 12 off, 4.40. What is off comes after "The train leaves at six.": the model sometimes adds a word or two to so short a text, in both programs. Six long texts in pieces: 11 of 708 words off.
- [x] 5.4 Speaker vector from a clip: cosine 0.9999999 with audio.cpp's. Four clips in a copied voice, all exact.
- [x] 5.6 Speed: 0.17 to 0.25 s of work per second of speech in the native build, audio.cpp 0.23 to 0.28 ([table](../4-performance/audio/2027-01-01-voices-ours-and-cpp.md)); the first version took 0.41. The owner is content with it (2027-01-01). What helped: threads kept awake between rows (`SimdKernels.ForWriting`), all memory made once, codebooks drawn side by side, and sigmoid in place of `TensorPrimitives.Tanh`, which .NET works out one value at a time. Piper, MeloTTS, MMS-TTS, RVC and Kokoro still use that tanh: to be measured one by one later.
- 5.5 dropped: more languages (owner, above).

Left out: copying a voice through its codes as well (its encoder is a further 4 GB) and the small editing add-ons. This replaces item 19 of the [llama.cpp port wave plan](2026-11-28-llama-cpp-port-wave-plan.md).

## Decisions for the owner

- [x] The order: Chatterbox, ZONOS3 Mini, Supertonic 3, Nemotron 3 Diarization, Cohere Transcribe 2, after the speed list (2027-01-01).
- [x] Cohere: Nano, and the 2B as a quick check only (2027-01-01).
