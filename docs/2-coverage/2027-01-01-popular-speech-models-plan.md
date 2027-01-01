# Five popular speech models: port plan

Owner, 2027-01-01: "we need a plan to add cover for all these", then "I want the new models to be added more at this stage. Do that first." Chatterbox is being built; ticked boxes are done, the rest is not built. Why these five: [what audio.cpp covers beside us](2027-01-01-audio-cpp-coverage.md).

Facts come from the models' own pages and files on Hugging Face and from the source of audio.cpp at `4b3ff2cc`, all read on 2027-01-01. What was not checked is marked *to verify*.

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
- [ ] `--language`: today's `AudioGenerationRequest` has no language. Chatterbox, Supertonic and ZONOS3 need one: add `string? Language`, null for the engine's default, and refuse it at the server for engines that do not read it.

**A transcriber (4)** is an `ISpeechToTextPipeline`:

- [ ] `Transcribe` fills text, segments, and times only when `EnableTimestamps` is set; `Cancellation` is honoured between pieces; `Language` null means detect.
- [ ] `TranscribeStreamAsync` gives segments while sound arrives.
- [ ] `SttCommand`, the server's transcription route and all its formats (json, text, srt, verbose_json, vtt).

**Diarization (2)** has no contract yet. Proposed:

- [ ] `ISpeakerDiarizer`: 16 kHz samples in, a list of turns out (start, end, speaker number, overlaps allowed). It stays separate from the transcribers, so that it works with every one of them.
- [ ] `SpeechSegment` gets `string? Speaker`, null when nobody asked. A segment gets the speaker who talks longest within it.
- [ ] CLI `stingray stt --speakers`, server `verbose_json` with a speaker for each segment; the other formats stay as they are unless it is asked for.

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

- [ ] 1.1 T3 with the built-in voice (`conds.pt`), English first. Tokens equal to the reference with sampling off.
- [ ] 1.2 The spectrogram network's 10 steps with guidance. Same tokens and noise give the same spectrogram.
- [ ] 1.3 First whole sentence, then the languages that need no special text preparation.
- [ ] 1.4 Voice copying: `ve`, CAM++, speech tokenizer, each against the reference. CosyVoice can then drop ONNX Runtime for the same two parts, if the results match.
- [ ] 1.5 Chinese, Japanese, Korean, Hebrew. A language is offered only after its words were checked.
- [ ] 1.6 The maker's guard against repeated or cut-off endings (`alignment_stream_analyzer.py`): it follows the text through three attention heads (layer 12 head 15, layer 13 head 11, layer 9 head 2), forbids the end before the text is said and forces it when the speech repeats. Our layers must hand out those three heads' weights.
- [ ] 1.7 Turbo differs from the maker's code in two places, found while reading for this port (2027-01-01). Fix both, compare the words and the time before and after:
  - its two steps use one pass each and no guidance (`basic_euler`); ours takes two passes a step and adds guidance 0.7, so that stage does twice the work;
  - the speech encoder uses relative positions (length 2T-1, shifted); ours gives it absolute ones. CosyVoice 2 had the same fault, corrected in `812220ed`.

Risks: two rows a token make it slower than Turbo, perhaps twice in that half. Known beforehand, not a fault.

## 2. Nemotron 3 Diarization

What it is: a 128-band spectrogram, 8 frames stacked, a transformer with 31 layers (512 wide, 8 heads, rotary positions, 98 million values), then a small head that gives for each 10 ms how likely each of 8 speakers is talking. Long recordings go in pieces, with a memory of 264 frames that keeps the best examples of each speaker.

| Part | Have we got it? |
|---|---|
| NeMo spectrogram | yes, for Parakeet and Nemotron ASR (the settings *to verify*) |
| Transformer with rotary positions | the pieces yes |
| Upsampling and head | small, new |
| Speaker memory (scores, silence frames, choosing what to keep) | no: about 460 lines in audio.cpp, all rules and order |

- [ ] 2.1 Network on one piece of sound: probabilities equal to the reference.
- [ ] 2.2 Speaker memory over many pieces, compared piece by piece: the kept frames must be the same ones.
- [ ] 2.3 Turns from probabilities (threshold 0.5, shortest turn, padding), and the contract above.
- [ ] 2.4 Real check: a recording of several people with known turns, and the error rate against audio.cpp's. The recording is *to choose*.
- [ ] 2.5 Together with Parakeet and Whisper: a transcript that says who spoke.

Risk: a small difference in the memory grows over a long recording, so short clips prove little. The check needs at least ten minutes.

## 3. Supertonic 3

What it is: four networks in ONNX files: how long (3.7 MB), the text (36 MB), the sound in 8 flow steps (257 MB) and the sound itself (101 MB). Voices are small files (M1 to M5, F1 to F5). Text goes in as characters, so it needs no pronunciation dictionary.

| Part | Have we got it? |
|---|---|
| Reading weights from ONNX without ONNX Runtime | yes, as for Piper and MeloTTS |
| ConvNeXt blocks, attention, flow steps | similar parts in F5-TTS, Vocos and VITS |
| Character table, language tags, speed | no, small |

- [ ] 3.1 The four networks, each against the original ONNX file run with ONNX Runtime in a test: an exact reference that we already have on board.
- [ ] 3.2 Whole sentences in English, then the other languages, words checked.
- [ ] 3.3 Speed pass. Aim: faster than the sound plays by a wide margin, and ahead of audio.cpp. This is the model where speed is the reason to have it.
- [ ] 3.4 Long text in pieces; 8 steps by default, `Steps` lets the caller choose.

Only the ten voices are published, so no voice copying.

## 4. Cohere Transcribe 2.0

What it is: a 128-band spectrogram, a Conformer (24 layers, 768 wide in Nano, rotary positions, normalised queries and keys), and a decoder of 4 layers that looks at it and writes text (16,384 kinds of token). Two small heads give the time of each word.

| Part | Have we got it? |
|---|---|
| Spectrogram, subsampling by 8, convolution part | yes, for Parakeet and Nemotron ASR |
| Attention with rotary positions in a Conformer | no: ours uses relative positions; small |
| Decoder with cross attention | as in Whisper, with rotary positions |
| Word times from the two heads, and the alignment | no: about 430 lines in audio.cpp |

**A very good reference:** the maker ships 28 clips, two for each of 14 languages, with the exact text and word times that the original gives, in both transcript modes.

- [ ] 4.1 Nano: encoder against the reference, then the decoder's tokens.
- [ ] 4.2 The 28 clips: the same text for every clip. Differences are listed one by one.
- [ ] 4.3 Word times on the same clips.
- [ ] 4.4 Long recordings in pieces of up to 35 seconds, cut in quiet places; language detection; the verbatim and clean modes.
- [ ] 4.5 Stored in 8 bits: text on the 28 clips again, speed and memory beside Parakeet and Whisper.
- [ ] 4.6 The 2B model with the same code, in 8 bits (2.4 GB).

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

- [ ] 5.1 Backbone against the maker's own C++ code (`Zyphra/ZONOS3`, `servers/ggml`), sampling off.
- [ ] 5.2 Decoder from known codes.
- [ ] 5.3 Speech with a ready speaker vector, English, words checked.
- [ ] 5.4 Speaker vector from a clip, so that it copies voices.
- [ ] 5.5 More languages, one by one.

Left out: copying a voice through its codes as well (its encoder is a further 4 GB) and the small editing add-ons. This replaces item 19 of the [llama.cpp port wave plan](2026-11-28-llama-cpp-port-wave-plan.md).

## Decisions for the owner

- [x] The order: Chatterbox, ZONOS3 Mini, Supertonic 3, Nemotron 3 Diarization, Cohere Transcribe 2, after the speed list (2027-01-01).
- [ ] Cohere: is Nano enough, or is the 2B wanted as well? Until told otherwise: Nano first, then the 2B.
