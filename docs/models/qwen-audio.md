# Qwen Audio Family (Qwen3-TTS & Qwen3-ASR)

[← Back to Architecture Cards](README.md)

Related: [whisper](whisper.md), [kokoro](kokoro.md), [xtts2](xtts2.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Alibaba Cloud (Qwen Team) |
| **Model Formats** | SafeTensors & GGUF |
| **Engine Implementations** | `OpenTail.Stingray.Audio.QwenTTS.QwenTtsPipeline`, `OpenTail.Stingray.Audio.QwenASR` |
| **Speech Generation (TTS)** | Qwen3-TTS 12Hz Base, CustomVoice presets and VoiceDesign style instructions |
| **Speech Recognition (ASR)** | Qwen3-ASR 0.6B / 1.7B and Qwen3-ForcedAligner (word timestamps) |
| **Output Sample Rate** | 24,000 Hz studio audio (TTS) / 16,000 Hz input (ASR) |
| **Status & Confidence** | See [verification by model](../STATUS.md). Qwen3-TTS real-weight smokes cover speech generation and basic intelligibility. Listening review remains open. |

---

## 1. Overview & Architectural Highlights

The Qwen Audio family includes models for speech generation, speech recognition and word-level alignment.

### Key Architectural Characteristics
* **Qwen3-TTS 12Hz:**
  * Uses a high-compression discrete neural audio codec operating at only 12 frames per second (12Hz), enabling fast autoregressive token generation.
  * The upstream architecture includes an ERes2NetV2 192-dimensional speaker encoder. Reference-audio cloning is outside Stingray's current Qwen3-TTS pipeline.
* **Qwen3-ASR (Speech-to-Text):**
  * Transformer encoder-decoder architecture handling diverse accents, background noise, and multi-speaker overlapping speech.
  * Parameter sizes from 0.6B up to 1.7B.
* **Qwen3-ForcedAligner:**
  * Computes frame-accurate phonetic and word boundary timestamps, essential for subtitle synchronization and audio karaoke timing.

---

## 2. Checkpoints & Recommended Models

| Model | Task | Parameters | Typical Size | Hugging Face Repository |
|---|---|---|---|---|
| **Qwen3-TTS-12Hz Base** | Voice synthesis | 0.6B talker | ~1.6 GB | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) |
| **Qwen3-ASR-0.6B** | Speech Recognition | 0.6B | ~1.2 GB | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) |
| **Qwen3-ASR-1.7B** | Speech Recognition | 1.7B | ~3.4 GB | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) |
| **Qwen3-ForcedAligner** | Word-Level Timestamps | 0.6B | ~1.2 GB | [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) |

---

## 3. Usage & Code Examples

### Qwen3-TTS variants

The Qwen TTS prompt path reads `qwen3-tts.model_type` and the optional CustomVoice speaker arrays from the talker GGUF. It supports the Base prompt, named CustomVoice speakers with optional style instructions, and VoiceDesign instructions. VoiceDesign uses the CLI `-v` value as its style description. For CustomVoice, `-v` selects a speaker from the model's embedded speaker table. Base takes neither option. The runtime supports 1024-wide 0.6B and 2048-wide 1.7B talkers with a 1024-wide code predictor. Both streaming and offline generation use the loaded talker width. The 1.7B CustomVoice and VoiceDesign Q8_0 CPU smokes passed on 2026-12-28. Whisper recovered the sentence with spelling variation in the product name. Listening review and shipping approval remain open.

```bash
# CustomVoice preset, with the speaker name from that checkpoint's metadata
stingray tts -e qwentts -m models/qwen-talker-1.7b-customvoice-Q8_0.gguf -v Serena -t "Hello there." --seed 42 -o qwen-customvoice.wav

# VoiceDesign style description (requires a 1.7B VoiceDesign checkpoint)
stingray tts -e qwentts -m models/qwen-talker-1.7b-voicedesign-Q8_0.gguf -v "A calm, warm, mid-range narrator." -t "Hello there." --seed 42 -o qwen-voicedesign.wav
```

Place `qwen-tokenizer-12hz-Q8_0.gguf` beside the talker checkpoint.
The prompt layout follows the local `qwentts-ref` checkout at `f7e9ad5`.
In-context prompting remains outside the current pipeline.

### C# CustomVoice with Qwen3-TTS

Pass the 1.7B CustomVoice GGUF path as the first program argument. The
example selects Serena and writes a 24 kHz WAV.

```csharp
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.QwenTTS;

using var tts = QwenTtsPipeline.Load(args[0]);
var result = tts.Generate(new AudioGenerationRequest
{
    Text = "Hello there.",
    Voice = "Serena",
    Seed = 42,
    OutputPath = "qwen-customvoice.wav"
});

Console.WriteLine($"Generated {result.Duration.TotalSeconds:F2}s at {result.SampleRate} Hz.");
```

Both CLI examples and the C# example ran on CPU on 2026-12-28.
CustomVoice wrote 0.96 s of audio through each interface, with identical
WAV hashes. VoiceDesign wrote 0.80 s of audio through the CLI.

### CLI Speech Recognition

```bash
# Transcribe with Qwen3-ASR
stingray stt -e qwen3 -m models/qwen3-asr-0.6b -i meeting.wav
```
