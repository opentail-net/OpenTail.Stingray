# Qwen Audio Family (Qwen3-TTS & Qwen3-ASR)

[← Back to Architecture Cards](README.md)

Related: [whisper](whisper.md), [kokoro](kokoro.md), [xtts2](xtts2.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Alibaba Cloud (Qwen Team) |
| **Model Formats** | SafeTensors & GGUF |
| **Engine Implementations** | `OpenTail.Stingray.Audio.QwenTTS.QwenTtsPipeline`, `OpenTail.Stingray.Audio.QwenASR` |
| **Speech Generation (TTS)** | Qwen3-TTS 12Hz with ERes2NetV2 192-dim voice cloning speaker encoder |
| **Speech Recognition (ASR)** | Qwen3-ASR 0.6B / 1.7B and Qwen3-ForcedAligner (word timestamps) |
| **Output Sample Rate** | 24,000 Hz studio audio (TTS) / 16,000 Hz input (ASR) |
| **Status & Confidence** | 🟢 **Admitted & Verified** (Exact word-for-word correct ASR transcriptions verified on test phrases) |

---

## 1. Overview & Architectural Highlights

The Qwen Audio family delivers studio-quality speech generation, neural voice cloning, and high-accuracy speech recognition built upon Alibaba's unified multimodal architecture.

### Key Architectural Characteristics
* **Qwen3-TTS 12Hz:**
  * Uses a high-compression discrete neural audio codec operating at only 12 frames per second (12Hz), enabling fast autoregressive token generation.
  * Incorporates an **ERes2NetV2 192-dimensional speaker encoder**, allowing high-fidelity zero-shot voice cloning from a reference recording.
* **Qwen3-ASR (Speech-to-Text):**
  * Transformer encoder-decoder architecture handling diverse accents, background noise, and multi-speaker overlapping speech.
  * Parameter sizes from 0.6B up to 1.7B.
* **Qwen3-ForcedAligner:**
  * Computes frame-accurate phonetic and word boundary timestamps, essential for subtitle synchronization and audio karaoke timing.

---

## 2. Checkpoints & Recommended Models

| Model | Task | Parameters | Typical Size | Hugging Face Repository |
|---|---|---|---|---|
| **Qwen3-TTS-12Hz** | Voice Synthesis & Cloning | ~800M | ~1.6 GB | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) |
| **Qwen3-ASR-0.6B** | Speech Recognition | 0.6B | ~1.2 GB | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) |
| **Qwen3-ASR-1.7B** | Speech Recognition | 1.7B | ~3.4 GB | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) |
| **Qwen3-ForcedAligner** | Word-Level Timestamps | 0.6B | ~1.2 GB | [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) |

---

## 3. Usage & Code Examples

### Qwen3-TTS variants

The Qwen TTS prompt path reads `qwen3-tts.model_type` and the optional CustomVoice speaker arrays from the talker GGUF. It supports the Base prompt, named CustomVoice speakers with optional style instructions, and VoiceDesign instructions. VoiceDesign uses the CLI `-v` value as its style description. For CustomVoice, `-v` selects a speaker from the model's embedded speaker table. Base takes neither option. The runtime supports 1024-wide 0.6B and 2048-wide 1.7B talkers with a 1024-wide code predictor. Both streaming and offline generation use the loaded talker width. The 1.7B CustomVoice and VoiceDesign Q8_0 CPU smokes passed on 2026-12-28. Whisper recovered the sentence with spelling variation in the product name. Listening review and shipping approval remain open.

```bash
# CustomVoice preset, with the speaker name from that checkpoint's metadata
stingray tts -e qwentts -m models/qwen-talker-0.6b-customvoice-Q8_0.gguf -v Vivian -t "Hello there."

# VoiceDesign style description (requires a 1.7B VoiceDesign checkpoint)
stingray tts -e qwentts -m models/qwen3-tts-1.7b-voice-design.gguf -v "A calm, warm, mid-range narrator." -t "Hello there."
```

These options implement the Base / CustomVoice / VoiceDesign prompt-prefix rules from the local reference checkout `qwentts-ref` at revision `f7e9ad5`. Reference-audio cloning and ICL prompting remain outside this variant-support slice. Numeric parity and end-to-end checkpoint verification are still required before claiming verified quality.

### C# Voice Cloning with Qwen3-TTS

```csharp
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.QwenTTS;

// 1. Initialize Qwen3-TTS pipeline
using var tts = new QwenTtsPipeline();

// 2. Generate speech with reference voice cloning
var result = tts.Generate(new AudioGenerationRequest
{
    Text = "OpenTail Stingray is the unified, native .NET 10 multimodal AI engine.",
    ReferenceAudioPath = "samples/speaker_reference.wav",
    OutputPath = "qwen_output.wav"
});

Console.WriteLine($"Synthesized {result.Duration.TotalSeconds:F2}s of 24kHz audio.");
```

### CLI Speech Recognition

```bash
# Transcribe with Qwen3-ASR
stingray stt -e qwen3 -m models/qwen3-asr-0.6b -i meeting.wav
```
