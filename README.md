# OpenTail.Stingray

**Local AI for .NET.** Language models, vision, speech, music, sound effects and image generation,
all running inside your own .NET process.

**No Python. No llama.cpp. No sidecar server.** The engine is managed C# that runs on your CPU, or
your GPU through Vulkan or CUDA. (The native pieces that can still be involved are your GPU driver, the CUDA runtime, cuBLAS and NVRTC for the CUDA backend,
and ONNX Runtime for the ONNX-based speech engines such as Piper.)

[![NuGet](https://img.shields.io/nuget/v/OpenTail.Stingray.svg)](https://www.nuget.org/packages/OpenTail.Stingray)
[![.NET 10 and 11](https://img.shields.io/badge/.NET-10%20%7C%2011-blue)](https://dotnet.microsoft.com/)
[![Licence: proprietary and commercial](https://img.shields.io/badge/Licence-proprietary%20and%20commercial-red.svg)](LICENSE)

```text
> stingray setup chat
> stingray chat "In one sentence, why do developers write unit tests?"
Developers write unit tests to ensure individual components work as intended, facilitating code
quality, maintainability, and testing of software components.
```

That is a 469 MB model, downloaded and checksum-verified by `stingray setup chat`. On an AMD Ryzen 7
5700G desktop (integrated graphics, which `stingray chat` picked automatically through Vulkan) the
second command took 5 to 6 seconds in total, including loading the model (measured 2026-10-11).
Sampling is random, so the wording differs from run to run.

## Quick start: chat from C#

You need the [.NET 10 SDK](https://dotnet.microsoft.com/download) (the packages also target .NET 11; building that target needs the [.NET 11 SDK](https://dotnet.microsoft.com/download)) and a 64-bit x86 CPU with AVX2
(most PCs from 2015 on). A GPU is optional.

**1. Create a project and add the package**

```bash
dotnet new console -n HelloStingray && cd HelloStingray
dotnet add package OpenTail.Stingray
```

**2. Download a small model** (Qwen2.5 0.5B Instruct, 469 MB). The `stingray` CLI
fetches verified bundles straight into your local model store:

```bash
dotnet tool install -g OpenTail.Stingray.Cli
stingray setup chat
```

This verifies SHA-256 integrity and stores the model in `ModelHome`. You can also pull any GGUF with `stingray pull -r <repo>` or download it manually.

**3. Replace `Program.cs`**

<!-- verify:consumer -->
```csharp
using OpenTail.Stingray;
using OpenTail.Stingray.Core.Catalog;
using OpenTail.Stingray.Executors;

// Resolve model from CLI argument or default ModelHome bundle:
string modelPath = args.Length > 0 
    ? args[0] 
    : ModelHome.ResolveModelPath("qwen2.5-0.5b");

// Load the model, allocate execution context, and drive interactive chat:
using var model = Model.Load(modelPath);
using var context = model.CreateContext(new ContextParams { ContextSize = 4096 });
var executor = new InteractiveExecutor(context);
var session = new ChatSession(executor);

await foreach (string piece in session.ChatAsync("In one sentence, why do developers write unit tests?"))
    Console.Write(piece);
```

For advanced applications requiring internal thinking tokens or detailed usage metrics, use `session.ChatChunksAsync(...)` which yields typed `GenerateChunk` streams.

*(Contributors who want to see the engine internals wired by hand (`GgufModel`, `CpuBackend`, `ForwardPass`, `InferenceEngine`) can read [samples/QuickStart](samples/QuickStart/README.md). It is not a package example: it uses types that are not part of the public API.)*

**4. Run it**

```bash
dotnet run
```

## Three Ways to Run

Stingray offers three integrated interfaces depending on your workflow:

| Interface | Package / Command | Best For |
|---|---|---|
| **In-Process Library** | `dotnet add package OpenTail.Stingray` | Language models, vision, speech, music, sound effects and image generation, embedded directly in your .NET application, with no Python, no llama.cpp and no separate server (the GPU driver, and ONNX Runtime for ONNX-based speech engines, are the native pieces involved). |
| **Command-Line CLI** | `dotnet tool install -g OpenTail.Stingray.Cli` (`stingray`) | Immediate terminal chat, path-free model setup (`stingray setup chat`), local inventory, and batch scripting. |
| **Local API Server** | `dotnet add package OpenTail.Stingray.Server` | Hosting OpenAI-compatible (`/v1/chat/completions`) endpoints for existing tools and web UIs with zero sidecars. |

**New here? [What can I do with Stingray?](docs/WHAT-YOU-CAN-DO.md)** is a one-page tour of every task it
handles, what you need and where the limits are, and the [task guides](docs/guides/README.md) show how to do
each one. The [samples](samples/README.md) are runnable programs, and say which of them use only the
public package API and how far each was verified. If something goes wrong, see
[troubleshooting](docs/TROUBLESHOOTING.md).

## Why Stingray

- **It runs inside your process.** `dotnet add package OpenTail.Stingray` and the model loads into
  your app: no Python, no llama.cpp, no server to start and keep alive, and no HTTP hop between
  your code and the model. Prompts and documents stay in your process. (The native pieces are
  the GPU driver, the CUDA runtime, cuBLAS and NVRTC if you use the CUDA backend, and ONNX Runtime if you use ONNX voices.) For CPU use there is nothing else to
  install or keep in sync on the user's machine, and the app publishes with NativeAOT into a single
  executable; the command-line tool starts in about 60 ms ([measured](docs/guides/native-aot-deployment.md#measured-numbers), start-up only, not model loading).
- **One library, every modality.** Language models, vision, speech, music, sound effects and
  image generation come from the same package and the same .NET API, so you don't glue five tools
  together.
- **It reads the models you already have, in place.** GGUF files (the llama.cpp format), Hugging
  Face SafeTensors folders, the weight files in a local Ollama store (they are GGUF), ONNX voices
  and whisper.cpp `.bin` models, with no conversion step and no re-download; the file is
  memory-mapped where it is, never copied. What each format can do, and where it stops, is in the
  [format table](#formats-it-reads) and the guide [Use the models you already have](docs/guides/using-models-you-already-have.md).
- **C# you can read and step into.** The engine is plain C# in this repository, not a wrapper
  around a native inference library, so you can set a breakpoint inside inference, read how a model
  runs, and change it.
- **Evidence, including the unflattering kind.** Starter models are pinned to an exact commit and
  checked against a SHA-256. Where a llama.cpp reference run exists, language models are compared
  with it token by token; speech and diffusion models are checked against their reference
  implementations or recorded outputs. What is verified, and how, is recorded model by model in
  [docs/STATUS.md](docs/STATUS.md), and speeds against llama.cpp, including the rows where
  Stingray is slower, are in [PerformanceLeague.md](PerformanceLeague.md). Where nothing is
  recorded, treat a model as unverified.

## Speak and listen

**Text to speech** with a [Piper](https://huggingface.co/rhasspy/piper-voices) voice. Download
both files of a voice, for example `en_US-lessac-medium.onnx` (63 MB) and
`en_US-lessac-medium.onnx.json`
([here](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)):

> **Licence: the Lessac voice is for research use only.** It was trained on the Lessac Blizzard 2013 data, whose terms forbid commercial
> use and redistribution of the voice (the Piper code itself is MIT). Read the
> [terms](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html) before you use it for anything else, or pick
> another voice with a licence that suits you. `stingray setup piper-lessac` asks you to accept this; the code below does not check it. (`stingray setup speak` now installs the Kokoro voice, which is Apache-2.0.)

<!-- verify:consumer -->
```csharp
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Piper;

using var tts = PiperPipeline.FromConfigFile("en_US-lessac-medium.onnx.json");
tts.Generate(new AudioGenerationRequest { Text = "Hello from a voice that never left this computer.", OutputPath = "hello.wav" });
```

**Speech to text** with Whisper. Download
[`ggml-base.bin`](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-base.bin) (148 MB):

<!-- verify:consumer -->
```csharp
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Whisper;

using var stt = WhisperPipeline.Load("ggml-base.bin");
var (samples, sampleRate, _) = WavReader.ReadWav("hello.wav");
Console.WriteLine(stt.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = sampleRate }).Text);
// Hello from a voice that never left this computer.
```

On the test machine below (measured 2026-10-11), the voice generated 2.7 seconds of audio in 1.8
seconds, and Whisper transcribed it back word for word. Short sentences with ordinary words come back
exactly; proper nouns and brand names often do not (it heard "OpenTail Stingray" as "Benail Tina").

### How fast the voices are

On our test machine most voices speak faster with Stingray than with the C++ programs we tried, and two are slower: [the table, voice by voice](docs/STATUS.md#our-voices-against-the-c-programs-2027-01-01).

### Voices, cloning and steering

Checked on 2026-12-18: Whisper transcribes each output back to the sentence. Kokoro (`af_heart`), F5-TTS and OmniVoice came back exact. Chatterbox (`resemble_default`) came back exact. Orpheus (`tara`) and MeloTTS (`EN-US`) came back with word errors. Voice cloning from your own recording: F5-TTS takes a short reference clip and its exact transcript, as `--ref-audio` and `--ref-text` on the CLI, or `reference_audio` and `reference_text` on the server. The server's `GET /v1/audio/engines` lists what each engine takes. The per-engine table, the controls, what does not work yet (CosyVoice 2 is refused, Parler is unverified), and the popular models we do not cover are in [docs/reference/tts-voices-and-controls.md](docs/reference/tts-voices-and-controls.md).

## Serve an OpenAI-compatible API

Add `OpenTail.Stingray.Server` to an ASP.NET project, and existing OpenAI clients can talk to a
local model:

<!-- verify:consumer -->
```csharp
using OpenTail.Stingray.Server;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddOpenTailStingray(builder.Configuration, o => o.ModelPath = "models/qwen2.5-0.5b-instruct-q4_k_m.gguf");

var app = builder.Build();
app.MapOpenTailStingray();   // /v1/chat/completions, /v1/models, Anthropic and Responses APIs
app.Run("http://localhost:5080");
```

```bash
curl localhost:5080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Name three planets, comma-separated."}]}'
# ... "content":"Mercury, Venus, and Earth." ...
```

See [samples/ChatServer](samples/ChatServer/Program.cs).

## From the command line

The easiest way to get started is the task-based front door:

```bash
dotnet tool install -g OpenTail.Stingray.Cli

# 1. Download recommended models with verified checksums
stingray setup chat          # Qwen2.5 0.5B Instruct, 469 MB
stingray setup speak         # Kokoro-82M voice, 135 MB (Apache-2.0); the smaller Piper lessac voice is `stingray setup piper-lessac` and asks you to accept its research-only licence
stingray setup transcribe    # Whisper base, 141 MB
stingray models              # check status of installed tasks

# 2. Run them path-free
stingray chat                # interactive multi-turn chat
stingray chat "What is a unit test?"
stingray speak "Hello from Stingray." -o hello.wav
stingray transcribe hello.wav
```

Advanced and path-oriented workflows remain available:

```bash
stingray pull -r Qwen/Qwen2.5-0.5B-Instruct-GGUF
stingray -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf                        # interactive chat
stingray -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -p "What is a unit test?"
stingray tts -e piper -m en_US-lessac-medium.onnx.json -t "Hello!" -o hello.wav
stingray stt -m base --model-file ggml-base.bin -i hello.wav
```

Add `-g -1` to run a language model on the GPU. Flag names follow llama.cpp's `llama-cli` where
they mean the same thing. Model assets live in a per-user folder (`%LOCALAPPDATA%\stingray\models` or
`~/.cache/stingray/models`; set `STINGRAY_MODEL_HOME` to move it).

## Finding models

There are two lists, and they are different on purpose.

- **The starter catalogue** is what `stingray models` shows: a short, curated list for three tasks
  (chat, speak, transcribe), each with a recommended model and a few alternatives. Every entry is
  pinned to an exact file revision with a SHA-256, shows its licence, RAM need and measured speed,
  and says what was checked, or that nothing was. `stingray setup <task>` installs one, the path-free commands run it,
  and `stingray models use <task> <id>` keeps your favourite.
- **Everything else the engine can run** is tracked in [docs/STATUS.md](docs/STATUS.md), model by
  model. An architecture the engine has admitted is not the same as a model we recommend or have
  verified on your backend: read the row before you rely on it.

**[docs/MODELS.md](docs/MODELS.md)** is the curated list for humans, one table per task (chat,
images, speech, transcription, image generation, search), linking straight to the files on Hugging
Face. **[docs/RUNNING.md](docs/RUNNING.md)** says how to run each one well: the command, the RAM it
really needs and its measured speed. For how a model family works inside Stingray (the GGUF
architecture keys it uses, which classes run it, checkpoints and measured results), see the
**[architecture cards](docs/models/README.md)**.

### Formats it reads

You do not have to convert or re-download what you already have. Point `-m` (CLI) or `Model.Load` (C#) at it:

| Format | What it is for | What was checked (2026-10-11), and where it stops |
|---|---|---|
| **GGUF** | Language models and vision models (with their `mmproj`), and many speech, music and image checkpoints. Quantised weights; CPU, Vulkan and CUDA. | The main path, and most of [docs/STATUS.md](docs/STATUS.md). 103 text-generation GGUFs from many families were loaded and run in an all-checkpoint sweep (CPU 101, Vulkan 85). |
| **SafeTensors** (Hugging Face folders) | Image and video generation, speech and vision models, and language models of a few dense families (Llama and Mistral, Qwen2 and 3, GPT-2). | A SmolLM2-135M folder ran on the CPU. For language models only unquantised weights (F32, F16, BF16) on the CPU are supported; use GGUF for quantised or GPU runs. `stingray capabilities` lists the exact profiles. |
| **Ollama store** | Models you already pulled with Ollama, with no Ollama daemon needed. | An Ollama weight file is a GGUF: `-m ~/.ollama/models/blobs/sha256-<digest>` (the digest of the model layer in the manifest) ran a Qwen3-VL 2B model. **Loading through the manifest file itself does not work in the CLI yet** (it fails with an invalid-GGUF error), and the library's manifest reader has been tested only on synthetic fixtures. |
| **ONNX** | Speech engines such as Piper. | Piper ran. It needs ONNX Runtime, a native component that ships as a dependency of the package. |
| **whisper.cpp `.bin`** | Whisper speech recognition. | `ggml-base.bin` ran (the speech sample). |
Stingray uses a model file where it is: read-only and memory-mapped, never copied into its own model folder. Only `stingray setup` and `stingray pull` download into Stingray's model folder.
**How to point Stingray at models already on your disk (any folder of GGUF files, an Ollama store, Hugging Face downloads), and what was and was not verified: [Use the models you already have](docs/guides/using-models-you-already-have.md).**

### Trying a model that is not in the catalogue

Check it before you download it, then fetch exactly what you checked:

```bash
stingray scout -r owner/repo --quants --budget 32G      # architecture, blockers, which quantisations fit this machine
stingray pull  -r owner/repo --revision <commit> -q Q4_K_M   # the commit scout printed, so you get the file it inspected
stingray -m models/<file>.gguf -p "Hello"               # run it; add -g -1 for the GPU
```

`scout` reads only the file index (no weights) and never decides anything for you: it reports what
it found, and `--budget` is what makes it judge whether the model fits your RAM. If the
architecture is not admitted yet, [docs/reference/adding-an-architecture.md](docs/reference/adding-an-architecture.md)
and [CONTRIBUTING.md](CONTRIBUTING.md) describe the evidence a new architecture needs (a real
checkpoint, an independent reference, timed runs) before a support claim is made.

## What you can do

Stingray exposes local inference through the CLI, .NET APIs and an HTTP server. Availability varies by model, checkpoint and backend. The links below lead to commands and examples. The [verification matrix](docs/STATUS.md) records the evidence for each route.

| Task | Examples and limits | Start here |
|---|---|---|
| Chat, reasoning and code | Llama, Qwen, Gemma, Mistral, Phi, Granite, gpt-oss, DeepSeek, LFM and others. Streaming, tool calls and JSON-schema output are available on supported paths. | [Chat](docs/guides/chat.md) · [Tools and structured output](docs/guides/structured-output-and-tools.md) |
| Understand images and documents | Qwen-VL, Gemma vision, LLaVA, Pixtral, InternVL and OCR families. Many models need a matching projector; server and backend coverage varies. | [Vision](docs/guides/vision.md) |
| Speak and clone voices | Piper, Kokoro, Qwen3-TTS, F5-TTS, Fish Speech, VoxCPM2, Chatterbox, VibeVoice and more. Reference clips, named voices and style controls depend on the engine. | [Speech](docs/guides/speech.md) · [Voice controls and limitations](docs/reference/tts-voices-and-controls.md) |
| Transcribe and align audio | Whisper, Parakeet, Qwen3-ASR and other recognizers. Qwen3-ForcedAligner aligns speech to text. | [Speech guide](docs/guides/speech.md) · [Audio architecture](docs/models/audio-pipelines.md) |
| Have a spoken conversation | A browser voice interface combines recognition, chat, synthesis and voice activity detection. Check the guide for tested configurations and latency. | [Voice chat](docs/guides/voice-chat.md) |
| Search and rerank | Text embeddings and rerankers including BGE, MiniLM and Qwen embedding models. BGE-M3 also offers sparse and ColBERT outputs through the library. | [Search and reranking](docs/guides/search-embeddings-rerank.md) |
| Generate and edit pictures | Stable Diffusion, FLUX, Qwen-Image, Z-Image, Krea-2, Mage-Flow, MOSS-Image and MiniMax-H3-Image. Editing and upscaling depend on the pipeline; SeedVR2 is an upscaler. Most routes require multiple component files. | [Images and video](docs/guides/images-and-video.md) · [Model files](docs/guides/download-diffusion-models.md) |
| Generate video | Wan 2.1/2.2, LTX-Video and HunyuanVideo. Wan 2.2 5B can start from an image. Clip quality and runtime depend strongly on checkpoint and settings. | [Video guide](docs/guides/images-and-video.md) · [Sample clips](docs/diffusion-samples/README.md) |
| Make music, songs and sound effects | YuE2 and ACE-Music generate singing from lyrics. ACE-Step, Stable Audio 3, MiniMax-Music3, MusicGen and AudioGen cover additional audio tasks. Some routes are library-only. | [Audio pipelines](docs/models/audio-pipelines.md) · [Listen to samples](docs/audio-samples/README.md) |
| Convert voices, forecast series or classify images | RVC voice conversion, Chronos forecasting, and image classifiers are available through library APIs. | [Verification matrix](docs/STATUS.md) · [Architecture cards](docs/models/README.md) |
| Serve local models | OpenAI- and Anthropic-compatible endpoints for supported chat, embedding and audio workflows. Endpoint capabilities depend on the loaded model. | [Serve an API](docs/guides/serve-an-api.md) · [Server reference](src/OpenTail.Stingray.Server/README.md) |

For exact commands, memory and measured speeds, use [RUNNING.md](docs/RUNNING.md). For recommended downloads, use [MODELS.md](docs/MODELS.md). Some architectures have only CPU or partial verification. Check the status row for the specific checkpoint, modality and backend before deploying.

## Hardware and speed

The timings in this README come from one machine: an AMD Ryzen 7 5700G (8 cores, integrated
graphics only) with 64 GB of RAM, on Windows 11. The table below is the CPU; the chat example at the
top used the same machine's integrated graphics. Rough guide:

| You want to | Download | RAM | On that CPU |
|---|---|---|---|
| Chat with a small model | 0.5 GB | 2 GB | ~60-70 tokens/s (Qwen2.5 0.5B) |
| Chat with a 7–8B model | 4–5 GB | 8 GB | about 6-8 tokens/s. On this integrated GPU, generating is no faster than the CPU (memory bandwidth is shared), though reading a long prompt is about 20% faster; a discrete GPU is untested ([measurements](PerformanceLeague.md)) |
| Text to speech (Piper) | 63 MB | < 1 GB | faster than real time |
| Speech to text (Whisper base) | 148 MB | < 1 GB | ~2x real time |
| Image generation ([which model](docs/guides/download-diffusion-models.md)) | 6–16 GB | 16 GB+ | one 512×512 picture on its processor: 30.7 s (SDXL-Turbo, one pass) to 305.1 s (FLUX.3 Klein). On a Ryzen 7 5700G's integrated GPU: 12.6 s to 98.4 s ([all times](docs/diffusion-samples/README.md#time-and-memory)) |

A GPU is optional: any Vulkan-capable card, or NVIDIA with CUDA 12.

### Pick a backend

| Your Hardware | Backend (`--backend`) | Execution Details |
|---|---|---|
| **CPU only** (x86-64) | the default for `stingray -m ...` (`-g 0`); no `--backend` value needed | Managed C# with AVX2 and AVX-512 SIMD kernels. Needs no GPU. |
| **AMD, Intel, or NVIDIA GPU** | `--backend vulkan` | SPIR-V compute shaders via Vulkan (needs a Vulkan driver). Tested on an AMD integrated GPU only. |
| **NVIDIA GPU** | `--backend cuda` | cuBLAS and CUDA 12.x kernels (needs the CUDA 12 runtime). **Unverified here: there is no NVIDIA card on the development machine.** |
| **Automatic selection** | `--backend auto` (the default when `-g` is set) | Picks CUDA when `-g` is set and CUDA is available, otherwise Vulkan; `-g -1` offloads every layer. |

## Documentation & Architecture

| Document | What's inside |
|---|---|
| **[docs/README.md](docs/README.md)** | Central documentation index, task guides, and technical references. |
| **[docs/STATUS.md](docs/STATUS.md)** | Model support matrix with dated verification evidence and confidence tiers. |
| **[docs/RUNNING.md](docs/RUNNING.md)** | Recommended execution commands, memory requirements, and measured speeds. |
| **[docs/WHAT-YOU-CAN-DO.md](docs/WHAT-YOU-CAN-DO.md)** | Plain-language tour of what it can do: language models, vision, speech, music, sound effects and image generation. |
| **[docs/MODELS.md](docs/MODELS.md)** | Curated, tested starter models with download links, licenses, and file sizes. |
| **[docs/models/](docs/models/README.md)** | Architecture cards: one page per model family with checkpoints, classes, memory and measured results. |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Ways to help, by what you have, and what happens to your work. |
| **[DEVELOPMENT.md](DEVELOPMENT.md)** | Contributor guide for solution layout, SIMD internals, and test harnesses. |

## Get involved

Stingray is proprietary and commercial (see [Licence](#licence)), and there are several ways to help that need no C#: run a model and tell us
what happened, measure on hardware we do not have (NVIDIA, a discrete GPU, ARM64), fix a number in the
docs, or triage a GGUF we do not yet support. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the paths
and **[docs/WANTED.md](docs/WANTED.md)** for what is open right now.

## Building from source

```bash
git clone https://github.com/opentail-net/OpenTail.Stingray && cd OpenTail.Stingray
dotnet build -c Release
dotnet run --project samples/QuickStart -c Release -- chat models/qwen2.5-0.5b-instruct-q4_k_m.gguf "Hello"
```

The [documentation index](docs/README.md) sorts `docs/` into user guides, design notes and active
engineering work; contributors should read
[CLAUDE.md](CLAUDE.md) for the build and test conventions.

## Licence

Proprietary and commercial. All rights reserved. Any use needs a signed commercial licence agreement with OpenTail; see [LICENSE](LICENSE). Model files have their own licenses; check each model's page.
