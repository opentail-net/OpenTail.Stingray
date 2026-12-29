# OpenTail.Stingray.Server

ASP.NET Core endpoints, options, and DI extensions that expose [OpenTail.Stingray](https://www.nuget.org/packages/OpenTail.Stingray) as a drop-in **OpenAI- and Anthropic-compatible HTTP API**. Bring your own host (Kestrel, IIS, YARP, …); this package only ships the routes, request/response shapes, and DI wiring.

For the bare inference library, use [`OpenTail.Stingray`](https://www.nuget.org/packages/OpenTail.Stingray). For the standalone CLI, use [`OpenTail.Stingray.Cli`](https://www.nuget.org/packages/OpenTail.Stingray.Cli).

Built by [opentail.net](https://opentail.net).

## Install

```
dotnet add package OpenTail.Stingray.Server
```

This transitively pulls in `OpenTail.Stingray` (the bundled inference engine + CPU/Vulkan/CUDA backends). You must be on the `Microsoft.NET.Sdk.Web` SDK — the package's `Microsoft.AspNetCore.App` framework reference is propagated.

## Quick start

```csharp
var builder = WebApplication.CreateBuilder(args);

builder.Services.AddOpenTailStingray(opt =>
{
    opt.ModelPath = "models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf";
    opt.NGpuLayers = -1; // -1 = planner sizes the GPU/CPU split (all layers when they fit); 0 = pure CPU
});

var app = builder.Build();
app.MapOpenTailStingray();
app.Run();
```

## Deployment safety

`OpenTail.Stingray.Server` supplies inference routes; it deliberately does **not** choose an
authentication scheme for the host. The bundled demo host therefore listens only on
`127.0.0.1:8080` and admits one generation at a time by default.

The demo host's `AllowedHosts` admits only the loopback names `localhost`, `127.0.0.1` and `[::1]`.
A request whose `Host` header names anything else gets HTTP 400. That stops DNS rebinding, where a web
page resolves its own domain to `127.0.0.1` and reads responses from the local server. The list is not
authentication: widening it does not make the host safe to expose.

Do not bind it directly to a LAN or public interface without an authentication boundary.
For remote use, place it behind an authenticated reverse proxy, or add your application's
authentication/authorization middleware and protect the mapped routes before calling `Run()`.
Set `OpenTail.Stingray:MaxQueuedRequests` (or `STINGRAY_MAX_QUEUE`) to bound how many requests
may wait behind the active batch. The server returns HTTP 429 once `MaxBatchSize + MaxQueuedRequests`
is reached, rather than retaining unbounded HTTP connections. The default is 16 waiting requests.
`MaxConcurrentRequests` (or `STINGRAY_MAX_CONCURRENT`) remains available as a legacy fixed
in-flight cap and takes precedence when explicitly set.

Bind from configuration instead:

```csharp
// appsettings.json: { "OpenTail.Stingray": { "ModelPath": "...", "NGpuLayers": -1 } }
builder.Services.AddOpenTailStingray(builder.Configuration);
```

## Complete API Surface

| Endpoint | Wire-compatible with | Capabilities |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming SSE, Tool Calling, Structured JSON, Multimodal Vision |
| `POST /v1/audio/transcriptions` | OpenAI Audio Transcriptions | SRT, VTT, verbose_json; Runs the installed catalog model with real weights (`model`: `whisper-base`, `whisper-1`, `transcribe` or omitted). A model that is not installed answers 503 and says to run `stingray setup transcribe`; see the parameter audit F8 |
| `POST /v1/audio/translations` | OpenAI Audio Translations | Whisper Speech Translation |
| `POST /v1/audio/speech` | OpenAI Audio Speech | Kokoro, Piper, MeloTTS, Chatterbox, F5-TTS with clause streaming |
| `POST /v1/images/generations` | OpenAI Image Generations | Pictures from words, once `STINGRAY_IMAGE_MODEL` names a checkpoint ([which ones](../../docs/guides/images-and-video.md#over-http)); `501` with the reason without one. Answers `b64_json` only. |
| `POST /v1/images/edits` | OpenAI Image Edits | Changes a picture you send, with an SDXL checkpoint, FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image or Mage-Flow Edit Turbo; up to four pictures as `image[]`, except with SDXL; no `mask`. `501` with the reason otherwise. |
| `POST /v1/embeddings`, `POST /api/embed` | OpenAI Embeddings, Ollama Embed | Dense text embeddings (`STINGRAY_EMBEDDING_MODEL`) |
| `POST /v1/rerank` | Cohere Rerank | Cross-encoder sequence reranking (`STINGRAY_RERANK_MODEL`) |
| `POST /v1/messages` | Anthropic Messages | Anthropic Messages API parity |
| `POST /v1/responses` | OpenAI Responses | OpenAI Responses endpoint |
| `GET  /v1/models` | OpenAI Models | Model enumeration |
| `GET  /health`, `/metrics` | Observability | Liveness (503 with `"status":"failed"` once an engine has stopped on an error) + Prometheus metrics |
| `GET  /status` | Diagnostics | Versioned runtime status: placement, traffic, latency, cache |
| `GET  /capabilities` | Diagnostics | Read-only protocol/configuration diagnostics |
| `POST/GET/DELETE /v1/sessions` | Sessions | Opt-in CPU-dense GGUF named-session lifecycle |
| `GET /v1/sessions/{id}/operations/{operationId}` | Operations | Bounded idempotent-result reconnect lookup |

The embedding and rerank endpoints load only the models named by `STINGRAY_EMBEDDING_MODEL` /
`STINGRAY_RERANK_MODEL`; the request's `model` field is treated as a name. Set
`STINGRAY_ENCODER_REQUEST_PATHS=1` to let a request name a checkpoint path instead. Each path a request
names is loaded and stays resident for the life of the process, so enable it only for trusted clients.

With `Models` configured (multi-model), `/health`, `/metrics`, `/status` and `/capabilities` never load or
pin a model. `model` is the default alias (the first entry, used when a request names none), `models`
lists every alias, request and queue counters are summed over the resident models, and per-model facts
describe the default model (resolved values once it is resident). `/tokenize`, `/detokenize` and `/props`
need a single engine and are single-model only.

Streaming (SSE) is enabled for every chat/completion endpoint, and the JSON pipeline is wired through a source-generated `JsonSerializerContext` so the package is AOT-friendly even though the project itself is not AOT-published.
## Music and sound chat tools

Set `STINGRAY_MUSICGEN_DIR` to a directory containing `musicgen-small.safetensors` and `t5-base-tokenizer.json` to offer `audio__generate_music`. Set `STINGRAY_AUDIOGEN_DIR` to a directory containing `audiogen-medium-lm.safetensors`, `audiogen-medium-encodec16k.safetensors`, `t5-large.safetensors` and `t5-large-tokenizer.json` to offer `audio__generate_sound`.

Select the `audio` source with `"stingray_tools": ["audio"]` or `STINGRAY_SERVER_TOOLS=audio`. Both tools accept a prompt, an optional duration from 1 to 10 seconds, and an optional seed. WAV clips appear in the `stingray_audio` response field or as `stingray_audio` SSE events. Anthropic-compatible responses include audio content blocks as a Stingray extension. Models load on first use and generation is serialized. Cancellation cannot interrupt a generation already executing.

## Video chat tool

Configure `STINGRAY_VIDEO_MODEL` with an LTX-Video checkpoint, `STINGRAY_VIDEO_TEXT_ENCODER_DIR` with its T5 encoder directory, and `STINGRAY_VIDEO_TOKENIZER` with the matching tokenizer JSON. Set `STINGRAY_VIDEO_VAE` when the checkpoint lacks its bundled VAE. Select `video` in `stingray_tools` to offer `video__generate_video`. It returns a 384 × 256, 25-frame MP4 in `stingray_video` or as a matching SSE event. Anthropic-compatible responses include video content blocks as a Stingray extension. Loading is lazy and generation is serialized. Cancellation cannot interrupt a generation already executing.
