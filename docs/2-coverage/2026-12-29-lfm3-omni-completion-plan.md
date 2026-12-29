# LFM3 Omni completion plan

## Relationship to the TensorSharp plan

This is the execution plan for the LFM3 item ranked second in the [TensorSharp post-performance coverage plan](2026-12-28-tensorsharp-post-performance-plan.md). Keep that parent plan active. This document records the multi-phase work needed to extend Stingray's admitted LFM3 text path into a verified multimodal family. It does not replace the TensorSharp candidate queue.

## Host and scope

- Host: Ryzen 7 5700G, 64 GB RAM, AVX2, integrated Vega 8, no CUDA.
- Working budget: keep total live model and component memory around 16 GB or less, leaving headroom for the OS and tools.
- Begin with the official LFM3-Omni-2B GGUF family. The upstream card describes image, audio and video inputs and text or speech output. Record exact file revision, hashes and license for every asset before use. [Official GGUF card](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF)
- Preserve CPU-first behavior. Do not claim a modality until its real-weight path passes an independent reference and the public entry point has a focused acceptance test.

## Current baseline

- LFM3 text is admitted on CPU. Reuse its existing `Lfm3Architecture` and forward pass.
- Image preprocessing and a 14-block vision encoder already exist. The Q8 projector metadata and all 458 tensors are checked, preprocessing matches pinned llama.cpp, and projected-token parity passes.
- The internal engine image splice answers the red/blue fixture with the same answer as pinned llama.cpp. The focused LFM3 suite passes, including expanded-context rejection before usage is emitted.
- The real LFM3 chat template needs BOS seeded for template rendering while raw tokenizer encoding keeps `AddBosToken=false`. Thinking defaults off. A server-renderer regression test pins the tested prompt.
- The CPU image adapter is exposed through the server loader and verified over HTTP. Audio input is verified below. Native speech generation, video/audio synchronization and streaming interaction remain unexposed.

## Phases and exit gates

### 1. Still-image understanding â€” verified

Integrate the existing image adapter through the server loader with exact projector metadata, width and marker-token validation. Keep the current CPU and single-sequence restrictions. Preserve the server's bare image placeholder so the engine inserts one vision-marker pair.

Acceptance requires a real HTTP image-question test using the pinned Q4 text checkpoint, Q8 projector and red/blue PNG. The response must name both colors and report 194 expanded prompt tokens. Add separate video rejection coverage so an image-capable descriptor cannot send video into the Qwen-only path. Measure elapsed time and peak memory after correctness is established.

The real HTTP test passed with both colors and 194 prompt tokens. A measured repeat took 47.8 seconds including model loading and generation, with a peak process working set of 1,660 MiB. Video requests remain separately capability-gated.

### 2. Audio understanding

The 16 kHz mono mel frontend, three-stage downsampler, 17-layer causal audio transformer and final projector are implemented. The CPU Q8 encoder matches llama.cpp reference fixtures for tiny, odd-length noise and chirp clips. Sampled row cosine must be at least 0.995 and all row-norm relative errors at most 3%. The reference fixture came from llama.cpp `d3c3e242c` on Metal via TensorSharp; the local CPU reference is pinned at `ce54623002ad98e7dca6620e43af2a5ca1086a73`.

The public CPU chat route accepts base64 16 kHz mono PCM16 WAV `input_audio` parts, with up to four clips and 30 seconds total. Audio spans use the LFM3 vision markers and replace only the audio placeholder. Mixed still images are supported; video with audio remains gated. The engine resets its cache for each media request and disables speculative decoding for that request.

Two real HTTP tests passed against the pinned CPU reference. A locally generated Microsoft David Desktop voice says “The quick brown fox jumps over the lazy dog.” Both implementations transcribed that sentence. A 440 Hz synthetic tone was described by the reference as “A low, sustained electronic tone”; the HTTP answer also identified a tone. The measured two-test process took 30.8 seconds and peaked at 2,609 MiB working set. The voice WAV remains local. See the test fixture README for reproduction.

### 3. Native speech generation — in progress

Internal depthformer, codebook sampler, waveform transformer and streaming ISTFT components are being integrated. See the [speech design](2026-12-29-lfm3-speech-design.md). Fixed-code waveform and depthformer parity, LM hidden-state feedback, end-to-end speech and listening checks remain necessary before exposing speech. Keep generated audio validation separate from external TTS engines.

### 4. Video and audiovisual synchronization

Extend existing frame preprocessing to real video prompts with timestamps and ordered frame insertion. Add soundtrack input through the verified audio encoder. Test image-only, video-only and synchronized audio/video independently.

Acceptance requires a short synthetic clip with known frame colors and audio events, timestamp/sequence checks, and a grounded answer against a pinned upstream run. Record the frame sampling policy and latency/memory costs.

### 5. Streaming and full-duplex interaction

Only after audio input and output pass independently, investigate incremental encoder state, interruption and cancellation, turn-taking, text/audio interleaving and full-duplex behavior. Keep this as a later phase because it changes request/session state and must not destabilize ordinary text chat.

Acceptance requires repeatable streaming tests for interruption, cancellation, output continuity, audio/text alignment and recovery to a fresh turn. Measure latency and memory under a sustained CPU session.

## Later alternatives

- **EdgeIn-Omni-2B** â€” keep as a technical comparison after LFM3 audio work. The official weights are CC BY-NC-SA 4.0, while the repository code is Apache-2.0. Its published runtime instructions also call for CUDA, which does not match this host. Do not make it a commercial implementation dependency without separate rights review. [Official model card and license](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B)
- **MiniCPM-o 4.5** â€” a possible quality comparison after LFM3 image/audio. The official card describes a 9B model built around Qwen3-8B, SigLip2, Whisper-medium and CosyVoice2, and lists Apache-2.0. Verify the exact GGUF component set, combined peak memory and CPU throughput before downloading for inference. [Official model card](https://huggingface.co/openbmb/MiniCPM-o-4_5) and [GGUF distribution](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf)
- **Qwen3-Omni-30B-A3B and Nemotron 3 Nano Omni** â€” defer until an exact quantized component inventory shows a realistic fit inside the local memory budget and existing architecture support is verified against the actual omni variant.
- **ZONOS3-Small** â€” exclude from this omni roadmap unless a distinct, concrete speech task and fitting checkpoint are proposed.

## Work discipline

1. Follow phases in order and keep image, audio, speech and video evidence independent.
2. Run one real-weight multimodal inference at a time on this 64 GB host.
3. Preserve current text-only and image-tested behavior while each later component is developed.
4. Record checkpoint revision, file hash, license, reference revision, output parity, focused test results, latency and peak memory in this document and the parent TensorSharp plan.
5. Update architecture capabilities, server gates and public status only after that phase's acceptance evidence passes. Keep failed or incomplete phases internal.
