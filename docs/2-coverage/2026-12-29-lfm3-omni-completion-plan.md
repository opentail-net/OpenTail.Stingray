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
- The CPU image, audio, native speech and synchronized video paths are verified below. Live full-duplex interaction remains unexposed.

## Phases and exit gates

### 1. Still-image understanding â€” verified

Integrate the existing image adapter through the server loader with exact projector metadata, width and marker-token validation. Keep the current CPU and single-sequence restrictions. Preserve the server's bare image placeholder so the engine inserts one vision-marker pair.

Acceptance requires a real HTTP image-question test using the pinned Q4 text checkpoint, Q8 projector and red/blue PNG. The response must name both colors and report 194 expanded prompt tokens. Add separate video rejection coverage so an image-capable descriptor cannot send video into the Qwen-only path. Measure elapsed time and peak memory after correctness is established.

The real HTTP test passed with both colors and 194 prompt tokens. A measured repeat took 47.8 seconds including model loading and generation, with a peak process working set of 1,660 MiB. Video requests remain separately capability-gated.

### 2. Audio understanding

The 16 kHz mono mel frontend, three-stage downsampler, 17-layer causal audio transformer and final projector are implemented. The CPU Q8 encoder matches llama.cpp reference fixtures for tiny, odd-length noise and chirp clips. Sampled row cosine must be at least 0.995 and all row-norm relative errors at most 3%. The reference fixture came from llama.cpp `d3c3e242c` on Metal via TensorSharp; the local CPU reference is pinned at `ce54623002ad98e7dca6620e43af2a5ca1086a73`.

The public CPU chat route accepts base64 16 kHz mono PCM16 WAV `input_audio` parts, with up to four clips and 30 seconds total. Audio spans use the LFM3 vision markers and replace only the audio placeholder. Mixed still images are supported. Video soundtracks use the separate synchronized path below. The engine resets its cache for each media request and disables speculative decoding for that request.

Two real HTTP tests passed against the pinned CPU reference. A locally generated Microsoft David Desktop voice says “The quick brown fox jumps over the lazy dog.” Both implementations transcribed that sentence. A 440 Hz synthetic tone was described by the reference as “A low, sustained electronic tone”; the HTTP answer also identified a tone. The measured two-test process took 30.8 seconds and peaked at 2,609 MiB working set. The voice WAV remains local. See the test fixture README for reproduction.

### 3. Native speech generation - verified on CPU

The depthformer, three-pass code sampler, waveform transformer and incremental ISTFT are implemented. The native HTTP route accepts model lfm3-omni, female or male voice labels, an optional language and seed, and returns 24 kHz mono WAV. The route uses the loaded CPU model and its generation projector. Voice labels do not provide speaker cloning.

Against pinned llama.cpp, the worst masked and partial depthformer logit relative RMS errors were 3.9665% and 3.6708%, with cosine above 0.9992. Fixed-code feedback was bit-identical. Waveform polar and PCM RMS errors were 1.2323% and 3.7813%, and whole versus split decoding was bit-identical. Prompt and synthetic-feedback LM hidden states matched at 4.1816% and 3.4015% relative RMS, with cosine above 0.9991. Token IDs matched exactly. Fixture generation and provenance are in the audio test fixture README.

An opt-in real HTTP test generated Hello, world. with seed 42 and transcribed it back through the LFM3 audio-input route after resampling to 16 kHz. The test passed with finite non-silent output. The two-step test took 5.9 seconds including load and transcription on this host. Seeded sampling uses .NET's RNG, so full sampled waveforms are not expected to match C++ bit for bit.

### 4. Video and audiovisual synchronization - verified on CPU

The server accepts a bounded base64 MP4 with local ffmpeg and ffprobe. LFM3 samples up to 60 frames at approximately 2 fps, pairs frames into temporal patches, inserts timestamps, and interleaves rows from the once-encoded soundtrack. The source limit is 30 seconds, 1920x1080 and 120 fps. Separate image or audio parts cannot be combined with a video in the same request. The existing Qwen path remains separate.

Synthetic layout and decoder tests cover frame ordering, timestamp formatting, soundtrack partitioning, bounds and local decoding. An opt-in real HTTP test generated a red-then-blue clip with a 440 Hz soundtrack and verified the answer named the colors in order and identified the sound. The test passed in 9.1 seconds including model loading. The pinned CPU temporal-pair fixture passed for identical and distinct frames. The distinct-pair sampled relative RMS was 4.10% with worst row cosine 0.99660. Identical native pair and still outputs matched bitwise. The first divergent layer has not been traced, so the source of the distinct-pair drift remains open. Reproduction is in scripts/lfm3-video-reference.

### 5. Streaming and full-duplex interaction

The native CPU route POST /v1/audio/speech/stream emits incremental 24 kHz mono signed PCM16 little-endian. It accepts the same LFM3 voice, language and seed controls as the WAV route. The response starts after the first nonempty chunk and flushes finalized samples. Cancellation drains the engine worker before releasing the model lease. A seeded real HTTP test compares the stream with the WAV output and transcribes the generated speech successfully. A failure after response start terminates the stream.

Live incremental audio input, interruption, turn-taking and text/audio interleaving remain unverified. Full duplex requires separate session-state and recovery tests. Measure latency and memory under a sustained CPU session before admitting it.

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
