# Reuse data while it is in the cache: where else does it pay?

Owner's choice, 2026-12-22, after the convolutions of the voices and the pictures turned out to stream whole rows (or 64 MB of copied patches)
through memory that the processor's 16 MB cache could not hold.

**Rules.** Profile first: a kernel is worth changing only if its stage is a real share of the time from start to finish. Old and new builds alternate
on a quiet PC, at least three runs each. A change stays if it is faster from start to finish (or equal with less code) and the output matches.
Only one job is timed at a time.

## Done

| What | Before | After | Output |
|---|---|---|---|
| Kokoro, work per second of speech | 0.82-1.05 | 0.39-0.43 | [voice plan, section 1](../3-product-and-runtime/2026-12-22-qwen4-voice-plan.md) |
| Shared 1-D convolution for DAC, OmniVoice, HiFT, Fish, MeloTTS | see [PerformanceLeague](../../PerformanceLeague.md) | | cosine above 0.9999999 except CosyVoice2 (0.99908, pitch phase rounding) |
| 3x3 convolution of the picture models (`DiffusionOps.Conv2DInBlocks`), 128 to 1280 channels | 41-329 ms | 16-136 ms (1.3 to 2.9 times) | cosine 1.000000000 |
| SDXL-Turbo 512x512, 4 steps, CPU: final decode | 9.5, 10.7 s | 5.5, 5.5 s | at most 1.9% of values differ, by at most 10 of 255 |
| The same picture, steps 2 to 4 | 5.2-6.1 s | 5.1-6.1 s (about 4%) | |
| Attention of the picture and video models, two matrix products per head ([PerformanceLeague](../../PerformanceLeague.md)) | 15-330 ms per call | 2-87 ms | differs by 2e-7 |
| SDXL-Turbo 512x512, 4 steps, with the linear layers and GEGLU too | 33.5, 33.9 s | 29.1-30.3 s | 0.06% of values differ, by 1 |
| SD 1.5 512x512, 4 steps | 41.3, 41.7 s | 32.5-32.6 s | 0.03% of values differ, by 1 |

## Steps

- [ ] 1. Merge the voices' shared kernel; time OmniVoice and Fish Speech from text to finished speech, old against new, then against audio.cpp.
- [ ] 2. Pictures. Done 2026-12-22: SDXL and SD 1.5 steps profiled; linear layers, attention, GEGLU changed; Wan's decoder, HunyuanVideo, LTX and the
  upscaler use the fast 3x3 (Wan's frames crashed on a shared cache, fixed). Open: profile the decoders of FLUX/Z-Image, Qwen-Image, HunyuanVideo and LTX and
  their transformers. Largest shares left: linear layers (59% of an SDXL step), 3x3 (54% of an SD 1.5 step, 77-80% of the VAE decode, near the
  processor's peak already), reading the weights in the first step (3 to 7.5 s).
- [ ] 3. Voices that still have their own loops: VibeVoice (behind C++), Higgs, QwenTTS, Mimi, the OmniVoice semantic encoder.
- [ ] 4. Search models: profile Qwen3-Embedding and the reranker. "Little to gain" is a guess until then.
- [ ] 5. Qwen4: profile reading a prompt (many words at once share the weights, unlike writing). Writing stays with drafting.
- [ ] 6. One kernel in place of the copies in Audio and Diffusion, if it costs no speed.
