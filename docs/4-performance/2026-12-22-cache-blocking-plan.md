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

## Steps

- [ ] 1. Merge the voices' shared kernel; time OmniVoice and Fish Speech from text to finished speech, old against new, then against audio.cpp.
- [ ] 2. Pictures: profile an SDXL and an SD 1.5 step and the decoders of FLUX/Z-Image, Qwen-Image, Wan, HunyuanVideo and LTX. Take the largest
  shares first. Why: the 3x3 filter became twice as fast and a step gained 4%, so most of a step is something else.
- [ ] 3. Voices that still have their own loops: VibeVoice (behind C++), Higgs, QwenTTS, Mimi, the OmniVoice semantic encoder.
- [ ] 4. Search models: profile Qwen3-Embedding and the reranker. "Little to gain" is a guess until then.
- [ ] 5. Qwen4: profile reading a prompt (many words at once share the weights, unlike writing). Writing stays with drafting.
- [ ] 6. One kernel in place of the copies in Audio and Diffusion, if it costs no speed.
