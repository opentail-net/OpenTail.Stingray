# Backend defaults for diffusion pictures and clips (2026-12-31)

Owner's question: Vulkan is often faster than the processor; check each model's default and point it at the faster one.

The PC was busy during these runs, so the timings are provisional and directional. The owner accepted them for decisions (2026-12-31).

## Measured on this PC (Ryzen 5700G, integrated Radeon, shared memory)

| Model | Settings | Vulkan | CPU | Same picture? | Default now |
|---|---|---|---|---|---|
| Qwen-Image Q3_K_S (first Qwen-Image), larger size | 512 x 512, 8 steps, CFG 4, seed 42 | 213.6 s (3 min 36 s with loading) | 644.0 s (10 min 46 s with loading) | yes, mean difference 0.38 of 255; a clean apple on both | Vulkan (confirmed at 512, about 3x) |
| Qwen-Image Q3_K_S (first Qwen-Image) | 256 x 256, 8 steps, CFG 4, seed 42 | 1 min 53 s | 4 min 33 s | yes, mean difference 0.14 of 255 | Vulkan (changed) |
| Wan 2.1 1.3B (one picture) | 256 x 256, 20 steps, seed 42 | 1 min 10 s | 1 min 41 s | yes, mean difference 0.28 of 255 | Vulkan (changed) |
| Wan 2.2 TI2V-5B Turbo (one picture, 256 x 256) | 256 x 256, 4 steps, seed 42 | 43.0 s | 30.7 s first run, 12.9 s second run | yes, mean difference 2.03 of 255; both smeared. 256 is too small for this model, see the 512 row | not decided at this size |
| Wan 2.2 TI2V-5B Turbo (one picture, 512 x 512) | 512 x 512, 4 steps, seed 42, one frame, with loading | 44.1 s | 27.9 s | yes, mean difference 0.24 of 255; a clean grapefruit-like still on both | CPU (unchanged) |
| HunyuanVideo 720 fp8 (one picture) | 256 x 256, 4 steps, seed 42 | 79.0 s | 132.2 s | yes, mean difference 0.15 of 255; both pictures saturated noise, so output is wrong on both | Vulkan (changed) |
| LTX-Video 2B v0.9.1 (768 x 512, nine frames, 8 steps, seed 42, the route's default size) | Vulkan 14.7 s | CPU 28.6 s | yes, mean difference 0.24 of 255 | Vulkan (confirmed at the real default size) |
| LTX-Video 2B v0.9.1 (512 x 320, nine frames, 8 steps, seed 42) | Vulkan 10.2 s | CPU 15.3 s | yes, mean difference 0.15 of 255; both abstract (placeholder text conditioning, no `ltx-t5` folder beside the model) | Vulkan (changed) |
| LTX-Video 2B v0.9.1 (256 x 256, nine frames, 8 steps, seed 42) | Vulkan 17.2 s | CPU 10.5 s | yes, mean difference 0.24 of 255 | CPU at this size only; the route's default is 768 x 512 with 25 frames, so Vulkan is the default |
| NoobAI-XL 1.1 (SDXL) | 768 x 768, 25 steps | clean | clean (not timed) | n/a | Vulkan (already) |
| FLUX.2 Klein 4B / 9B | 512 x 512, 4 steps (docs, 2026-12-24) | 38.0 s / 69.8 s | 97.1 s / 190.2 s | n/a | Vulkan (already) |

The Qwen-Image Vulkan run and the Qwen-Image CPU run are from this session. The Klein figures are the ones recorded in `docs/STATUS.md`.

## Decisions

- **First Qwen-Image** (`QwenImage`): Vulkan by default. Same picture on both backends, and Vulkan was about 2.4 times faster in the provisional run.
- **Wan** (`RunWan`): Vulkan by default for the 1.3B model only (file name contains `1.3b`). Wan 2.2 TI2V-5B was faster on the processor here, so it stays there. The 14B models are not measured and stay on the processor. The add-on (LoRA) route still uses the processor, as before.
- **Wan 2.2 TI2V-5B output:** 256 x 256 gives a smeared picture on both backends, and five frames at 256 do too. 512 x 512 gives a clean picture, so the smear was a size problem, not a fault. The 5B default stays on the processor: at 512 the processor took 27.9 s against 44.1 s on Vulkan (the processor ran first, which if anything favours the card, so the gap is not a cold-cache effect).
- **Wan 14B:** unchanged. Its default is an owner decision (see the stopped Wan 2.2 work), so it was not measured or switched here.
- **Wan 2.2 5B encoder (resolved 2026-12-31):** the folder's `umt5-xxl-bf16-renamed.safetensors` uses Hugging Face T5 tensor names. `UMT5Encoder` now maps them to the names it reads (`SafetensorsLoader.AddAlias`: the same bytes, no copy). Checked tensor by tensor: all 242 map, and each pair is byte-identical to the converted `diffusion/wan2.1/models_t5_umt5-xxl-enc-bf16.safetensors`. The 512 x 512 picture from the folder's own file is byte-identical to the converted-file picture (SHA256 `5902525C...`), and with no encoder path given the route finds the folder file beside the model. The tokenizer is not in the folder, so `--umt5-tokenizer` is still needed.
- **HunyuanVideo** (`RunHunyuanVideo`): Vulkan by default (79 s against 132 s, same picture). The picture is saturated noise on both backends, at 4 steps and at the default 20 steps, so the output is broken (see Open).
- **LTX-Video** (`RunLtxVideo`): the route passed no backend, so `--backend vulkan` was ignored and every picture ran on the processor. It now takes the card: Vulkan by default. The small 256 x 256 run was faster on the processor, but the route's real size is far larger, and 512 x 320 was faster on Vulkan.
- **FLUX.2 dev** (`VulkanIfAsked` without `byDefault`): stays on the processor. The checkpoint is not on disk. The only measurement (2026-09) showed the GPU path 1.49 times slower than the processor, before the later Vulkan GEMM work. Open: measure once the checkpoint is present.
- **Dead code removed from the help text:** the `slowOnIntegrated` branch of `PickBackend` has no caller that sets it to true, so nothing changes there.

## Tests

- CLI test project (`OpenTail.Stingray.Tests.Cli`, Release): 919 total, 0 failed, 26 skipped (heavy real-model tests, skipped by default), 16 s.

## Open

- HunyuanVideo output is broken: at its default 20 steps and CFG 6 on Vulkan (177 s) the picture is still saturated noise, as at 4 steps on both backends. STATUS.md recorded a recognisable apple on 2026-09-24, so this looks like a regression from later shared changes. Not chased: video is low priority for the owner except Wan 2.2.
- FLUX.2 dev: measure when its checkpoint is present.
- Measure Wan 2.2 5B and 14B on both backends at 512 or larger. Both stay on the processor until then.

## Performance review by model (provisional, busy PC)

**FLUX.2 Klein 4B** (512 x 512, Vulkan, seed 42, four steps): 46.2 s, 35.9 s, 49.2 s wall time across runs; one step 17.0 s and two steps 23.4 s in the same session. From those, a fixed cost of roughly 10 to 17 s and a per-step cost of roughly 6 to 10 s.
- The per-step cost is the quantised and FP16 matrix products of the 4B transformer. This iGPU is matrix-product bound, so the remaining gain there is kernel work, not defaults.
- Stage timings (`STINGRAY_PROFILE_FLUX2=1`, added 2026-12-31), one run, 512 x 512, four steps, Vulkan, busy PC, total 48.5 s: text encode and setup 6.5 s, denoising 35.8 s (four steps, the first including the GPU upload of the transformer), VAE decode 5.6 s. The Qwen3-4B text encoder runs on the processor over all 512 positions; the DiT needs the padding positions, so trimming them would change the output. Moving the encoder to Vulkan could save at most about 6 s of 48 s, so it is not the next item. The VAE decode was 5.6 s in that run and 3.9 s in a second run with `STINGRAY_PROFILE_VAE=1` (stages: attention 0.2 s, stages 0.3, 0.9, 1.5 and 0.7 s, last convolution 0.1 s). The convolutions build their im2col buffers on the processor and move them to the card per chunk, so a native convolution kernel could save at most about 3 s per picture. Not started. Denoising, at 6 to 9 s per step, is the real cost and is matrix-product bound on this iGPU.

**Krea-2 Turbo changes and where they apply**
- Vocabulary projection skipped in prefill (`abc7bc44`): in the shared prefill, so every text encoder that uses it already has it.
- Stacked quantised uploads streamed (`994e8ecf`): in the shared `QuantizedGpuUpload`, so every model that uses it already has it.
- Rotary tables reused across steps (`781b4737`): Krea-only. Other transformers (Flux2, Flux3, Flux3-Klein, Qwen-Image 2.1) rebuild their tables in the forward pass. The table build is small next to the products, so it was not changed.
- Cezanne GEMM row strips (`c0e92e15`): gated to Krea's own matrix shapes (K 6144 or 16384 with N 1536, 6144 or 32768). Krea's measured gain was about 4%. Other models would need their own shape tuning.

## SDXL, where the time goes (2026-12-31, provisional, busy PC)

> **Later the same day:** the attention was a gap of its own, and is closed: SDXL is about a fifth faster ([heads of 64 values](2026-12-31-attention-64-wide-heads.md)). The conclusion below that only kernel work with a small gain was left is out of date.

One run, NoobAI-XL 1.1, 768 x 768, eight steps, one pass, Vulkan, with `STINGRAY_PROFILE_GPU_SPLIT=1` and `STINGRAY_PROFILE_VAE=1`: total 79.8 s.
- Submit and wait for the GPU: 63.8 s over 138 submits (the GPU is the cost, not the processor).
- Buffers created: 2,014 (10.6 GB), creating and freeing them 7.5 s over all threads. Most of these are the model's weights, uploaded once per process (live memory at the end is 5.0 GB, with 1,815 live tensors). Intermediates are few, so this is a fixed cost for a fresh process.
- VAE decode: 8.5 s (stages 0.6, 2.0, 3.5 and 1.6 s; attention on the processor 0.4 s). It already runs on the card, through the resident decoder, so this is convolution compute.

Tried and not kept: returning freed buffers to the device pool outside image batches. Buffer creation barely changed (2,014 to 1,977), the time moved from 7.5 s to 6.4 s, and the total from 79.8 s to 71.9 s, which is inside the noise. Reverted (the change was never committed).

Ceiling: the 2026-10-10 GEMM log in `docs/4-performance/gpu/vulkan-gemm/vulkan-gemm.md` puts the reference at 1,189 GFLOP/s on the 1024 x 3072 x 12288 product and ours at about 980 (79 ms). Large shapes are close to the reference, so the remaining SDXL headroom is kernel work with a small expected gain, not a default to change. Not started.

## Kernel headroom check (2026-12-31)

The existing `SdxlConvLadderBenchmarkTests` (heavy, opt-in) reports the UNet's 3 x 3 implicit-GEMM convolutions at the same order as the matrix products (its comment: 640 to 1,000 GFLOP/s against the GEMM ladder's range). So the UNet's convolutions are not a separate, low-efficiency path, and a convolution rewrite has no obvious gap to close. Not run again here; the comment in that test records the numbers.

