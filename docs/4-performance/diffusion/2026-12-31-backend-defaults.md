# Backend defaults for diffusion pictures and clips (2026-12-31)

Owner's question: Vulkan is often faster than the processor; check each model's default and point it at the faster one.

The PC was busy during these runs, so the timings are provisional and directional. The owner accepted them for decisions (2026-12-31).

## Measured on this PC (Ryzen 5700G, integrated Radeon, shared memory)

| Model | Settings | Vulkan | CPU | Same picture? | Default now |
|---|---|---|---|---|---|
| Qwen-Image Q3_K_S (first Qwen-Image) | 256 x 256, 8 steps, CFG 4, seed 42 | 1 min 53 s | 4 min 33 s | yes, mean difference 0.14 of 255 | Vulkan (changed) |
| Wan 2.1 1.3B (one picture) | 256 x 256, 20 steps, seed 42 | 1 min 10 s | 1 min 41 s | yes, mean difference 0.28 of 255 | Vulkan (changed) |
| NoobAI-XL 1.1 (SDXL) | 768 x 768, 25 steps | clean | clean (not timed) | n/a | Vulkan (already) |
| FLUX.2 Klein 4B / 9B | 512 x 512, 4 steps (docs, 2026-12-24) | 38.0 s / 69.8 s | 97.1 s / 190.2 s | n/a | Vulkan (already) |

The Qwen-Image Vulkan run and the Qwen-Image CPU run are from this session. The Klein figures are the ones recorded in `docs/STATUS.md`.

## Decisions

- **First Qwen-Image** (`QwenImage`): Vulkan by default. Same picture on both backends, and Vulkan was about 2.4 times faster in the provisional run.
- **Wan** (`RunWan`): Vulkan by default. Measured on the 1.3B model only. The 5B and 14B models use the same route; they were not measured. The add-on (LoRA) route still uses the processor, as it did before.
- **HunyuanVideo** (`RunHunyuanVideo`): stays on the processor. No timing since the shared speed work of 2026-12-22 and 23, and the 720 fp8 checkpoint is about 13 GB. Open: measure one picture on both backends.
- **FLUX.2 dev** (`VulkanIfAsked` without `byDefault`): stays on the processor. The checkpoint is not on disk. The only measurement (2026-09) showed the GPU path 1.49 times slower than the processor, before the later Vulkan GEMM work. Open: measure once the checkpoint is present.
- **Dead code removed from the help text:** the `slowOnIntegrated` branch of `PickBackend` has no caller that sets it to true, so nothing changes there.

## Tests

- CLI test project (`OpenTail.Stingray.Tests.Cli`, Release): 919 total, 0 failed, 26 skipped (heavy real-model tests, skipped by default), 16 s.

## Open

- Measure HunyuanVideo and FLUX.2 dev when their checkpoints are used.
- Measure Wan 2.2 5B and 14B on both backends before relying on the Vulkan default for them.
