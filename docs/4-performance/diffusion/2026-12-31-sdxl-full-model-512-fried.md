# Full SDXL models drawn at 512 came out fried (2026-12-31)

Reported from Bullshark's gallery: NoobAI-XL 1.1 pictures with channel splits, horizontal banding and oversaturation.

## Measurements (NoobAI-XL v1.1, seed 42, "a watercolor bunny in a meadow, soft light", Ryzen 5700G iGPU)

| Run | Settings | Result | Wall time |
|---|---|---|---|
| Vulkan, default passes | 512, 12 steps, CFG 5 (second pass on) | fried, 1024 output | 2 min 05 s |
| CPU, same | same | fried, 1024 output | 4 min 12 s |
| Vulkan, no second pass | 512, 12 steps, CFG 5 | fried | 46 s |
| Vulkan, no second pass | 512, 25 steps, CFG 5, Euler ancestral | fried | not timed |
| CPU, no second pass | 512, 25 steps, CFG 5, Euler ancestral | fried | 3 min 36 s |
| Vulkan, single pass | 768, 25 steps, CFG 5, Euler ancestral | clean | not timed |
| Vulkan, single pass | 768, 25 steps, default CFG 5.5 | clean | not timed |
| Vulkan, single pass | 1024, 25 steps, Euler ancestral | clean | 6 min 24 s |
| Vulkan, image-to-image | clean 1024 picture, strength 0.25 | clean (VAE encode is fine) | 2 min 05 s |
| Vulkan, 768 then second pass | 768 base, factor 1.3333 (1024 out) | clean | 5 min 13 s |
| Vulkan, default request after the fix | 512 requested, no pass flags | 768 base, 1024 out, clean | 5 min 16 s |
| Vulkan, single pass | 512 x 768 (the old default for this shape) | recognisable, still over-processed texture | 134 s |
| Vulkan, single pass | 768 x 1152 | clean | 318.6 s |
| Vulkan, default request after the non-square fix | 512 x 768 requested, no pass flags | 768 x 1152 single pass, clean (same picture as the explicit run) | 318.6 s |
| Vulkan, default request after the small-picture fix | 640 x 640 requested, no pass flags | 768 x 768 single pass, clean | 198.0 s |
| Vulkan, single pass | 640 x 640 (the old default for this size) | over-processed, halos and posterised | 133.8 s |

The Dec 24 binary gave a different, still poor, picture; it differs in more than the sampling path, so it does not settle the question.

## Cause

The CLI gave every SDXL checkpoint a second pass for requests of at most 1024 x 1024 pixels, starting from the requested size. For a 512 request that is a 512 first pass. Full models (NoobAI, Pony, RealVis, base SDXL) are fried at 512 on both backends. The second pass keeps that look and enlarges it. Turbo and Lightning models were made for 512 and keep it.

Not the cause: the NoobAI leading timestep offset (Dec 30). With the accepted fox settings (768, 25 steps, CFG 5) it is clean, and that path uses the same offset.

## Change

`SdxlCheckpoint.DefaultPasses`: for a square full-model request below 768, the first pass is drawn at 768 and the second pass takes it to the same final size (512 gives 1024, 448 gives 896). Turbo, Lightning and non-square requests keep the old rule. Used by the CLI (`SdxlPasses`), the Studio worker, the server's picture route and its chat picture tool.

## Open

- Shapes whose 768 short side would exceed 1024 x 1024 (for example 1024 x 512) keep the old rule. Not measured.
- Small pictures with no default second pass (for example 640 x 640) are drawn once with the short side at 768. 640 x 640 was measured fried at its own size; the default request now gives a clean 768 x 768 in one pass (198.0 s).
- Pictures with a mask no longer get the default passes: they are drawn once at the requested size, so the mask still fits. Before this, a small square mask request would have hit the `Generate` check that refuses a second pass with a mask (read from the code, not run).
