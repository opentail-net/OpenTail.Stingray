# Qwen-Image 2.1 Turbo Q5_K_M: where a 512 x 512 picture's time goes (2026-12-31)

Measured on this machine (AMD integrated GPU shared with other work, so the timings are directional; each product timing is the best of three runs). The owner approved speed work on Krea-2 Turbo and Klein; this file records the Qwen-Image 2.1 Turbo measurements that came out of the diffusion survey.

## One render, stage by stage

`stingray image`, `qwen-image-2.1-turbo-Q5_K_M.gguf`, 512 x 512, 8 steps, guidance off, seed 43, `--backend vulkan`. Stage times from a temporary timer added to the pipeline (removed again; the committed code is unchanged):

| Stage | Time |
|---|---|
| Prompt encoding (Qwen3-VL-8B on the processor) | 6.1 s |
| Transformer open | 0.0 s |
| Denoising, 8 steps | 92.4 s (11.5 s a step) |
| VAE decode | 5.2 s |
| Whole picture | 105.0 s (wall 105.8 s; the loading before it is not in the stage times) |

Device memory peak (`STINGRAY_PROFILE_GPU_SPLIT=1`): 5384 MB, which is about the size of the Q5_K_M file (5.39 GB). The weights stay quantized on the device.

## One block of the denoising loop

The Qwen-Image 2.1 Turbo model is 32 blocks, hidden 4096, 32 heads of 128, MLP 12288. At 512 x 512 there are 1024 image rows and 256 text tokens.

Joint attention, one block, `MultiHeadAttentionTiled` alone (1024 queries, 1280 keys): 41.9 ms, 512 GFLOP/s.

Products of one block (Q, K, V, O at 4096 x 4096, MLP up 4096 x 12288, MLP down 12288 x 4096), F16 weights: 198 ms, 1736 GFLOP/s.

With the real Q5_K weights the same products take longer (best of three, `QwenImage21QuantProductBenchmarkTests`):

| Product [1024 rows] x [K x N] | Q4_K ms | Q5_K ms | F16 ms |
|---|---|---|---|
| 1024 x 4096 x 4096 | 19.5 | 25.5 | 20.0 |
| 1024 x 4096 x 12288 | 53.5 | 72.4 | 59.0 |
| 1024 x 12288 x 4096 | 64.6 | 70.9 | 57.0 |

Per block: products with Q5_K about 245 ms, with F16 about 196 ms, attention about 42 ms.

Check against the render: 32 blocks x (245 + 42) ms = 9.2 s a step, plus the small per-block operations (norms, rotary, gates, activations), which account for the rest of the 11.5 s a step. So the Q5_K products are the largest single cost, and they run about 30 percent slower than the Q4_K products on the same shapes.

## What this does and does not say

- Attention is about 10 percent of the denoising time. Doubling its speed would save about 5 s of 105 s.
- The Q5_K product is about 30 percent slower than Q4_K on the two wide shapes. If it matched Q4_K, the denoising loop would save about 12 s (about 12 percent of the picture). This is the largest measured lever for this model.
- The kernel difference is in the Q5_K decode: a Q5 block has the high bits in a separate array, so each group of values needs an extra word read and extra integer work. Whether that is what limits the kernel is a hypothesis until a change measures it.
- The earlier estimate that the Qwen-Image block copies its attention output into slices does not apply to the 2.1 Turbo path. That copy exists in the earlier Qwen-Image model (`QwenImage/QwenImageModel.cs`), not in `QwenImage21/`.

## Open

- Q5_K decode optimisation (a shader change, `scripts/gen-spirv.ps1` to regenerate the table). Keep only if the products get measurably faster on all three shapes and the parity checks pass.
- Attention kernel: about 5 s at most; not started.
- Prompt encoding at 6 s and VAE decode at 5 s are the other fixed costs; not started.
