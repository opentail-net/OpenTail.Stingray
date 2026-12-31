# Qwen-Image 2.1 Turbo Q5_K_M: where a 512 x 512 picture's time goes (2026-12-31)

Measured on this machine (AMD integrated GPU shared with other work, so the timings are directional; each product timing is the best of three runs). The owner approved speed work on Krea-2 Turbo and Klein; this file records the Qwen-Image 2.1 Turbo measurements that came out of the diffusion survey.

> **Corrected later on 2026-12-31.** Two things below are wrong. (1) The denoising time of 92.4 s also holds reading the prompt through all blocks on the processor and loading the weights, so "11.5 s a step" is not the time of a step.
> (2) The MLP up product is twice as wide as assumed (2 x 12288, the gate and the values), so a block has about 447 GFLOP of products, not 344, and the check "9.2 s a step" is too low. The table of single products stands.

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

With the real Q5_K weights the same products take longer when each one is run on its own (best of three, `QwenImage21QuantProductBenchmarkTests`, single submissions):

| Product [1024 rows] x [K x N] | Q4_K ms | Q5_K ms | F16 ms |
|---|---|---|---|
| 1024 x 4096 x 4096 | 19.5 | 25.5 | 20.0 |
| 1024 x 4096 x 12288 | 53.5 | 72.4 | 59.0 |
| 1024 x 12288 x 4096 | 64.6 | 70.9 | 57.0 |

Those single-call figures overstate the cost in a render. The render batches each block, and inside a batch the Q5_K weights' scratch buffer is reused. A follow-up measurement (four products per submission, medians, separate runs) gives:

| Product | Q4_K ms | Q5_K ms (now) |
|---|---|---|
| 1024 x 4096 x 4096 | 17.4 | 18.8 to 19.0 |
| 1024 x 4096 x 12288 | 50.7 | 55.9 to 56.1 |
| 1024 x 12288 x 4096 | 59.9 to 60.2 | 56.3 to 56.5 |

So in a batch, Q5_K is about 8 to 11 percent behind Q4_K on the two wide shapes, and level on the third. The single-call gap is mostly the fresh scratch buffer that each unbatched call allocates, not the decode.

## What this does and does not say

- Attention is about 10 percent of the denoising time. Doubling its speed would save about 5 s of 105 s.
- Q5_K against Q4_K in a batch: about 8 to 11 percent on the two wide shapes. An estimate for the whole render, extrapolated from the per-tensor split of the Q5_K_M file (Q5_K covers most attention, `gate_up` and `out` tensors; the rest are Q6_K or Q8_0), is about 3 s of 105 s at most. That estimate has not been measured in a render.
- Tried, not kept (subagent, 2026-12-31, provisional timings on the shared iGPU):
  - An unpack that reads 16 weights per thread with bit-operations: bit-identical output, no measurable gain.
  - The same with 4 weights per thread: no gain.
  - A direct packed Q5_K kernel in the style of the Q4_K one: 0.5 and 2.2 ms faster on the first two shapes, 3 to 4 ms slower on the third. Its output differs from the current one by about 8.6e-4 relative, which is above the 1e-4 limit set for this check. It also needs a change to the backend's dispatch, so it was not wired in.
- The earlier estimate that the Qwen-Image block copies its attention output into slices does not apply to the 2.1 Turbo path. That copy exists in the earlier Qwen-Image model (`QwenImage/QwenImageModel.cs`), not in `QwenImage21/`.
- New parity coverage: `QwenQ5ProductParityTests` (Tests.Vulkan) checks Q5_K products on all the paths the picture takes (1 row, up to 16 rows, the small and half-precision tiles, and the 1024-row unpack path) against a double-precision reference. 5 of 5 passed on this machine, 2026-12-31.

## Open

- Q5_K kernel: no change kept. The faster direct packed kernel (2 to 4 percent on two shapes) changes the output by about 8.6e-4 relative. Owner decision, 2026-12-31: not accepted; the kernel is not wired in.
- Attention kernel: about 5 s at most of 105 s; not started.
- Prompt encoding at 6 s and VAE decode at 5 s are the other fixed costs; not started.
