# Faster attention for SDXL, Stable Diffusion 3.5 and Stable Diffusion 1.5 (2026-12-31)

`AttentionAhead64` in `Shaders.cs`. The attention kernel of 2026-12-24 (T1i in the [picture plan](2026-12-23-picture-model-comparison-plan.md)) covered heads of 128 values only. SDXL and SD 3.5 Medium have heads of 64 and
stayed on `MultiHeadAttentionTiled64_FP16`, at 0.27 to 0.29 TFLOP/s. All SDXL checkpoints use it: base, Turbo, Lightning, Pony, NoobAI, Illustrious.

Ryzen 5700G, integrated graphics, quiet PC, old and new in turn.

| | Before | After |
|---|---|---|
| DreamShaper XL Lightning, 1024x1024 in one pass, 5 steps, whole picture (files in memory, two runs before, one after) | 89.6, 89.6 s | 71.8 s |
| SD 3.5 Medium Q4_K_M, 512x512, 8 steps, whole picture (two runs before, one after) | 44.0, 44.3 s | 35.1 s |
| SDXL base, one pass of the network at 1024x1024 | 7.34, 7.36 s | 5.75 s |

The first new run of each picture (83.0 and 47.3 s) also read the checkpoint from the disk and is not counted.

One attention, with packing its inputs, medians of 7:

| Rows, keys, heads | Before | After |
|---|---|---|
| 4096, 4096, 10 (SDXL 1024x1024, outer blocks) | 152.4 ms | 55.9 ms |
| 1024, 1024, 20 (SDXL 1024x1024, inner blocks) | 20.4 ms | 8.3 ms |
| 1178, 1178, 24 (SD 3.5, 512x512) | 32.0 ms | 13.4 ms |
| 4096, 77, 10 (SDXL, the prompt) | 3.8 ms | 2.8 ms |

**How exact.** Relative error against double precision 3.8e-4, the same as the old kernel. The first version kept the wider kernels' short half-precision sums: 41 instead of 53 ms for the largest case, but an error of 7.6e-4, so
it was not kept. Sums and softmax are fp32 now (`WIDE_SUMS`). Tiles with scores above 100 go to an fp32 kernel, as before for the wider heads. The pictures are the same by eye; mean difference 1.2 of 255 (DreamShaper) and 0.3 (SD 3.5).
The kernels for heads of 128 and 256 compute what they did.

`STINGRAY_ATTN64_LEGACY=1` brings the old kernel back for comparisons.

Tests: `VulkanAttention128Tests` 22 of 22 (8 new, heads of 64), `SdxlUNetGpuParityTests` 6 of 6, `Sd3ConformanceTests` 4 of 4, `VulkanShaderTests` 108 of 108, `VulkanPrecompiledShaderTests` 3 of 3, `ImageCommandSmokeTests` 6 of 6.

## Stable Diffusion 1.5: heads of 40, 80 and 160 values

`FlashAttention40`, `80` and `160` in `Shaders.cs`: the fp32 kernel with each head filled up with zeros to 64, 128 or 256 values. The half-precision kernel would have been 4e-4 to 7e-4 off here, where the old kernels were exact to 1e-6,
so it is not used. The new ones agree with double precision to 7e-7.

| | Before | After |
|---|---|---|
| SD 1.5, 512x512, 20 steps, whole picture on the GPU (files in memory) | 54.0, 53.9 s | 47.1 s |
| The same picture on the CPU | - | 129.6 s |
| One pass of the network | 1234 ms | 1069 ms |
| - of that, self-attention | 494.5 ms | 328.7 ms |
| One attention with 4096 rows, 8 heads of 40 | 96.5 ms | 48.6 ms |
| One attention with 1024 rows, 8 heads of 80 | 20.2 ms | 6.9 ms |
| One attention with 256 rows, 8 heads of 160 | 4.9 ms | 1.8 ms |

The first new run (54.1 s) also read the checkpoint from the disk and is not counted. Mean difference between the pictures 0.1 of 255, at most 17. Inside the network the saving for 4096 rows is 24 ms a block, not the 48 ms of the kernel
on its own. Why is open.

Tests: `VulkanAttention128Tests` 31 of 31 (9 new), `Sd15GpuParityTests` and `ControlNetTests` 5 of 5, `VulkanShaderTests` and `VulkanPrecompiledShaderTests` 111 of 111.

## Longer runs and the C++ engine

| | Time |
|---|---|
| SD 3.5 Medium, 512x512, 20 steps | 76.3 s (115.8 s earlier in December) |
| NoobAI (SDXL), 1024x1024, 25 steps, guidance 5.5 | 309 s |
| DreamShaper XL Lightning, 1024x1024, 5 steps, guidance 2: Stingray | 71.8 s |
| The same with stable-diffusion.cpp `addada6`, Vulkan, same PC | 166 s with the files read from the disk, 155 s without |

One checkpoint and one size: no general claim about the two engines follows from it.

## Also found

- **The timestamp profile counted too much.** `BeginTimestampAccumulation` added the last recording before it once more: 11.2 s of segments for a forward of 7.3 s. Fixed; now 5.5 s of segments in 5.75 s.
- **The matrix product is not at the chip's limit**, as was written on the same day. `SgemmAheadF16` reaches 1.8 to 1.9 TFLOP/s. Reading every value from the cache changes nothing (1.96), so memory is not what holds it back; the sums
  alone, without filling the tiles, would run at 2.7. Two ways to fill the tiles more cheaply were slower: rows multiplied by rows 0.78 TFLOP/s, blocks of 4 by 4 turned around in registers 1.5 to 1.6. Open.
- SDXL at 1024x1024 after this change, by part: feed-forward 1.9 s, self-attention 1.7 s, ResBlocks 1.3 s, cross-attention 0.5 s. Its matrix products run at 1.6 to 1.8 TFLOP/s.
