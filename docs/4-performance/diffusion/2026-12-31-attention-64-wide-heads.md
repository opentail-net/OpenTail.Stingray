# Faster attention for SDXL and Stable Diffusion 3.5 (2026-12-31)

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

## Also found

- **The timestamp profile counted too much.** `BeginTimestampAccumulation` added the last recording before it once more: 11.2 s of segments for a forward of 7.3 s. Fixed; now 5.5 s of segments in 5.75 s.
- **The matrix product is not at the chip's limit**, as was written on the same day. `SgemmAheadF16` reaches 1.8 to 1.9 TFLOP/s. Reading every value from the cache changes nothing (1.96), so memory is not what holds it back; the sums
  alone, without filling the tiles, would run at 2.7. Two ways to fill the tiles more cheaply were slower: rows multiplied by rows 0.78 TFLOP/s, blocks of 4 by 4 turned around in registers 1.5 to 1.6. Open.
- SDXL at 1024x1024 after this change, by part: feed-forward 1.9 s, self-attention 1.7 s, ResBlocks 1.3 s, cross-attention 0.5 s. Its matrix products run at 1.6 to 1.8 TFLOP/s.
