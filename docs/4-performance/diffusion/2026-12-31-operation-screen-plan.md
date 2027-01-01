# Operation by operation: Klein, Z-Image, Krea-2, FLUX.1 and Chroma (2026-12-31)

Goal: faster pictures of the same quality on the Ryzen 5700G's integrated graphics. Each operation of a block was timed at the model's real sizes (512x512) and compared with the best rate of its kind: matrix products 1.9 to 2.0 TFLOP/s,
attention with heads of 128 values 0.9, everything else 30 to 40 GB/s. SDXL, SD 3.5 and SD 1.5 were done the same way before: [faster attention](2026-12-31-attention-64-wide-heads.md).

## What the screen shows

| Model | A block | Matrix products | Attention | The rest |
|---|---|---|---|---|
| Klein 4B (FP16), 1536 rows | 239 ms | 194 ms, 1.92 to 1.95 TFLOP/s | 32 ms | 12 ms |
| Klein 9B (Q4_K), 1536 rows | 409 ms | 345 ms, 1.94 | 48 ms | 16 ms |
| Krea-2 (Q4_K), 1052 rows | 531 ms | 468 ms, 1.78 to 1.99 | 45 ms | 18 ms |
| Z-Image (Q4_0), 1060 rows | 269 ms | **224 ms, 1.54 to 1.75** | 28 ms | **17 ms** |
| FLUX.1 and Chroma (Q4_K), 1536 rows | 257 ms | 178 ms, 1.87 to 2.02 | 49 ms (see below) | **30 ms** |

- No kernel is far behind any more, as those of SDXL and SD 1.5 were. What is left are smaller things.
- The attention times of Krea-2, Z-Image and FLUX.1 in this table are too high: their rotation tables were random numbers, which made the scores grow until part of the work went to the slower exact kernel. On clean inputs it is about
  30, 19 and 31 ms.
- Whole pictures, files in memory: Klein 4B 37.7 s, of which 6.3 s reading the prompt on the processor; Klein 9B 72.7 s, 11.0 s; Krea-2 100.2 s, 6.4 s; Z-Image 44.1 s.

The same for the other models (a product in Q4_K throughout, though some of their layers are Q6_K, which is 5 to 20% slower):

| Model | A block | Matrix products | Attention | The rest |
|---|---|---|---|---|
| Ideogram 4.6, 1152 rows | 359 ms | 302 ms, 1.74 to 2.04 TFLOP/s | **42 ms, 0.59**: heads of 256 values, whose kernel works on 32 rows at a time instead of 64; heads of 128 take 28 ms for the same work | 16 ms |
| FLUX.3 Klein, 1536 rows | 234 ms | 192 ms, 1.91 to 2.02 | 32 ms, 0.90 | 10 ms |
| MiniMax-H3-Image, 512 rows | 220 ms | 202 ms, 1.71 to 2.04 | 10 ms, 0.73 | 7 ms |
| MOSS-Image, 1152 rows | 173 ms | 144 ms, 1.52 to 1.94 | 19 ms, 0.86 | 10 ms |
| Chroma1 Radiance's pixel head, a pass | 860 ms and the processor's part | 719 ms, 1.72 (Q8_0) | - | 140 ms to copy 800 MB to the processor |

## To do, in this order

- [x] **1. Z-Image: packed Q4_0 weights read by the product itself**, as for Q4_K, instead of unpacking them before every product. All Q4_0 files.
- [x] **2. Z-Image: fused steps**, as Klein has them: split, norm and rotation in one; the two halves of the feed-forward as one product; its gate in the next product.
  - **Items 1 and 2: 41.2 and 41.8 -> 38.1 and 38.6 s** for a whole picture (512x512, 4 steps, files in memory). stable-diffusion.cpp takes 67.6 and 65.1 s with the same files, prompt and settings.
  - Accuracy is the same. Eight real passes of the network against the processor's full precision: 0.49% off on average before and after, and the new one is closer in 6 of the 8. One product: 8.4e-4 off, 8.6e-4 before.
    The picture itself moves by 3.7 of 255 on average (a tool on the jacket is gone, the sign and the face are the same), as it does with any other rounding: the processor's own picture is 4.1 from the old one and 6.0 from the new one.
  - Q3_K, Q5_K, Q6_K and Q8_0 weights are still unpacked before each product, now rounded to the nearest half-precision number instead of towards zero. That moves the picture of FLUX.3 by 0.2 of 255 on average and of Qwen-Image 2.1 (Q5_K_M) by 1.0.
- [x] **3. FLUX.1 and Chroma: fused steps.** Single blocks: bias, split, norm and rotation in one; bias, GELU and joining in one. Double blocks: the same split, and no copy of the picture's rows.
  - A single block's small steps: 26 -> 10 ms. **Chroma Flash 155.5 and 155.6 -> 144.5 s** for a whole picture (512x512, 8 steps), 7% less. The new program's first run, with its files still on the disk, took 161.1 s and is left out.
  - The picture moves by 1.5 of 255 on average. The fused steps match the separate ones (`FluxGpuParityTests`).
- [x] **4. Krea-2, the owner's most used model: attention without copying the keys and values four times.** The usual attention kernel now lets four query heads share a head of keys and values, on its slower exact route too. A step
  14.66 -> 14.32 s, a picture 95.2 -> 93.3 s. It replaces the experiment `STINGRAY_VULKAN_JOINT_GQA`, which was slower and not exact.
- [x] **4b. More for Krea-2 without changing a number:**
  - One conversion of a block's input for its queries, keys, values and gate instead of four (`SgemmEach`): a step 14.38 -> 14.25 s. Also in FLUX.3, Qwen-Image 2.1, Ideogram, MiniMax-H3, MOSS and SeedVR2.
  - The picture is decoded while the transformer's memory is given back (`ReleaseBeside`, integrated graphics only): both together 3.0 -> 2.1 to 2.4 s.
  - A prompt reader that is used once no longer touches all its weights first: 2.32 to 2.50 -> 2.08 and 2.16 s. Also in Mage-Flow, MiniMax-H3, Qwen-Image 2.1, Ideogram and MOSS.
  - **Together with item 4: 95.2 -> 91.4 s**, 7.5 -> 7.4 GB at the peak, and the same picture byte for byte. Qwen-Image 2.1: 84.4 -> 83.6 s and 8.4 -> 7.7 GB, FLUX.3 98.5 -> 98.2 s, both byte for byte the same as without these changes.
- [x] **4c. Krea-2: adding a part's result, the next norm and the conversion in one step (`AddNormSgemm`); the attention's gate in the conversion (`SgemmSigmoidGate`).** 4.92 -> 3.14 ms (twice a block) and 3.15 -> 1.73 ms.
  **91.2, 91.3 and 91.2 -> 90.0, 90.5 and 90.5 s**, a step 14.26 -> 14.13 s, the same picture byte for byte. Pictures with an add-on keep the separate steps.
  **At 1024x1024 all of today's changes together: 417.3 -> 399.3 s** (one run each), 9.4 -> 9.1 GB, the same picture byte for byte.
- [x] **5. Norm and rotation in one step for the blocks that still take two** (MiniMax-H3-Image, Ideogram 4.6, MOSS-Image, FLUX.3 Klein, Qwen-Image 2.1, SeedVR2): measured, **not worth it**. About 1 of 170 to 360 ms a block.
- [x] **6. The models that were not covered yet**: timed the same way, see the second table. Their blocks are close to the best rate too. What is left there: Ideogram's attention, and Radiance's pixel head, half of which runs on the processor.
- [x] **7. The prompt of Klein 4B and 9B: the graphics chip does most of the filling rows** (`Qwen3FillingRows`). Klein reads every prompt as 512 rows, and the ones after its words see only the words. The chip takes the last whole 128s of them, the
  processor the others and the words, at the same time; the weights go through three layers' worth of buffers. (FLUX.3 already reads one filling row and repeats it.)
  - **Klein 4B 37.4, 37.5 and 37.4 -> 34.4, 34.6 and 34.3 s, Klein 9B 68.4, 68.1 and 68.2 -> 63.9, 63.8 and 63.0 s**, in turn, the same memory. The prompt alone: 5.6 -> 3.4 s and 9.2 -> 4.8 s.
  - All in full precision (`SgemmFull`, `AttentionFull`). Against a calculation in double precision through all 27 layers of the 4B, on a sample of rows, the chip is 3.3e-5 off and the processor 4.1e-5.
  - The picture against the one drawn wholly on the processor, mean difference of 255: 4B 0.20 before, 0.34 now; 9B 0.73 before, 0.76 now.
- [x] **8. The same prompt on the processor, same numbers**: no keys and values for filling rows, which nobody looks at: 0.3 to 0.5 s less, the same picture byte for byte. Now part of item 7, and what a PC without an integrated graphics chip gets.
  Not done: avoiding a page fault for every 4 KB of weights; the processor now does a quarter of the rows, so it would save less than the 0.3 to 0.8 s estimated.
- [ ] **9. Then speech: a scan only.** Time the stages of each engine once, compare with the best rate of its kind as here, and take up only what promises a clear gain. Known leads are in [the current work list](../../00-current-work.md)
  (Qwen3-TTS's predictor and codec). No long project without a measured reason.

Every item: the old and the new program in turn, at least two runs each, files in memory; the picture compared; the tests of the changed code; commit and push. A gain that costs accuracy is not taken (owner, 2026-12-31).

## Which models are covered

| Models | Looked at operation by operation? | Open |
|---|---|---|
| SDXL, SDXL-Turbo, DreamShaper, Juggernaut, RealVisXL, NoobAI | yes, faster | - |
| Stable Diffusion 1.5, Realistic Vision | yes, faster | - |
| Stable Diffusion 3.5 | yes, faster | - |
| Z-Image | yes, faster | - |
| FLUX.1, Chroma1 HD, Flash and Base | yes, faster | - |
| Krea-2 | yes, faster | - |
| FLUX.2 Klein 4B and 9B | yes, faster | - |
| Qwen-Image 2.1 Turbo | [products and attention](2026-12-31-qwen21-turbo-q5-time-breakdown.md) | - |
| FLUX.3 Klein | yes (97 s, 16 steps) | - |
| MiniMax-H3-Image, MOSS-Image | yes (52 and 71 to 84 s) | - |
| Ideogram 4.6 | yes (34 s) | its attention, 4% at most |
| Chroma1 Radiance | yes (640 to 686 s) | its pixel head |
| Mage-Flow Turbo | its blocks are those of the first Qwen-Image; not timed one by one (15 to 19 s, the chip at work for half of it) | - |
| SeedVR2 | the same operations as above, not timed one by one (36 s) | - |
| The first Qwen-Image | **no**, replaced by 2.1 | - |
| Wan 2.2, HunyuanVideo, LTX-Video | **no**, video is of low interest (owner) | - |

## Tried, no gain

- **Bigger tiles for the matrix product** (128x128, 64x256, 128x256 outputs instead of 64x128): the same at best (1.94 against 1.95 TFLOP/s), otherwise 5 to 60% slower. The present tile stays.
- **Another share of the product per thread** than 4 rows by 8 columns: 8x8 and 4x16 run at 1.27 to 1.76 TFLOP/s against 1.87 to 2.04, 8x16 at 0.3; tiles with 64 threads at 0.7 to 1.0. The present share stays.
- **Norm and gated sum reading four numbers at a time** instead of one: no faster, both already run at the memory's speed (35 to 42 GB/s).
- **Keeping compiled GPU programs between runs**: the driver already does. Seventeen programs take 1040 ms the very first time and 7 ms in every later process. So the first run after an update is about a second slower.
- **Klein's prompt in half precision**, with the product of the picture transformers: as fast as the way that was taken, but not as good. That product divides its inputs by 128, and Qwen3's normalised rows are around 0.03, so they lost digits: 0.0024 off
  a product, and the filling rows ended 23% off. A scale for each row made it 0.0006 and 2%, and still the 4B's picture was 3.3 of 255 away from the full-precision one. **For a language model use `SgemmFull` and `AttentionFull`**: half the speed of half precision, twice that of the processor.
- **Klein's transformer uploaded while the last layers of the prompt are read**: 0.1 s for the 4B, nothing for the 9B. The first step is slower because the copying and the chip share the memory, not because the chip waits.
- **Skipping the empty part of the last tile** (Krea-2's 1052 rows fill 16 tiles of 64 and 28 rows of a 17th): 20% slower (41 -> 50 ms), with the threads laid out either way. The test inside the loop costs more than the empty rows.
- **The processor's own product** has little left: 0.62 to 0.72 TFLOP/s, where the same loop with everything in the caches reaches 0.81.
