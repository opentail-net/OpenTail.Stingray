# Models to take over from ComfyUI's list

Owner's request of 2026-12-24: look through what ComfyUI covers for pictures, video and music, leave out old and disused models, download the good ones and adopt them.
**Order (owner):** Mage-Flow Turbo, MiniMax-H3-Image, MOSS-Image, then the rest. Files go to `F:\_models\diffusion\<model>\`.

Nothing below is built yet unless its box is ticked.

## How they were chosen

ComfyUI's `comfy/supported_models.py` (0.50.0, commit `934c2c6`) has 116 classes, 55 of them families of their own. Downloads are Hugging Face's figure for the last 30 days, read on 2026-12-24.

| # | Model | Downloads | Transformer | Prompt reader | Picture or sound converter | Steps |
|---|---|---|---|---|---|---|
| 1 | Mage-Flow Turbo, and Edit Turbo (Microsoft) | 146 K | 12 of Qwen-Image's blocks, 8.2 GB BF16 | Qwen3-VL 4B: **have** (Krea-2's) | Mage-VAE, 0.3 GB: new | 4 |
| 2 | MiniMax-H3-Image, draws and edits | 5.3 M, GGUF 948 K | 12.7 GB Q4_K_M | Qwen3-VL 32B, or the 4B we **have** with P-H3's text connector (0.3 GB) | its own, 1.2 GB: new | 6, fixed noise levels |
| 3 | MOSS-Image SFT | 5.2 M, GGUF 479 K | 42 blocks of 3072, 3.2 GB Q4_K_M | Qwen3.5 9B: engine **has** the architecture | FLUX.2's: **have** | 50 guided by its makers, 20 in stable-diffusion.cpp's script; 8 unguided with a community add-on that calls itself work in progress |
| 4 | Ideogram 4.6 dev, draws and edits | 569 K | 5.8 GB Q4_K_M | Qwen3-VL 8B: **have** | FLUX.2's: **have** | 12 |
| 5 | SeedVR2 3B, enlarges and sharpens | 1.8 M | 6.8 GB FP16 | none | its own: new | not read yet |
| 6 | YuE2 3B, songs | 244 K, GGUFs 591 K and 253 K | 7.8 GB BF16, all in one file | in the file | in the file | not read yet |
| 7 | ACE-Music V1 Flash, songs | 198 K, GGUF 166 K | 6.8 GB Q8_0, all in one file | in the file | in the file | not read yet |

**Left out**
- Chroma, HiDream, Lumina 2, OmniGen2, Hunyuan Image 2.1, Mochi, CogVideoX: older, and little used now.
- FLUX.1 Kontext, Qwen-Image-Edit 2509 and 2511: the editors we have are newer.
- MiniMax H3 (video with sound, 38 M downloads): video is out of scope for now (owner). A foundation from 2026-10-03 is in `src/OpenTail.Stingray.Diffusion/MiniMaxH3`; it was never run on real weights.
- Ming-Image: uses Z-Image's blocks, but its prompt reader is 12.8 GB or more.

**Beside the models:** add-ons (LoRA) for the newer families. One collection for Krea-2 had 1.4 M downloads, one for Z-Image 536 K. Krea-2 comes first; the work is tracked in the [picture model plan](../4-performance/diffusion/2026-12-23-picture-model-comparison-plan.md).

## Contracts this must satisfy

- `IDiffusionPipeline.Generate(ImageGenerationRequest)`: writes the picture to `OutputPath`; `Steps` of -1 and `Guidance` of 1 mean "the model's own default"; reports `Progress` and `StatusCallback`; honours `Upscaler`. A field the family cannot use (`InitImagePath`, `MaskImagePath`, `ControlImagePath`) must be refused before the run, not ignored.
- `ImageCommand.RunNative` picks the family by file name, in a fixed order that ends in FLUX.1. A new family needs its own test there, and `ReadsInitImage`, `DrawsTwice` and `UnusableOptions` must give the right answer for it.
- `IWeightLoader`: weights stay as the file has them and are read when needed; `ReleasePages` gives the file's pages back.
- On a graphics chip: the blocks go up only when they fit (`QuantizedGpuUpload.BlocksFitOn`), otherwise the processor does the work and the status line says so.
- Models are loaded one after another, so that the prompt reader is gone before the transformer is read.
- Prompt ids must equal the reference's before any picture is compared.

## Each model is done when

1. Its prompt ids, one transformer pass and its converter match a reference on the same input, and the numbers are written here.
2. Four pictures (fisherman with a sign, three bottles, hands, a group of people) are looked at beside stable-diffusion.cpp's and our best models'.
3. It is timed on the chip and the processor with files in memory, with peak memory.
4. Fast tests on small made-up weights are in `Tests.Diffusion`; a command is in the download guide and its picture in `scripts/check-images.ps1`.
5. A speed pass and a pass for duplicate code are done.
6. The owner has seen the pictures and said whether it is admitted. STATUS, README and stars follow after that.

**Reference.** ComfyUI's source is in `C:\Git-Public\example\ComfyUI` (read only, not installed). Our checkout of stable-diffusion.cpp (`3c7d6a5`, 2026-12-12) has `mage_flow.hpp` and `minimax_h3.hpp`, but no `moss_image.hpp`.
- [x] R1. The `sd-cli.exe` built there was from 2026-09-27, older than the checkout; a current one is built outside the repository (Release, Vulkan, no BLAS). **For comparing numbers it is run with `GGML_VK_DISABLE_F16=1`:** with half precision, its default, one step of the first Qwen-Image is 3% too large, and its processor run rounds the inputs of products to 8 bits (0.996 from its own graphics path).

## Downloads

- [ ] D1. 19 files, 69.1 GB, each checked against the checksum on its page. (Running since 2026-12-24.)

## 1. Mage-Flow Turbo

Read in ComfyUI's `ldm/mage_flow/model.py`, `ldm/mage_flow/vae.py` and `text_encoders/mage_flow.py`.

**The same as our Qwen-Image:** the block (24 heads of 128, 3072 wide), the rotation's axes 16, 56, 56, the time embedding, the last layer, and the prompt template with its 34 dropped tokens.

**Different**
- One token per latent cell (128 channels at 1/16 of the size); Qwen-Image packs 2x2 cells of 16 channels.
- Prompt tokens are not rotated (position 0). Qwen-Image counts them up from half the picture's longer side.
- Picture positions start at `-(n - n / 2)`, which differs from Qwen-Image for odd sizes.
- The prompt is the last layer *after* the final norm, 2560 wide. Krea-2 reads twelve layers before it.
- The time and the table of its frequencies are rounded to BF16, as the model was trained that way.
- Noise levels: shift 6, four Euler steps, no guidance.

Steps
- [x] M1. (Done 2026-12-24. The comparison also found two faults in the first Qwen-Image, see [STATUS](../STATUS.md).) Read our `QwenImageModel` against this list. Its sizes are constants (`InChannels` 64, `ContextDim` 3584, `PatchSize` 2): make them parameters, so that both models share one block on both devices. Qwen-Image's pictures must not change.
- [x] M2. Prompt states against the reference, "a red apple on a wooden table": 12 tokens in both, cosine 0.9974 to 0.9996 each. (Both read a Q4_K_M file; the rest is their rounding.)
- [x] M3. One pass of the transformer from the reference's noise and prompt states, 256x256: **relative L2 0.0024 on the processor, 0.0069 on the chip** (`MageFlowRealWeightsTests.OneStep_MatchesTheReference`). The reference needs `--type f32` and `GGML_VK_DISABLE_F16=1` for this; its default is 1.5% off at 32 bits and draws grey noise at half precision on the Radeon 5700G.
  - **Found on the way:** this model's numbers are very large (up to 8e8 between blocks, 1e5 in the attention's values). Our attention kept values at half precision (at most 65,504) and overflowed from the sixth block on. Values are now stored divided by 16, and tiles with still larger ones go to the full-precision program. This holds for every model with heads of 64 or 128; test: `MultiHeadAttentionTiledGpuParityTests.ValuesOfAnySize_MatchCpuReference`.
- [x] M4. (Encoder and decoder: a photo there and back, 32.5 dB. The decoder also gives clean pictures from the transformer.) Mage-VAE, decoder: a small decoder (three residual blocks, two attention layers in windows of 32), 21 convolution blocks modulated at time 0, then a small network per 16x16 patch. One pass, no noise.
- [ ] M5. Pipeline, command line, tests, pictures, times. **First pictures 2026-12-24**, before any speed work, one run each with downloads running, files in memory, with loading, on the chip:

  | Prompt | Size | Seed | Time | Peak memory | Seen |
  |---|---|---|---|---|---|
  | Fisherman with the sign OPEN | 512x512 | 42 | 16.2 s | 8.1 GB | Letters, face, beard and boat right; both hands hold the sign |
  | Pianist's hands | 512x512 | 42 | 15.3 s | 8.1 GB | Natural, fingers right |
  | Three bottles, two lemons | 512x512 | 42, 43 | 15.8, 15.4 s | 8.2 GB | Two bottles both times; one and two lemons |
  | Six friends at a campfire | 512x512 | 42, 43 | 15.2, 15.3 s | 8.2 GB | Faces very good; four friends both times |
  | Bottles; friends | 1024x1024 | 42 | 48.8, 48.2 s | 9.2 GB | Two bottles, two lemons; five friends, faces very good |

  **It does not count.** Nor does it in stable-diffusion.cpp at full precision (two bottles, two lemons, five friends), so this is the model. That program took 37.3, 37.2 and 38.4 s for bottles, friends and fisherman at 512x512 the same evening (`GGML_VK_DISABLE_F16=1`; at its default, 36 s, the pictures are noise).
- [ ] M6. Edit Turbo: the converter's encoder, given pictures as extra tokens with a frame index of 1 and up, and the prompt reader with its eyes. Our Qwen-Image 2.1 editor already does the last two for its own model.
- [ ] M7. Speed and duplicate-code passes, then the owner's word. **Speed, 2026-12-24**, friends at 512x512, seed 42, old and new program in turn, downloads running:

  | | Three runs | Middle | Peak memory |
  |---|---|---|---|
  | Before | 17.8, 17.6, 17.6 s | 17.6 s | 8.1 to 8.2 GB |
  | Blocks placed while the chip draws; decoding while the transformer's memory is given back | 15.7, 15.6, 15.3 s | 15.6 s | 8.3 GB |

  The picture is the same. Splitting the wide middle layer into squares, which helps the 4-bit files, gained nothing at half precision (8.4 s of chip work against 8.2 s) and was taken out again.

  The attention fix touches every model, so all 17 check pictures were drawn again: 16 match the stored ones (28.7 dB or more). SDXL base (20 steps with guidance) drew another fox, 18.6 dB. The build from
  before the fix still draws the stored one (41 dB), so the fix is the cause: values are rounded elsewhere, and many guided steps make that visible. Both pictures are good; the new one is now stored.

## 2. MiniMax-H3-Image

Same family as the video model whose sizes the [older plan](2026-10-03-minimax-h3-port-plan.md) lists, with its own converter. Euler, six steps at the levels 1, 0.96752, 0.88755, 0.75, 0.53277, 0.23201, 0.
- [ ] H1. Read ComfyUI's `ldm/minimax/model.py` and `vae.py` and stable-diffusion.cpp's `ph3_image_connector.hpp`; write the differences from the 2026-10-03 foundation here, and decide whether any of that code is kept.
- [ ] H2. Check that the GGUF holds the last layers for the six steps; stable-diffusion.cpp requires them.
- [ ] H3. Memory and time before building the whole: one block on the chip at the real size.
- [ ] H4. Prompt states with the 4B reader and the connector, transformer, converter, each against the reference.
- [ ] H5. Pictures with the small reader. Its makers' reader is 32B (15.7 GB or more): try it only if the small one falls short.
- [ ] H6. Editing. H7. Speed, duplicate code, the owner's word.

## 3. MOSS-Image

- [ ] O1. Prompt states of Qwen3.5 9B from our engine against the reference (its tokenizer differs from Qwen3's).
- [ ] O2. Transformer (42 blocks, RMS norms, a gated unit called SiTU, two text blocks in front) and FLUX.2's converter.
- [ ] O3. The add-on for 8 steps, through the same code as other add-ons. It has a sampler of its own, and its page says the change is smaller than BF16's rounding: keep it apart from the packed weights.
- [ ] O4. Judge 8 steps against 20 guided ones, which cost five times as many passes. If only the long way is good, the owner decides whether it is worth having.

## 4 to 7

- [ ] I1. Ideogram 4.6: read `ldm/ideogram4/model.py` (34 blocks of 4608), then plan as above. Its strength should be writing in pictures: compare with Krea-2 on signs.
- [ ] S1. SeedVR2: read `ldm/seedvr`, then compare with the second pass and Real-ESRGAN on the same small picture, for faces above all.
- [ ] Y1. YuE2: read `ldm/yue2/model.py` and `text_encoders/yue2.py`.
- [ ] A1. ACE-Music V1 Flash: read `ldm/ace/music_flash.py`, and compare with our ACE-Step 1.5 code for what can be shared.

## Risks

- F: gave wrong data once and stopped answering on 2026-12-23: hence the checksums.
- MiniMax-H3-Image is the largest so far. With 64 GB shared by processor and chip it may fit but be slow; H3 finds out first.
- Everything is measured on one PC with integrated graphics.
