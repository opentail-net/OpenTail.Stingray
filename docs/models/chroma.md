# Chroma1: HD, Flash, Base and Radiance

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [krea-2](krea-2.md), [z-image-turbo](z-image-turbo.md).

**Built and checked on 2026-12-26; the owner has not judged the pictures yet, so none of the four is on the approved list.**

| Property | Value |
|---|---|
| **Provider** | lodestones ([HD](https://huggingface.co/lodestones/Chroma1-HD), [Flash](https://huggingface.co/lodestones/Chroma1-Flash), [Base](https://huggingface.co/lodestones/Chroma1-Base), [Radiance](https://huggingface.co/lodestones/Chroma1-Radiance)); the GGUF files come from third parties |
| **Model format** | GGUF or safetensors for the transformer, safetensors for the prompt reader and the converter |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.Chroma.ChromaPipeline` |
| **Backends** | The transformer on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor when the graphics are integrated |
| **Text conditioning** | T5-XXL alone, FLUX.1's file |

## Which one

| Model | For | Steps and guidance | Converter |
|---|---|---|---|
| **Flash** | Pictures in a third of HD's time: HD made to draw in few steps | 8, without guidance. Heun steps: 15 passes | FLUX.1's |
| **HD** | The full model | 26, guidance 3.5: 52 passes | FLUX.1's |
| **Base** | The one to train further | as HD | FLUX.1's |
| **Radiance** | Draws pixels itself, with no converter. Its makers are still training it | 28, guidance 3.5: 56 passes | none |

HD, Flash and Base have the same tensors, so **the program tells them apart by the file's name**: keep "Flash" or "Base" in it, else it is drawn as HD. Radiance is told by its tensors.

## Usage

```bash
stingray image -m models/chroma1/Chroma1-HD-Flash-Q4_K_M.gguf -p "a red fox sitting in fresh snow, morning light" -W 512 -H 512 -o out.png
```

`t5xxl_fp8_e4m3fn.safetensors`, `tokenizer_2/tokenizer.json` and `ae.safetensors` are looked for in the model's folder, then in the folder above, then in the folders beside the model's own;
`--t5xxl`, `--t5-tokenizer` and `--vae` name them by hand. Files and links: [Download diffusion models](../guides/download-diffusion-models.md#chroma1). The [server](../guides/images-and-video.md#over-http) draws with it too.

With guidance, a step also reads what to stay away from. Without `--negative-prompt` that is ComfyUI's text for Chroma with HD and Base ("This low quality greyscale unfinished sketch is inaccurate and flawed..."),
and an empty text with Radiance, as its makers do. `--cfg-scale 1` turns guidance off and halves the time. Sides are multiples of 16. It draws from words only: no `-i`, add-ons or second pass.

**Where the settings come from.** HD: ComfyUI's own workflow. Its makers' 40 steps with guidance 3 gave nearly the same picture in 890 s instead of 539 s. Flash: its makers' note, "heun 8 steps CFG=1". Radiance: its
makers' own program, with the 28 steps it calls fast instead of 50 (`--steps 50`); ComfyUI's schedule gave burnt colours.

**Radiance's files.** The makers renew them often. The one of 1 April 2026 is on the download page in compressed form. Their newest, `latest_x0_full_20M_dataset_run_1024.safetensors` (19 GB), also runs, but on the processor
alone where the graphics card has less than about 20 GB for it. stable-diffusion.cpp makes a compressed copy of 6.2 GB, which fits:

```bash
sd-cli -M convert -m latest_x0_full_20M_dataset_run_1024.safetensors -o Chroma1-Radiance-1024-Q4_K_L.gguf --type q4_K --tensor-type-rules "distilled=bf16,txt_in=bf16,attn\.qkv\.weight=q5_K,param_generator=q8_0,img_in_patch=bf16,nerf_image_embedder=f32,nerf_final=bf16"
```

## Architecture

* FLUX.1's 19 double and 38 single blocks of 3072, run by the same code (`FluxDiT`). One small network makes the shifts, scales and gates of all blocks from the noise level (`ChromaModulationTable`); FLUX has a layer for that in each block.
* The transformer sees the prompt's words, their end mark and exactly one row of padding, as it was trained.
* **Radiance:** patches of 16x16 pixels go in, and after the last block each patch gets four small networks of its own, whose weights are made from its row (`RadiancePixelHead`). They run over its 256 pixels, and one 3x3 convolution joins the patches.
* Radiance's files tell how they were trained by the names of empty tensors: `__x0__` (the model predicts the picture) and `__sequential__` (the words are numbered). Both are followed. `__32x32__` is refused.

## Time and memory

Whole runs with loading on a Ryzen 7 5700G with integrated graphics, 2026-12-26, Q4_K_M (Radiance Q4_K_L), seed 42. Another program was using the PC during part of them, so these are **rough**.

| Model | 512x512 on the graphics chip | Peak memory | 512x512 on the processor | 1024x1024 on the graphics chip |
|---|---|---|---|---|
| Flash | 155.7 to 178.1 s (6 pictures) | 6.2 to 6.6 GB | 381.4 s, 5.9 GB | 708.5 s, 7.4 GB |
| HD | 515.4 to 566.8 s (6 pictures) | 6.1 to 6.5 GB | not timed | not timed |
| Base | 518.6 and 541.8 s | 6.1 and 6.3 GB | not timed | not timed |
| Radiance | 639.9 to 685.5 s (4 pictures) | 8.2 to 8.5 GB | not timed | 2926.3 s, 11.2 GB (the newest file) |

## What it is good and bad at

By eye, one picture for each prompt at 512x512 ([the pictures](../diffusion-samples/README.md#chroma1-new-on-2026-12-26)):

* **HD** draws natural faces, light and short writing, counts bottles and lemons right, and paints a real watercolour. It drew five of six friends, blurred extra hands at the piano, and gave a tortoise the ears of a hare.
* **Flash** is close to it, with harder contrast. It drew a slice of lemon too many, a third hand at the piano, and the friends as a cartoon, where nothing asked for a photo. **At 1024x1024** its fisherman was the best picture of all.
* **Base** cuts its subjects off at the edge and broke a letter of the sign. It is there for further training.
* **Radiance** writes OPEN right, but its light is unreliable. The fisherman fades to black towards the bottom: 60% of the lowest quarter is black with the April file, and all of it with the newest one, at 512x512 and at 1024x1024. A fox
  came out well with the April file and over-bright with the newest; the April one drew five bottles instead of three. The fade comes from the model as far as can be checked: with the April file stable-diffusion.cpp's first
  step darkens downwards by the same amounts as ours. Its makers' 50 steps were not tried.

## Checked against

stable-diffusion.cpp `3c7d6a5` on the processor with the same files and noise (`ChromaRealWeightsTests`, 2026-12-26), as the length of the difference divided by the length of the reference:

| | Processor | Graphics chip |
|---|---|---|
| Prompt states | 0.0008 | - |
| HD, one step | 0.0067 | 0.0066 |
| Flash, one step | not run | 0.0112 |
| Base, one step | not run | 0.0065 |
| Radiance of 1 April, one step | 0.0041 | 0.0041 |
| Radiance of 1 April, one step at 512x512 and at 1024x1024 | 0.0008 and 0.0033 | 0.0009 and 0.0042 |
| Radiance of 1 April, a whole picture of 28 guided steps at 128x128 | 0.060 | 0.062 |
| Radiance, the newest (19 GB), one step with unnumbered words | 0.0007 | does not fit |

The rows for 512x512, 1024x1024 and the whole picture were single checks, not tests, against the same program on the graphics chip with its 16-bit arithmetic off (`GGML_VK_DISABLE_F16=1`), because its 16-bit Radiance pictures are wrong there. The reference does not know the numbered words of the newest Radiance, so that part follows its makers' program and ComfyUI's code and has no figure of its own. The compressed copy is 0.003 to 0.008 from the full file for one step, and 0.22 after 28 guided steps at 128x128: the same scene, with small changes. The prompt states also match the makers' code (transformers 5.7.0)
to five decimals. More, with whole pictures: [the plan](../2-coverage/2026-12-26-chroma1-port-plan.md#results).
