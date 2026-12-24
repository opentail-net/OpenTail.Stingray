# Guide: generate images and short video

**You get:** a PNG from a text prompt, plus changing a picture you have, upscaling, and short video clips with Wan.

**Be ready for:** most of these models need **several files each**, and a picture takes from 12 seconds to a few minutes on a PC without a graphics
card. The program uses the graphics chip if there is one, the integrated kind included; `--backend cpu` uses the processor.

## The easiest first run: SDXL-Turbo

One file, and the quickest model:

```bash
stingray image -m sd_xl_turbo_1.0_fp16.safetensors \
  -p "an old fisherman with a white beard, harbour, morning light" \
  -W 512 -H 512 -o output.png
```

The steps and the guidance come from the model's name, so leave them out at first.

## Pick a model

[Download diffusion models](download-diffusion-models.md) lists the supported models with one to five stars, the files each of them needs, where to get them, and
the command to run it. The pictures they draw from the same prompts are in the [samples](../diffusion-samples/README.md).

| You want | Take |
|---|---|
| The best picture | **Krea-2 Turbo** |
| A good picture soon, or to change a picture with words | **FLUX.2 Klein 4B** |
| Any picture at once | **SDXL-Turbo** |
| Short video | **Wan 2.1 / 2.2**, `--video-frames N` |

Option names that apply to only some models are marked in `stingray image --help` (for example `--clip-l` is for FLUX.1, `--clip-g` for SD3/3.5,
`--qwen-encoder` for Z-Image and Qwen-Image, `--umt5-encoder` for Wan).

## More things to do

| You want to | Options |
|---|---|
| Change a picture | `-i start.png --strength 0.6` (image-to-image) |
| Make it larger | `--upscaler <Real-ESRGAN weights>` and `--upscale-blend` |
| Fix a result | `--seed 42` (same seed, same picture), `--negative-prompt "blurry"` |
| Make a short video | Wan: `--video-frames 16` (see the Wan row in RUNNING.md) |

`stingray image --help` also lists `--mask` and `--control-net`. They are not connected to the models yet and have no effect. From C#,
`StableDiffusionPipeline.Generate` takes a ControlNet for Stable Diffusion 1.5.

Sizes must be a multiple of 16. `-v` shows per-step timing, which is the quickest way to see
whether the GPU is helping.

## How long will it take?

[GPU and CPU times](../diffusion-samples/README.md#time-and-memory) has every picture model on the graphics chip and on the processor, with the memory each needs.
They come from one PC without a graphics card (Ryzen 7 5700G, integrated graphics, 64 GB of RAM); a separate graphics card has not been tried.
The time grows with the picture: 1024x1024 has four times the pixels of 512x512. Wan 14B takes over six minutes for one
256x256 frame on the processor. [STATUS.md](../STATUS.md) says how far each model is checked.

## Other models

LTX-Video and HunyuanVideo load from the command line too; [STATUS.md](../STATUS.md) says what is missing.

## From C#

To integrate text-to-image generation directly into a .NET application, see the [Diffusion sample (`samples/OpenTail.Stingray.Sample.Diffusion`)](../../samples/OpenTail.Stingray.Sample.Diffusion) demonstrating `IDiffusionPipeline` and `StableDiffusionPipeline.Load`.

## Over HTTP

Set `STINGRAY_IMAGE_MODEL` to a checkpoint (FLUX.2 Klein 4B, Z-Image Turbo, SDXL-Turbo, another SDXL checkpoint, Stable Diffusion 3.5 or FLUX.1) and the server draws pictures with
`POST /v1/images/generations`. `POST /v1/images/edits` changes a picture you send, with an SDXL checkpoint (it is redrawn from `strength` of the way) or FLUX.2 Klein 4B (the prompt is an instruction, such as "make it night"; `strength` has no effect). Without that setting both routes
answer `501`.
Pictures are drawn on the graphics card when it has room for the checkpoint and the chat model runs on the CPU; `STINGRAY_IMAGE_BACKEND=cpu` or `vulkan` decides it by hand. There is no `/v1/images/variations` route. Which model suits what: [Qwen4 guide](../models/qwen4.md).
