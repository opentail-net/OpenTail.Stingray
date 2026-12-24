# Guide: generate images and short video

**You get:** a PNG from a text prompt, plus changing a picture you have, upscaling, and short video clips with Wan.

**Be ready for:** most of these models need **several files each**, and a picture takes from half a minute to a few minutes on a PC without a graphics
card. The program uses the graphics chip if there is one, the integrated kind included; `--backend cpu` uses the processor.

## The easiest first run: SDXL-Turbo

The quickest model. It needs one large file and a small one beside it, `clip_tokenizer.json` ([where to get them](download-diffusion-models.md#sdxl-turbo)):

```bash
stingray image -m sd_xl_turbo_1.0_fp16.safetensors \
  -p "an old fisherman with a white beard, harbour, morning light" \
  -W 512 -H 512 -o output.png
```

The picture comes out at 1024x1024: SDXL draws twice, the second time at double the size, which puts small faces right ([below](#more-things-to-do)). The steps and the
guidance come from the model's name, so leave them out at first.

## Pick a model

[Download diffusion models](download-diffusion-models.md) lists the supported models with one to five stars, the files each of them needs, where to get them, and
the command to run it. The pictures they draw from the same prompts are in the [samples](../diffusion-samples/README.md).

| You want | Take |
|---|---|
| The best picture | **Krea-2 Turbo** |
| A good picture soon, or to change a picture with words | **FLUX.2 Klein 4B** |
| People and groups, 1024x1024 in 54 seconds | **DreamShaper XL Lightning** |
| Words in the picture, such as a sign | **FLUX.2 Klein 4B** or **Krea-2 Turbo**; SDXL models misspell |
| Any picture at once | **SDXL-Turbo** with `--second-pass 1`: 512x512 in 12 seconds, with warped small faces |
| Short video | **Wan 2.1 / 2.2**, `--video-frames N` |

Option names that apply to only some models are marked in `stingray image --help` (for example `--clip-l` is for FLUX.1, `--clip-g` for SD3/3.5,
`--qwen-encoder` for Z-Image and Qwen-Image, `--umt5-encoder` for Wan).

## More things to do

| You want to | Options |
|---|---|
| Change a picture with words | `-i start.png -p "make the boat blue"` with Qwen-Image 2.1 Turbo (recommended) or FLUX.2 Klein |
| Draw a picture over again | `-i start.png --strength 0.6` with Stable Diffusion 1.5 or SDXL (image-to-image) |
| Repair small faces | SDXL does it by itself, `--second-pass 2` asks Stable Diffusion 1.5 for it: see below |
| Make it larger | `--upscaler <Real-ESRGAN weights>` and `--upscale-blend` |
| Fix a result | `--seed 42` (same seed, same picture), `--negative-prompt "blurry"` |
| Make a short video | Wan: `--video-frames 16` (see the Wan row in RUNNING.md) |

**A second pass for faces.** In a small picture a face has only a few dozen pixels, and fast models warp it. The second pass draws the finished picture
again, lightly, at a larger size, and the faces come out right. It does little for hands.

- **SDXL does this by default** for pictures from words up to 512x512, which come out twice as large on each side. `-W` and `-H` are the size of the first pass.
  Larger pictures, changed pictures (`-i`) and those for the upscaler are drawn once.
- `--second-pass 1` leaves it out: SDXL-Turbo then takes 11 to 13 s in place of 36 (integrated graphics).
- `--second-pass 1.5` gives 768x768 in 24 s.
- `--second-pass-strength` says how much is drawn anew: at the usual 0.25 (0.2 for Lightning models) the scene stays as it was, from about 0.5 things move.
- Stable Diffusion 1.5 takes it too, but only when asked: it gains less, and a whole run takes minutes.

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
answer `501`. The picture always has the `size` you ask for (1024x1024 if you say nothing); SDXL-Turbo
and the Lightning models draw one of about that size in two passes, starting at half of it. With an SDXL checkpoint the first route also takes `"second_pass": 2`, which doubles `size` (up to a side of 1536),
`"second_pass": 1` for one pass, and `"second_pass_strength"`. In the chat, a picture up to 512x512 comes out at twice that size, as on the command line.
Pictures are drawn on the graphics card when it has room for the checkpoint and the chat model runs on the CPU; `STINGRAY_IMAGE_BACKEND=cpu` or `vulkan` decides it by hand. There is no `/v1/images/variations` route. Which model suits what: [Qwen4 guide](../models/qwen4.md).
