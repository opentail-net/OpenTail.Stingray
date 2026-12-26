# Guide: generate images and short video

**You get:** a PNG from a text prompt, plus changing a picture you have, and upscaling. Video with Wan is unfinished: it gives loosely joined pictures, not a smooth clip.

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
| A sign, a menu or a poster, soon | **Ideogram 4.6** with its 2-step add-on: 512x512 in 33 to 35 s |
| A photo with little memory | **MOSS-Image** with its 8-step add-on: 5.7 GB, 71 to 84 s |
| Any picture at once | **SDXL-Turbo** with `--second-pass 1`: 512x512 in 12 seconds, with warped small faces |
| Short video | Not ready: **Wan 2.1 / 2.2** with `--video-frames N` gives loosely joined pictures ([why](../models/wan-video.md)) |

Option names that apply to only some models are marked in `stingray image --help` (for example `--clip-l` is for FLUX.1, `--clip-g` for SD3/3.5,
`--qwen-encoder` for Z-Image and Qwen-Image, `--umt5-encoder` for Wan).

## More things to do

| You want to | Options |
|---|---|
| Change a picture with words | `-i start.png -p "make the boat blue"` with Qwen-Image 2.1 Turbo (recommended), Mage-Flow Edit Turbo (quick), FLUX.2 Klein or MiniMax-H3-Image |
| Bring things from several pictures together | `-i man.png -i apple.png -p "The man from picture 1 holds the apple from picture 2"` with the same models. The first picture decides the size; the others are trimmed to its shape ([examples](../diffusion-samples/README.md#two-pictures-in-one-edit)) |
| Add a style, or draw in fewer steps | `--lora style.safetensors` with Stable Diffusion 1.5, SDXL or Krea-2: see below |
| Change only a part of a picture | `-i start.png --mask mask.png` with Stable Diffusion 1.5 or SDXL: see below |
| Follow the outlines of a picture | `--control-net <ControlNet> --control-image photo.jpg --canny` with Stable Diffusion 1.5: see below |
| Draw a picture over again | `-i start.png --strength 0.6` with Stable Diffusion 1.5 or SDXL (image-to-image) |
| Repair small faces | SDXL does it by itself, `--second-pass 2` asks Stable Diffusion 1.5 for it: see below |
| Make it larger | `--upscaler <SeedVR2>`: twice as large and sharper, after any picture model. For a picture you have: `-m <SeedVR2> -i photo.png --enlarge 2`. Real-ESRGAN works too, with `--upscale-blend` ([side by side](../diffusion-samples/README.md#seedvr2-makes-a-picture-larger)) |
| Have the number of things checked | `--check`, and `--redraw-with <another model>` to draw again when it is wrong: see below |
| Fix a result | `--seed 42` (same seed, same picture), `--negative-prompt "blurry"` |
| Try a short video (unfinished) | Wan: `--video-frames 16` (see the Wan row in RUNNING.md) |

**Counting what was drawn.** Quick models get numbers wrong: ask for three bottles and Mage-Flow Turbo draws two. `--check` lets Qwen3-VL 4B, which several picture models read their prompt with, count the things in the finished picture and says where it differs from the prompt.
With `--redraw-with` the other model draws the picture again when the number is wrong; the first try is kept beside it.

```bash
stingray image -m models/mage-flow/mage_flow_turbo_bf16.safetensors -p "three green glass bottles and two yellow lemons on a wooden table" \
  -W 512 -H 512 --check --redraw-with models/krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf -o out.png
```

- That command took 150 s with the drawing by both models (integrated graphics, 9.4 GB at the peak): 30 s for the first picture, "bottles 2 instead of 3", then three bottles by Krea-2 Turbo. The check itself takes 10 to 12 s, on the processor.
- In ten pictures by eye its count was right every time (2026-12-25): seven with a wrong number, two with the right one and one whose prompt asks for no numbers. Larger numbers than five were not tried.
- It needs `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` and its `mmproj` file, in the model's folder or one beside it, or named with `--qwen-encoder` and `--qwen-eye`. It checks pictures drawn from words, not edits.

**A second pass for faces.** In a small picture a face has only a few dozen pixels, and fast models warp it. The second pass draws the finished picture
again, lightly, at a larger size, and the faces come out right. It does little for hands.

- **SDXL does this by default** for pictures from words up to 512x512, which come out twice as large on each side. `-W` and `-H` are the size of the first pass.
  Larger pictures, changed pictures (`-i`) and those for the upscaler are drawn once.
- `--second-pass 1` leaves it out: SDXL-Turbo then takes 11 to 13 s in place of 36 (integrated graphics).
- `--second-pass 1.5` gives 768x768 in 24 s.
- `--second-pass-strength` says how much is drawn anew: at the usual 0.25 (0.2 for Lightning models) the scene stays as it was, from about 0.5 things move.
- Stable Diffusion 1.5 takes it too, but only when asked: it gains less, and a whole run takes minutes.

**Add-ons (LoRA).** `--lora` adds a small file that was trained for a style, a subject or fewer steps, for the same model family: Stable Diffusion 1.5, SDXL or Krea-2. Its strength
may follow after a colon (`style.safetensors:0.8`), and the option can be given more than once. Only plain LoRA files work; other kinds, and files for another family, are
refused. The [LCM add-on](download-diffusion-models.md#extras) draws a Stable Diffusion 1.5 picture in 4 steps: 512x512 in 12 s in place of 56 (integrated graphics). Realistic
Vision takes it too, looks better, and is as quick; with `--steps 8 --cfg-scale 1.5` it takes 26 s and gains contrast. The usual 20 steps still give the finest detail
([side by side](../diffusion-samples/README.md#steering-a-picture)). It speeds up ControlNet and masks as well:

```
stingray image -m models/v1-5-pruned-emaonly.safetensors --lora models/lora/lcm-lora-sdv1-5.safetensors --sampler lcm --steps 4 --cfg-scale 1 -p "an old fisherman, harbour, morning light" -W 512 -H 512 -o out.png
```

**Changing only a part of a picture.** `--mask` takes a black and white picture of the size of `-i`: only its white part is drawn anew, and the rest stays as it was, pixel for
pixel. It works with Stable Diffusion 1.5 and SDXL. The prompt describes the whole picture. Add `--strength 1` to replace something altogether. Realistic Vision with its 20 steps
fits the new part in best; the fast SDXL models (4 or 5 steps) often draw another background behind it, so that the shape of the mask shows. To change a picture with words alone,
use Qwen-Image 2.1 Turbo:

```
stingray image -m models/realistic-vision/Realistic_Vision_V5.1_fp16-no-ema.safetensors --vae models/realistic-vision/vae-ft-mse-840000-ema-pruned.safetensors --sampler dpm2m-karras -i photo.png --mask mask.png --strength 1 -p "a yellow teapot on a wooden table" -o changed.png
```

**Following the outlines of a picture.** With a ControlNet, Stable Diffusion 1.5 draws something new inside the outlines of another picture. `--canny` finds the edges of any
photo; without it, `--control-image` must already be what the ControlNet was made for (an edge drawing, a depth map or a pose). `--control-strength` (1 by default) says how
closely to follow it. A 512x512 picture takes about 90 s (integrated graphics). SDXL and the other models do not take a ControlNet here:

```
stingray image -m models/v1-5-pruned-emaonly.safetensors --control-net models/controlnet-sd15-canny/diffusion_pytorch_model.safetensors --control-image photo.jpg --canny -p "a watercolour painting" -W 512 -H 512 -o out.png
```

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

Set `STINGRAY_IMAGE_MODEL` to a checkpoint (Krea-2, FLUX.2 Klein 4B or 9B, FLUX.3 Klein, Qwen-Image 2.1, Mage-Flow Turbo or Edit Turbo, MiniMax-H3-Image, MOSS-Image, Ideogram 4.6, Chroma1, Z-Image Turbo, SDXL-Turbo, another SDXL checkpoint, Stable Diffusion 3.5 or FLUX.1)
and the server draws pictures with `POST /v1/images/generations`. The other files a model needs are looked for beside it, and for Krea-2, FLUX.3 Klein, Qwen-Image 2.1, Mage-Flow, MiniMax-H3-Image, MOSS-Image, Ideogram and Chroma1 also in the folders next to its own; a missing one is named in the answer.
MOSS-Image and Ideogram draw in few steps when their add-on lies where the [download page](download-diffusion-models.md#moss-image) puts it (`8-steps/` and `2-steps/` beside the model), and in their usual 20 and 12 steps without it.
`POST /v1/images/edits` changes a picture you send, with an SDXL checkpoint (it is redrawn from `strength` of the way), FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image or Mage-Flow Edit Turbo (the prompt is an instruction, such as "make it night"; `strength` has no effect). Mage-Flow Edit Turbo draws nothing from words alone, so the first route refuses it. Up to four pictures can be sent as `image[]` (the first is "picture 1" and decides the size), except with SDXL. It does not take a `mask` and says so. Without that setting both routes
answer `501`. The picture always has the `size` you ask for (1024x1024 if you say nothing); SDXL-Turbo
and the Lightning models draw one of about that size in two passes, starting at half of it. With an SDXL checkpoint the first route also takes `"second_pass": 2`, which doubles `size` (up to a side of 1536),
`"second_pass": 1` for one pass, and `"second_pass_strength"`. In the chat, a picture up to 512x512 comes out at twice that size, as on the command line.
Pictures are drawn on the graphics card when it has room for the checkpoint and the chat model runs on the CPU; `STINGRAY_IMAGE_BACKEND=cpu` or `vulkan` decides it by hand. There is no `/v1/images/variations` route. Which model suits what: [Qwen4 guide](../models/qwen4.md).
