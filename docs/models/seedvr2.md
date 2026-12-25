# SeedVR2

[← Back to Architecture Cards](README.md)

Related: [moss-image](moss-image.md), [ideogram](ideogram.md), [krea-2](krea-2.md).

**The recommended way to make a picture larger** (owner, 2026-12-25). It draws nothing itself: it enlarges and sharpens a picture, in one step and without a prompt.

| Property | Value |
|---|---|
| **Provider** | ByteDance ([ByteDance-Seed/SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B)) |
| **Model format** | safetensors, half precision; the 3B model. The 7B models were not tried |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.SeedVr2.SeedVr2Pipeline` |
| **Sizes** | Twice as large unless `--enlarge` says otherwise, up to 2048x2048 |
| **Backends** | A graphics device through Vulkan where there is one; `--backend cpu` turns that off |
| **Time, with loading** | Integrated graphics of a Ryzen 7 5700G: 512x512 to 1024x1024 35.7 to 36.5 s, 1024x1024 to 2048x2048 141.8 s, one run (2026-12-25). Not timed on the processor |
| **Peak memory** | 9.4 GB to 1024x1024, 11.1 GB to 2048x2048 |

## Usage

```bash
# a picture you have
stingray image -m models/seedvr2/seedvr2_3b_fp16.safetensors -i photo.png --enlarge 2 -o large.png
# after any picture model, in one command
stingray image -m models/krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf --upscaler models/seedvr2/seedvr2_3b_fp16.safetensors -p "a red fox in snow" -W 512 -H 512 -o out.png
```

The converter is looked for beside the model. Files and links: [Download diffusion models](../guides/download-diffusion-models.md#extras). With the command line only so far, for single pictures and not for video.

## What it is good and bad at

* **Good:** skin, hair, eyes, ropes and cloth look real where Real-ESRGAN smooths them, in about the same time ([one picture side by side](../diffusion-samples/README.md#seedvr2-makes-a-picture-larger)). Drawing at 512x512 and enlarging is much quicker than drawing at 1024x1024:
  Krea-2 Turbo took 134.3 and 143.7 s that way, against 426.7 and 433.3 s.
* **Bad:** it does not repair a warped face; it sharpens what is there. At 2048x2048 the result is a little hard, with more contrast.

## Checked against

stable-diffusion.cpp `0a45f1e` on the same files (`SeedVr2RealWeightsTests`), relative L2: the converter 0.0035 at most, the step 0.0022 on the processor and 0.0058 on the chip. The rule for enlarging the given picture is ComfyUI's. [All tries](../2-coverage/2026-12-24-comfyui-models-plan.md).
