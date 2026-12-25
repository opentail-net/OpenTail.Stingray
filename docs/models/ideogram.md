# Ideogram 4.6

[← Back to Architecture Cards](README.md)

Related: [moss-image](moss-image.md), [krea-2](krea-2.md), [qwen-image-2.1](qwen-image-2.1.md).

**On the [approved list](../diffusion-samples/README.md) for signs, menus and posters** (owner, 2026-12-25), with the add-on for 2 steps.

| Property | Value |
|---|---|
| **Provider** | Ideogram ([ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)); the add-ons for fewer steps are community files |
| **Model format** | GGUF for the transformer and the prompt reader, safetensors for the converter and the add-ons |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.Ideogram.IdeogramPipeline` |
| **Steps** | 2 with [this add-on](https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps), 3 with [this one](https://huggingface.co/lvladikov/Ideogram-4.6-dev-Distill-3steps-eDMD-LADD-LoRA), 12 without; no guidance. `--turbo` reads the number of steps from the add-on's file name, so keep "2steps" in it |
| **Backends** | The transformer and the converter on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor |
| **Text conditioning** | Qwen3-VL 8B, 13 of its layers side by side |
| **Time, with loading** | Integrated graphics of a Ryzen 7 5700G, 2 steps: 512x512 33.3 to 34.9 s, 1024x1024 146.8 and 147.9 s. 3 steps: 47.7 to 49.0 s and 221.4 s. 12 steps: 151.6 to 157.8 s and 774 s (2026-12-25). Not timed on the processor |
| **Peak memory** | 8.4 GB, 9.4 GB for changing a picture |

## Architecture

* 34 blocks of 4608 with 18 heads of 256, from the shared `GatedBlocks/`. The converter is FLUX.2's.
* At 1024x1024 a block goes to the chip in parts, because Windows resets the graphics driver when one piece of work takes longer than two seconds.

## Usage

```bash
stingray image -m models/ideogram-4.6/ideogram_4.6-Q4_K_M.gguf --turbo models/ideogram-4.6/2-steps/dmd2-2steps-lora.safetensors -p "a chalkboard menu that says SOUP 4.50, BREAD 2.00, TEA 1.80, in a small cafe" -W 512 -H 512 -o out.png
```

The prompt reader and the converter are looked for in the model's folder, then in the folder above, then in the folders beside the model's own.
Files and links: [Download diffusion models](../guides/download-diffusion-models.md#ideogram-46). The [server](../guides/images-and-video.md#over-http) draws with it too, with the add-on when it lies in `2-steps/` or `3-steps/` beside the model; it does not change pictures there.

## What it is good and bad at

Judged by eye, seed 42 ([pictures](../diffusion-samples/README.md#ideogram-46-for-signs-menus-and-posters), [all tries](../2-coverage/2026-12-24-comfyui-models-plan.md)):

* **Good:** lettering on signs, menus and posters, with a designer's layout, in a third of Krea-2 Turbo's time. Watercolour too.
* **Bad:** very small print at 512x512 with 2 steps; use 1024x1024 or the 3-step add-on. The number and ages of people: four or five of six friends, all of one age. It sometimes puts a poster on the grey chequers that picture programs show for "transparent".
* **Changing a picture** works (`-i`, 40.7 and 41.8 s), but one of two edits changed the wrong thing. [Qwen-Image 2.1 Turbo and Mage-Flow Edit Turbo](../guides/images-and-video.md#more-things-to-do) are the editors to use.

## Checked against

stable-diffusion.cpp `0a45f1e` on the same files (`IdeogramRealWeightsTests`), relative L2: prompt states 0.0046, one step 0.0017 on the processor and 0.0047 on the chip, one step of an edit 0.0090.
