# MOSS-Image

[← Back to Architecture Cards](README.md)

Related: [krea-2](krea-2.md), [ideogram](ideogram.md), [seedvr2](seedvr2.md).

**On the [approved list](../diffusion-samples/README.md) for photos on a PC with little memory** (owner, 2026-12-25), with its add-on for 8 steps.

| Property | Value |
|---|---|
| **Provider** | OpenMOSS ([OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)); the add-on for 8 steps is a community file ([lodestones](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd)) whose makers call it work in progress |
| **Model format** | GGUF for the transformer and the prompt reader, safetensors for the converter and the add-on |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.MossImage.MossImagePipeline` |
| **Steps** | 8 without guidance with the add-on (`--turbo`); 20 with guidance 3 without it |
| **Backends** | The transformer and the converter on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor |
| **Text conditioning** | Qwen3.5 9B, its last layer |
| **Time, with loading** | Integrated graphics of a Ryzen 7 5700G, 8 steps: 512x512 70.6 to 84.3 s, 1024x1024 322.9 s (one run); 20 guided steps at 512x512 267 to 270 s (2026-12-25). Not timed on the processor |
| **Peak memory** | 5.7 GB at 512x512, 5.8 GB at 1024x1024 |

## Architecture

* 42 blocks over one row of tokens for the picture and the prompt, from the shared `GatedBlocks/`, with one modulation for all blocks and a gate of its own (SiTU).
* The prompt goes through a projection and two blocks of its own first. The converter is FLUX.2's.

## Usage

```bash
stingray image -m models/moss-image/MOSS-Image-SFT-Q4_K_M.gguf --turbo models/moss-image/8-steps/lora.safetensors -p "a red fox in snow" -W 512 -H 512 -o out.png
```

The prompt reader and the converter are looked for in the model's folder, then in the folder above, then in the folders beside the model's own.
Files and links: [Download diffusion models](../guides/download-diffusion-models.md#moss-image). The [server](../guides/images-and-video.md#over-http) runs it too, with the add-on when it lies in `8-steps/` beside the model. It draws from words; changing a picture is not built.

## What it is good and bad at

Judged by eye, 512x512, 8 steps ([pictures](../diffusion-samples/README.md#moss-image-for-photos), [all tries](../2-coverage/2026-12-24-comfyui-models-plan.md)):

* **Good:** photos. People, faces, hands and short writing come out right, all six of six friends were there, and it needs little memory.
* **Bad:** watercolour, which looks like a printed illustration with 8 steps; the 20 guided steps draw a real one. Counting is right more often than not: apples and cats right twice each, bottles and lemons one of the two in each picture.

## Checked against

stable-diffusion.cpp `0a45f1e` on the same files (`MossImageRealWeightsTests`): prompt states relative L2 0.029 and 0.039, where the reference's own two backends are 0.032 and 0.045 apart; one step 0.0003 on the processor and at most 0.0010 on the chip.
