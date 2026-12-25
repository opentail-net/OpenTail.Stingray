# MiniMax-H3-Image

[← Back to Architecture Cards](README.md)

Related: [krea-2](krea-2.md), [qwen-image-2.1](qwen-image-2.1.md), [mage-flow](mage-flow.md).

**Supported for compatibility, not on the [approved list](../diffusion-samples/README.md).** The owner decided so on 2026-12-25, for this checkpoint (`minimax_h3_image_pruned-Q4_K_M.gguf`): it draws and edits as its reference does, but Krea-2 Turbo draws better pictures and Mage-Flow Edit Turbo edits in a quarter of the time.

| Property | Value |
|---|---|
| **Provider** | MiniMax ([MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)) |
| **Model format** | GGUF for the transformer, safetensors for the converter and the connector |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.MiniMaxH3Image.H3ImagePipeline` |
| **Steps** | 6 Euler steps, no guidance |
| **Sizes** | Width and height must divide by 32. 512x512 is the smallest size worth using; at 256x256 the picture falls apart, in the reference too |
| **Backends** | The transformer and the converter on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt and given pictures are read on the processor |
| **Text conditioning** | Qwen3-VL 4B with P-H3's text connector, in place of the makers' reader of 32B (15.7 GB or more), which was not tried |
| **Time, with loading** | Integrated graphics of a Ryzen 7 5700G: 512x512 51.9 to 52.7 s, 1024x1024 160.1 and 160.2 s; its processor 126.7 s at 512x512 (2026-12-25) |
| **Peak memory** | GPU 12.9 GB at 512x512 and 13.1 GB at 1024x1024, CPU 12.4 GB |
| **One edit, 512x512, with loading** | GPU 132.1 to 135.7 s and 13.6 to 13.7 GB; not timed on the CPU |

## Architecture

* 50 blocks over one row of tokens for the prompt, given pictures and the new picture, with a refiner of 2 blocks for the prompt.
* The converter is a transformer too, 24 blocks of the same kind. It knows only squares of 256x256 pixels, so a picture is made of such squares, a quarter overlapping.
* One kind of block serves all three (`GatedBlocks/`), on the processor and on the chip.
* A given picture is read twice: by the eye of Qwen3-VL for the words, and by the converter's encoder as tokens beside the new picture's.

## Usage

```bash
stingray image -m models/minimax-h3-image/minimax_h3_image_pruned-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
stingray image -m models/minimax-h3-image/minimax_h3_image_pruned-Q4_K_M.gguf -i photo.jpg -p "Make it a snowy winter evening." -o out.png
```

The text encoder and the converter are looked for in the model's folder, then in the folder above, then in the folders beside the model's own; the connector in `p-h3-text-connector/` beside the model.
To change a picture it also needs the text encoder's eye, `mmproj-Qwen3VL-4B-Instruct-F16.gguf`, beside the text encoder, or named with `--qwen-eye`. `-i` can be given more than once.
Files and links: [Download diffusion models](../guides/download-diffusion-models.md#minimax-h3-image). The [server](../guides/images-and-video.md#over-http) runs it too.

## What it is good and bad at

Judged by eye on the standard prompts and seven edits, seed 42 ([all tries](../2-coverage/2026-12-24-comfyui-models-plan.md)):

* **Good:** short writing, watercolour, light; large faces at 1024x1024. Edits keep the rest of the picture and did all seven things asked, removing one of two lemons among them.
* **Bad:** four or five friends where six were asked for; small faces, warped at 512x512 and blotched at 1024x1024; a menu with a wrong price and a line that made no sense.

`--cfg-scale` and `--negative-prompt` are not used; the program says so when they are given.

## Checked against

stable-diffusion.cpp on the same files (`H3ImageRealWeightsTests`): prompt states relative L2 0.0005; the first step from the same noise under 0.0001 on the processor and 0.0045 on the chip; the converter 0.23 of 255 off on average.
