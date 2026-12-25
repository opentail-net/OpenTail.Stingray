# Mage-Flow

[← Back to Architecture Cards](README.md)

Related: [qwen-image-2.1](qwen-image-2.1.md), [krea-2](krea-2.md).

**Mage-Flow Turbo is a quick-preview model.** The owner admitted it on 2026-12-25 with that caveat: it draws good faces, hands, writing and watercolour in 15 to 19 s, but it does not count.
The pictures and the reasons are on the [samples page](../diffusion-samples/README.md#mage-flow-turbo-a-quick-preview).

| Property | Value |
|---|---|
| **Provider** | Microsoft |
| **Model format** | Safetensors, half precision (`mage_flow_turbo_bf16.safetensors`) |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.MageFlow.MageFlowPipeline` |
| **Steps** | 4 Euler steps, noise levels shifted by 6, no guidance |
| **Sizes** | Width and height must divide by 16 |
| **Backends** | The transformer on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read and the picture is decoded on the processor |
| **Text conditioning** | Qwen3-VL 4B, its last layer after the final norm |
| **Time, 512x512, with loading** | Integrated graphics of a Ryzen 7 5700G 15.2 and 19.0 s, its processor 34.3 to 41.1 s (2026-12-25) |
| **Peak memory** | 8.3 GB on the GPU, 8.3 GB on the CPU |

## Architecture

* Twelve of Qwen-Image's blocks (24 heads of 128), with one token for each 16x16 pixels.
* The prompt's tokens are not rotated; the picture's positions count from its middle.
* A small picture decoder of its own, which works in one pass.
* Its numbers get very large between blocks, so values in the attention are scaled down before they are stored at half precision.

## Usage

```bash
stingray image -m models/mage-flow/mage_flow_turbo_bf16.safetensors -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

The text encoder and the decoder are looked for in the model's folder, then in the folder above, then in the folders beside the model's own. `--qwen-encoder` and `--vae` override that.
Files and links: [Download diffusion models](../guides/download-diffusion-models.md#mage-flow-turbo).

## What it is good and bad at

* **Good:** faces, hands, short writing, light, loose watercolour. Quick enough to try an idea several times.
* **Bad:** numbers of things. Three bottles come out as two and two cats as one, in stable-diffusion.cpp too. More steps, guidance or brackets do not help.
  Naming each thing ("a first bottle, a second bottle and a third bottle") helped with bottles, but not with apples or cats.
* **When the number matters,** draw the final picture with [Krea-2 Turbo](krea-2.md), which got all three of these scenes right.

`--cfg-scale` and `--negative-prompt` are not used; the program says so when they are given.
