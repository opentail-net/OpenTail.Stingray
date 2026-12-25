# Mage-Flow

[← Back to Architecture Cards](README.md)

Related: [qwen-image-2.1](qwen-image-2.1.md), [krea-2](krea-2.md).

**Mage-Flow Turbo is a quick-preview model.** The owner admitted it on 2026-12-25 with that caveat: it draws good faces, hands, writing and watercolour in 15 to 19 s, but it does not count.
The pictures and the reasons are on the [samples page](../diffusion-samples/README.md#mage-flow-turbo-a-quick-preview).

**Mage-Flow Edit Turbo is the quick editor**, admitted by the owner on 2026-12-25: it changes a picture as the words ask in half a minute ([examples beside the other editors](../diffusion-samples/README.md#changing-a-picture-with-words)).
Qwen-Image 2.1 Turbo stays the recommended one.

| Property | Value |
|---|---|
| **Provider** | Microsoft |
| **Model format** | Safetensors, half precision (`mage_flow_turbo_bf16.safetensors`, `mage_flow_edit_turbo_bf16.safetensors`) |
| **Engine implementation** | `OpenTail.Stingray.Diffusion.MageFlow.MageFlowPipeline` |
| **Steps** | 4 Euler steps, noise levels shifted by 6, no guidance |
| **Sizes** | Width and height must divide by 16 |
| **Backends** | The transformer on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read and the picture is decoded on the processor |
| **Text conditioning** | Qwen3-VL 4B, its last layer after the final norm |
| **Time, 512x512, with loading** | Integrated graphics of a Ryzen 7 5700G 15.2 and 19.0 s, its processor 34.3 to 41.1 s (2026-12-25) |
| **Peak memory** | 8.3 GB on the GPU, 8.3 GB on the CPU |
| **One edit, 512x512, with loading** | GPU 33.3 s and 8.7 GB, CPU 74.0 s and 9.0 GB (2026-12-25, one run each); 1024x1024 on the GPU 123.5 s and 10.6 GB |

## Architecture

* Twelve of Qwen-Image's blocks (24 heads of 128), with one token for each 16x16 pixels.
* The prompt's tokens are not rotated; the picture's positions count from its middle.
* A small picture decoder of its own, which works in one pass.
* Edit Turbo has the same shape. A given picture is read twice: by the eye of Qwen3-VL, for the words, and by the encoder that belongs to the decoder, as extra tokens beside the new picture's.
* Its numbers get very large between blocks, so values in the attention are scaled down before they are stored at half precision.

## Usage

```bash
stingray image -m models/mage-flow/mage_flow_turbo_bf16.safetensors -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

The text encoder and the decoder are looked for in the model's folder, then in the folder above, then in the folders beside the model's own. `--qwen-encoder` and `--vae` override that.
Files and links: [Download diffusion models](../guides/download-diffusion-models.md#mage-flow-turbo).

To change a picture, name the edit file and give it one (JPEG or PNG). The result has the picture's size, or the nearest that fits:

```bash
stingray image -m models/mage-flow/mage_flow_edit_turbo_bf16.safetensors -i photo.jpg -p "make it a snowy winter evening" -o out.png
```

It also needs the text encoder's eye, `mmproj-Qwen3VL-4B-Instruct-F16.gguf`, beside the text encoder, or named with `--qwen-eye`. Without a picture it draws nothing and says so.
Give `-i` twice to bring things from two pictures together, "the man from picture 1 holds the apple from picture 2" ([tried](../diffusion-samples/README.md#two-pictures-in-one-edit): one of two edits came out right).
**The files are told apart by their names**, so keep `edit` in the name when you move one. The [server](../guides/images-and-video.md#over-http) runs both, one at a time.

## What it is good and bad at

* **Good:** faces, hands, short writing, light, loose watercolour. Quick enough to try an idea several times.
* **Bad:** numbers of things. Three bottles come out as two and two cats as one, in stable-diffusion.cpp too. More steps, guidance or brackets do not help.
  Naming each thing ("a first bottle, a second bottle and a third bottle") helped with bottles, but not with apples or cats.
* **When the number matters,** draw the final picture with [Krea-2 Turbo](krea-2.md), which got all three of these scenes right. Or let the program see to it: `--check` counts the things in the finished picture, and `--redraw-with <Krea-2 Turbo>` draws it again when the number is wrong ([how](../guides/images-and-video.md#more-things-to-do)).

* **Edits:** colours, signs, seasons, backgrounds and styles come out as asked, with the rest of the picture kept. Numbers are weak here too: say what should stay ("remove one of the two lemons and keep the other one").

`--cfg-scale` and `--negative-prompt` are not used; the program says so when they are given.
