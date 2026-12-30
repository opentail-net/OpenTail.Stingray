# Qwen-Image 2.1 and 2.1 Turbo

[← Back to Architecture Cards](README.md)

Related: [krea-2](krea-2.md), [z-image-turbo](z-image-turbo.md), [diffusion-pipelines](diffusion-pipelines.md).

| Property | Value |
|---|---|
| **Provider** | Qwen (Alibaba) |
| **Model Formats** | GGUF with the diffusers tensor names (`qwen-image-2.1-turbo-Q5_K_M.gguf`, `qwen-image-2.1-Q4_K_M.gguf`) |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.QwenImage21.QwenImage21Pipeline` |
| **Steps** | Turbo: its eight fixed noise levels. Full model: 40 unless `--steps` says otherwise |
| **Guidance** | None, as the makers intend for both. The full model takes `--cfg-scale` and `--negative-prompt`, which doubles the time |
| **Backends** | The transformer's blocks and, since 2026-12-24, the picture decoder on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor, and a given picture is looked at and prepared there |
| **Speed** | Turbo, Q5_K_M, 512x512, 8 steps, with loading, on a Ryzen 7 5700G with integrated graphics: GPU 86.0 s, CPU 237.1 s; 8.4 GB at the peak. Changing a picture: GPU 118.7 s, 14.6 GB ([all models](../diffusion-samples/README.md#time-and-memory)) |
| **Text Conditioning** | Qwen3-VL 8B, the output of its last layer |
| **Status** | Judged by eye on the real weights, and every stage compared with stable-diffusion.cpp (addada6) on an edit: cosine 0.9994 to 0.9999. See [STATUS.md](../STATUS.md) and the [samples](../diffusion-samples/README.md) |

---

## 1. Architecture

* 32 equal blocks, 4096 wide, 32 heads, on the text tokens followed by the picture tokens; a SiLU-gated MLP of 12288; one time modulation shared by all blocks; no biases.
* Text sees only the text before it and is modulated with time zero. Its keys and values therefore depend on neither the picture nor the step: they are computed once per prompt and reused by every step.
* Rotary positions on three axes (16, 56, 56), base 10000.
* A given picture is read twice. The eye of Qwen3-VL gives the text encoder one state for every 32x32 pixels, which reach the picture model only through the words after them. The converter's encoder gives the
  picture's latent, whose tokens take the places of those states. They see all of their own picture and what is before it, are modulated with time zero like the words, and so are computed once too.
* A given picture takes as many rotary positions as its longer side has tokens; the words after it go on from there.
* The noise of an edit is drawn from the seed and the given picture together. With the seed alone, a picture made by this model would start from the noise it was drawn from.
  Until 2026-12-25 that made the noise of about half of all edits random, so the same edit with the same seed did not come out the same twice.
* The decoder is its own (64 channels, 16 pixels per latent). It also gives a transparency channel, which is laid over white.
* Turbo and the full model have the same 265 tensors with the same shapes, and the files do not say which they are. **A file with "turbo" in its name is drawn as Turbo, any other as the full model**, so keep the name when you move a file.
* The full model's noise levels are evenly spaced from 1 to 1/steps, shifted by the size of the picture and stretched to end at 0.02. They match diffusers' scheduler to 2e-6.

---

## 2. Files

| Component | File | Hugging Face repository |
|---|---|---|
| **DiT, Turbo** | `qwen-image-2.1-turbo-Q5_K_M.gguf` | `unsloth/Qwen-Image-2.1-Turbo-GGUF` |
| **DiT, full** | `qwen-image-2.1-Q4_K_M.gguf` | `unsloth/Qwen-Image-2.1-GGUF` |
| **Text encoder** | `Qwen3VL-8B-Instruct-Q8_0.gguf` | `Qwen/Qwen3-VL-8B-Instruct-GGUF` |
| **Eye**, to change a picture | `mmproj-Qwen3VL-8B-Instruct-F16.gguf` | `Qwen/Qwen3-VL-8B-Instruct-GGUF` |
| **Encoder and decoder** | `qwen_image_2.1_vae_bf16.safetensors` | `Comfy-Org/Qwen-Image-2.1`, folder `vae` |

---

## 3. Usage

```bash
stingray image -m models/qwen-image-2.1-turbo-Q5_K_M.gguf \
  --qwen-encoder models/Qwen3VL-8B-Instruct-Q8_0.gguf --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --backend vulkan -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

The text encoder and the VAE may be left out when they lie beside the model, one folder up or in a folder next to the model's.

To change a picture, add `-i photo.jpg` (a JPEG or PNG) and say in the prompt what to change. The result has the picture's size, or the nearest that fits. The mmproj file is found beside the text encoder, or named with `--qwen-eye`.

Width and height must divide by 32. `QwenImage21Pipeline.Generate` takes several given pictures of the result's size, the command line and the [server](../guides/images-and-video.md#over-http) one. Not built: transparent pictures.

To apply a matching Qwen-Image 2.1 LoRA, add `--lora path/to/adapter.safetensors`. The adapter is applied to the transformer blocks. Blocks run on the processor while an adapter is active, so generation can be substantially slower than the device path. LoRA tensor names and shapes are checked when loading.

### Separate MLP projections

The loader also accepts Qwen-Image 2.1 GGUFs with separate `img_mlp.gate_layer` and `img_mlp.proj` matrices. It applies SiLU to the gate and multiplies by the projection before the output matrix. Fused `gate_up` files remain supported. LoRA targets follow the checkpoint's layout.

Parity hooks: the `STINGRAY_QWENIMAGE21_*` variables in [env-var-inventory.md](../reference/env-var-inventory.md).

### Pinned Diffusers VAE layout

The published Qwen-Image 2.1 VAE may use Diffusers tensor names and 2D kernels. The loader maps these names to the single-picture Wan operations and reads the kernels in their original flattened order. Existing Wan-layout files remain supported. Set STINGRAY_TEST_QWEN21_VAE_DIFFUSERS and STINGRAY_TEST_QWEN21_VAE_WAN to exercise the optional real-weight layout comparison. The test checks deterministic CPU encode and decode equality.

### ChatR Omni v0.2 compatibility (research only)

The [ChatR quantized component](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized/tree/d0d74a2c0c902631e0865fc589d8ee4a6d52231a) is not a standalone pipeline. Its Q4_K_M transformer was smoke-tested with the Qwen3-VL 8B Q8 encoder, Qwen-Image 2.1 BF16 VAE and its matching eight-step Turbo LoRA. Supply the adapter with `--lora`; the named eight-step adapter selects the fixed Turbo schedule even when the transformer filename does not contain `turbo`.

One 512×512 CPU run (seed 42, eight steps, CFG 1) completed in 462.6 s, with about 6.3 GB observed working set. This establishes compatibility, not upstream sampler parity or general quality. The model is subject to the Qwen Research licence; review the applicable terms before commercial use. No weights or sample are bundled.
