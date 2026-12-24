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
| **Backends** | The transformer's blocks and, since 2026-12-24, the picture decoder on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor |
| **Speed** | Turbo, Q5_K_M, 512x512, 8 steps, with loading, on a Ryzen 7 5700G with integrated graphics: GPU 86.0 s, CPU 237.1 s; 8.4 GB at the peak ([all models](../diffusion-samples/README.md#time-and-memory)) |
| **Text Conditioning** | Qwen3-VL 8B, the output of its last layer |
| **Status** | Judged by eye on the real weights; stages not compared with a reference. See [STATUS.md](../STATUS.md) and the [samples](../diffusion-samples/README.md) |

---

## 1. Architecture

* 32 equal blocks, 4096 wide, 32 heads, on the text tokens followed by the picture tokens; a SiLU-gated MLP of 12288; one time modulation shared by all blocks; no biases.
* Text sees only the text before it and is modulated with time zero. Its keys and values therefore depend on neither the picture nor the step: they are computed once per prompt and reused by every step.
* Rotary positions on three axes (16, 56, 56), base 10000.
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
| **Decoder** | `qwen_image_2.1_vae_bf16.safetensors` | `Comfy-Org/Qwen-Image-2.1`, folder `vae` |

---

## 3. Usage

```bash
stingray image -m models/qwen-image-2.1-turbo-Q5_K_M.gguf \
  --qwen-encoder models/Qwen3VL-8B-Instruct-Q8_0.gguf --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --backend vulkan -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

Width and height must divide by 32. Not built: editing with reference pictures, transparent pictures, and the chat server.

Parity hooks: the `STINGRAY_QWENIMAGE21_*` variables in [env-var-inventory.md](../reference/env-var-inventory.md).
