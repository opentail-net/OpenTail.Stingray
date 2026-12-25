# Z-Image-Turbo Family (Ultra-Fast 4-Step Distilled DiT)

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [stable-diffusion](stable-diffusion.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Community / Distilled DiT Foundation |
| **Model Formats** | GGUF (`z_image_turbo-Q5_K_M.gguf`) |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.ZImagePipeline` |
| **Synthesis Speed** | **4 Steps** to high-detail 512×512 synthesis. **Backends:** CPU and Vulkan GPU (`--device none` forces CPU). Measured 2026-12-24 on a Ryzen 5700G (integrated graphics, shared memory), 512×512, 4 steps, with loading: GPU 40.2 s, CPU 96.8 s (2026-12-25) ([all models](../diffusion-samples/README.md#time-and-memory)). Not a discrete-GPU figure. |
| **Text Conditioning** | Qwen3-4B as text encoder: the original (`Qwen3-4B-Q4_K_M.gguf`) or an altered copy (`Z-Image-AbliteratedV1.Q5_K_M.gguf`) |
| **Status & Confidence** | 🟢 **Admitted & Golden-Verified** (Tested with real checkpoints, documented in CLI README) |

---

## 1. Overview & Architectural Highlights

Z-Image-Turbo is an ultra-fast, adversarial/distilled diffusion transformer designed for real-time and near-instantaneous local image generation. By distilling multi-step flow trajectories into 4 discrete integration steps, it bypasses the compute overhead of traditional 20–50 step diffusion models.

### Key Architectural Characteristics
* **4-Step Adversarial Distillation:**
  Achieves sharp, artifact-free image generation in only 4 Euler steps with fixed timestep schedules ($t \in [1.0, 0.75, 0.5, 0.25]$).
* **Qwen Text Conditioning:**
  Uses a dedicated Qwen language model encoder rather than legacy CLIP, enabling rich linguistic prompt understanding and complex multi-clause sentence parsing.
* **GGUF-Native Execution:**
  Both the DiT backbone and the Qwen text conditioning model are quantized into GGUF. Measured 2026-12-23 with the Q4_0 file at 512×512 on integrated graphics: 5.7 GB in memory at the peak.

---

## 2. Checkpoints & Recommended GGUFs

| Component | Recommended File | Quantization | Size | Hugging Face Repository |
|---|---|---|---|---|
| **DiT Model** | `z_image_turbo-Q4_0.gguf` | `Q4_0` | 3.7 GB | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |
| **Qwen Encoder** | `Qwen3-4B-Q4_K_M.gguf` (the altered `Z-Image-AbliteratedV1.Q5_K_M.gguf`, 2.9 GB, works too) | `Q4_K_M` | 2.5 GB | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| **Tokenizer** | `tokenizer.json` | — | ~2 MB | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |
| **VAE** | `vae/` | FP16 | ~335 MB | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |

---

## 3. Usage & Code Examples

### CLI Command

```bash
# Generate high-detail image in 4 steps
stingray image \
  -m models/z_image_turbo-Q4_0.gguf \
  --vae models/z-image-turbo/vae \
  --qwen-encoder models/Qwen3-4B-Q4_K_M.gguf \
  --qwen-tokenizer models/z-image-turbo/tokenizer/tokenizer.json \
  -p "A serene mountain lake at sunrise, crystal clear water, highly detailed" \
  -W 512 -H 512 --steps 4 -o out.png   # --steps 8 takes about 1.5 times as long
```

The command uses the graphics chip when there is one, integrated ones included: measured 2026-12-24 on a Ryzen 5700G with the Q4_0 file, 4 steps, 512x512:
40.2 s against 96.8 s on the processor, with loading. `--backend cpu` uses the processor.

With the original Qwen3-4B, 4 steps (87.1 s with loading, busy PC) drew a better fisherman than 8 (135.2 s), which put an odd white object in one of his hands: one seed, 2026-12-23.
