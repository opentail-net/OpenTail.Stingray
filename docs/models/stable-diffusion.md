# Stable Diffusion Family (SD 1.5, SDXL, SD 3 / 3.5 MMDiT)

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [z-image-turbo](z-image-turbo.md), [wan-video](wan-video.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Stability AI |
| **Model Formats** | SafeTensors (`.safetensors`) and GGUF |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.StableDiffusion.StableDiffusionPipeline`, `SdxlPipeline`, `Sd3Pipeline` |
| **Backbones** | 2D UNet (SD 1.5 / SDXL) and Multimodal Diffusion Transformer (SD 3 / 3.5 MMDiT) |
| **Text Encoders** | CLIP ViT-L/14, OpenCLIP ViT-bigG, and T5-XXL |
| **Status & Confidence** | 🟢 **Admitted & Golden-Verified** (All components Level 2 Proven, end-to-end image generation verified) |

---

## 1. Overview & Architectural Highlights

The Stable Diffusion lineage spans three major architectural generations, all natively executable within OpenTail.Stingray without Python or external AUTOMATIC1111 / ComfyUI sidecars:

### Generation 1: Stable Diffusion 1.5 (Classic Latent UNet)
* **Resolution:** Native $512\times 512$ synthesis.
* **UNet Backbone:** 860M parameter cross-attention UNet operating in an $8\times$ downsampled latent space ($64\times 64\times 4$).
* **Text Encoder:** Single OpenAI CLIP ViT-L/14.
* **Performance:** **Backends:** CPU (AVX2/AVX-512) and Vulkan GPU (`--device none` forces CPU). Measured 2026-12-24 on a Ryzen 7 5700G with integrated graphics, with loading: 512×512, 20 steps, GPU 55.9 s, CPU 136.3 s ([all models](../diffusion-samples/README.md#time-and-memory)). Not a discrete-GPU figure.

* **Steering:** masks (`--mask`), ControlNet (`--control-net`, `--canny`) and add-ons (`--lora`), [with examples](../guides/images-and-video.md#more-things-to-do). SDXL has masks and add-ons, no ControlNet.

### Generation 2: SDXL (Stable Diffusion XL)
* **Resolution:** Native $1024\times 1024$ synthesis.
* **Dual Text Encoders:** Combines CLIP ViT-L with OpenCLIP ViT-bigG, concatenating pooled text embeddings and cross-attention tokens.
* **CLIP skip:** `stingray image --clip-skip 2 -m pony-v6-xl.safetensors ...` selects an earlier hidden state from both SDXL text encoders. The default, `1`, preserves current conditioning. Values 1–11 are supported. This setting changes token conditioning only; the pooled CLIP-G vector still comes from its final encoder output. It is available through `SdxlPipeline.Generate(..., clipSkip: 2)`, `ImageGenerationRequest.ClipSkip`, and the server API's `clip_skip` field.
* **Two passes:** a picture from words up to 512×512 is drawn again, lightly, at twice the size, which puts small faces right (`SecondPass`; `--second-pass 1` leaves it out, and in C# it is a parameter of `Generate`, off unless given).
* **Performance:** SDXL-Turbo, 4 steps, same PC: 1024×1024 in two passes GPU 36.0 to 36.9 s, CPU 79.7 s; 512×512 in one pass GPU 11.3 to 12.6 s, CPU 30.7 to 32.9 s.
* **Lightning models** (DreamShaper XL, Juggernaut XL, RealVisXL 5.0; the file's name says "Lightning"): 5 steps, guidance 2, Euler ancestral and a second pass of one step. 1024×1024: GPU 53.4 to 53.8 s, CPU 126.8 s. Guidance 1 is hazier; the makers' DPM++ SDE takes longer and was no better.
* **Which SDXL to use:** Turbo or a Lightning model. At the same size, 1024×1024 in two passes, with loading, on the same PC (2026-12-24):

  | Model | Steps | GPU | CPU only |
  |---|---|---|---|
  | SDXL-Turbo | 4 and 1 | 36.0 to 36.9 s | 79.7 s |
  | DreamShaper XL Lightning | 5 and 1 | 53.4 to 53.8 s | 126.8 s |
  | SDXL base 1.0 | 20 and 5 | 174 s (one run, files downloading beside it) | not timed |

  In a GPU run the CPU still reads the prompt, loads and saves, and does one step of turning the result into pixels ([what runs where](../diffusion-samples/README.md#time-and-memory)). Base also takes guidance, which draws every step twice.
* **Micro-Conditioning:** Injects image dimensions, crop coordinates, and target aspect ratio as conditioning vectors into the cross-attention layers.

### Late SDXL checkpoint checks

Candidate order (not the recommended-model list): NoobAI XL 1.1, Pony
Diffusion V6 XL, then RealVisXL V5.0 base. The Lightning variant is separate.
These entries describe the file-based SDXL path, not automatic installation
or permission to redistribute weights. The checks and limits follow below.

The standalone NoobAI XL 1.1 SafeTensors checkpoint selected the SDXL
pipeline in a 512×512 CPU smoke on 2026-12-30 using
`--clip-skip 2 --steps 2 --cfg-scale 2 --second-pass 1 --seed 42`.
Supply the separate CLIP tokenizer with `--clip-tokenizer`. This verifies
execution, not reference parity or image quality. A follow-up at 25 steps,
CFG 5.5 and Euler ancestral took 219 s on CPU but produced a distorted,
non-representative image for the sailboat prompt. Do not consider NoobAI
quality verified. A follow-up matched the pinned scheduler's leading spacing
and offset 1 (225.5 s), but the result was still distorted. The CLI, server
and Studio worker now select that schedule for the named 1.1 checkpoint; conditioning and
reference parity remain unverified before admission. The
[model card](https://huggingface.co/Laxhar/noobai-XL-1.1) lists Fair AI
Public License terms and marks the model Not-For-All-Audiences; product
admission and sample redistribution remain under review.

Pony V6 XL also requests CLIP skip 2, but the
[pinned candidate](https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL)
states additional restrictions on monetized inference despite its
permissive Hub metadata. It has not been validated locally or admitted.
Do not treat the metadata as commercial permission.

The locally available [RealVisXL V5.0 Lightning](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning)
ran at 512×512, five steps and CFG 2 on CPU on 2026-12-30. This does not
verify the distinct [V5.0 base](https://huggingface.co/SG161222/RealVisXL_V5.0)
checkpoint. The base checkpoint was previously tested separately at 1024²
on CPU and Vulkan, and against sd-cli (2026-11-30); see the
[completed verification](../done/2026-11-30-popular-diffusion-models-plan-completed-items-2026-12.md).
Those results predate subsequent SDXL conditioning fixes and are not a fresh
quality verdict. The pinned base FP16 file is `RealVisXL_V5.0_fp16.safetensors`
at `ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc`, SHA-256
`6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80`
(6,938,065,488 bytes). Both Hub cards identify OpenRAIL++ terms. No new
distributable sample is claimed by these checks.

### Generation 3: Stable Diffusion 3 & 3.5 (MMDiT)
* **Architecture:** Replaces the classic UNet with a Multimodal Diffusion Transformer (MMDiT).
* **Separate Text & Image Streams:** Blocks maintain distinct attention weights for text representations and image latents before joining them in a shared self-attention layer.
* **Triple Text Encoders:** Uses CLIP ViT-L, OpenCLIP ViT-bigG, and Google T5-XXL.

---

## 2. Checkpoints & Recommended Models

| Model | Architecture | Native Resolution | File Format | Typical Size | Hugging Face Repository |
|---|---|---|---|---|---|
| **SD 1.5 Pruned EMA** | UNet 2D | 512×512 | `v1-5-pruned-emaonly.safetensors` | ~4.27 GB | [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) |
| **SDXL 1.0 Base** | UNet 2D Dual-CLIP | 1024×1024 | `sd_xl_base_1.0.safetensors` | ~6.94 GB | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| **SD 3.5 Medium** | MMDiT | 1024×1024 | `sd3.5_medium.safetensors` | ~5.80 GB | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) |
| **SD 3.5 Large** | MMDiT | 1024×1024 | `sd3.5_large.safetensors` | ~16.2 GB | [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) |

---

## 3. Usage & Code Examples

### C# Image Generation (SD 1.5)

```csharp
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.StableDiffusion;

// 1. Load pipeline from standalone SafeTensors checkpoint
using var pipeline = StableDiffusionPipeline.Load("models/v1-5-pruned-emaonly.safetensors");

// 2. Generate image
pipeline.Generate(new ImageGenerationRequest
{
    Prompt = "A vintage steam locomotive crossing a stone bridge in autumn, oil painting style",
    NegativePrompt = "blurry, low quality, distorted",
    Width = 512,
    Height = 512,
    Steps = 20,
    Guidance = 5f,
    OutputPath = "locomotive.png",
    Progress = (step, total) => Console.Write($"\rStep {step}/{total}")
});
```

### CLI Command

```bash
# Generate image from prompt
stingray image -m models/v1-5-pruned-emaonly.safetensors \
               -W 512 -H 512 --steps 20 \
               -p "A cozy cabin in snowy woods at twilight, warm chimney smoke" \
               -o cabin.png
```
