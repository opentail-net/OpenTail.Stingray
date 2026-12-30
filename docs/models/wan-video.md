# Wan Video Family (Wan 2.1 & 2.2 3D Video DiT)

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [stable-diffusion](stable-diffusion.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Wan Video Team |
| **Model Formats** | GGUF (`wan2.1-t2v-1.3B-Q4_K_M.gguf`) & SafeTensors |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.Wan.WanPipeline`, `WanVaeDecoder3D` |
| **Modalities** | Text-to-Video. Image-to-Video with Wan 2.2 5B and an experimental Wan 2.2 A14B paired-expert path |
| **Architecture** | 3D Spatio-Temporal Diffusion Transformer (3D DiT) |
| **Video Exporter** | MP4 (H.264), GIF, or one PNG for each picture, by the output's name |
| **Status & Confidence** | Wan 2.1 pictures and Wan 2.2 5B have prior checks. A14B I2V has encoder parity and a real paired-checkpoint CLI smoke test, but the owner judged the 64×32 smoke clip visually unsatisfactory; further visual-quality work is intentionally deferred ([STATUS](../STATUS.md)) |

---

## 1. Overview & Architectural Highlights

**Which file:** for a clip from words FastWan 2.2 5B (three steps), for one that starts from a picture Wan 2.2 5B Turbo (four steps), both 24 pictures a second. Measured 2026-12-27 with Q8_0 on a Ryzen 5700G's integrated graphics, busy PC, whole runs with loading: FastWan 640×352 from words, 49 pictures (2 s) 298.4 s and 18.4 GB, before the decoder became faster; Turbo 512×512 from a picture, 49 pictures 314.4 s and 18.4 GB; Turbo 640×352 from a picture, 121 pictures (5 s) 609.7 s and 19.5 GB. At 256×256 FastWan draws nothing sensible, in the reference program either. What was checked and how is in [the plan](../4-performance/diffusion/2026-12-23-wan22-5b-plan.md).

![Six pictures from the two-second fox clip](../diffusion-samples/wan22-5b-fox-clip.jpg)

Six pictures from the clip made from words. [Open the full two-second Stingray clip](../diffusion-samples/wan22-5b-fox-from-words-2s.mp4). From a picture FastWan has two weaknesses, in the reference program too: the contrast jumps after the first picture, and movements come out larger than asked. Turbo keeps the picture's light and colours, but in a five-second clip it drew a grid of posts on open water, in the reference program too.

**Backends:** CPU, Vulkan and CUDA (see [STATUS](../STATUS.md)). Measured 2026-10-10 on a Ryzen 5700G iGPU (AMD Radeon, shared memory): single frame, 256×256, 20 steps, Vulkan: 100 s (soft output at that size).

Wan 2.1 and 2.2 are cutting-edge open video generation models based on a 3D Spatio-Temporal Diffusion Transformer. The architecture synthesizes temporally coherent video clips directly from text descriptions or reference starter images.

### Key Architectural Characteristics
* **3D Spatio-Temporal Patchification:**
  Breaks temporal video frames ($T \times H \times W$) into 3D voxel patches ($2 \times 8 \times 8$). Temporal attention tracks motion flow across frames, while spatial attention maintains per-frame photorealism.
* **3D Causal VAE Decoder (`WanVaeDecoder3D`):**
  Decodes compressed latents (16 channels, or 48 for Wan 2.2 5B) back to pictures. Every convolution over time looks back only, at the last two pictures, so a clip of n compressed frames has 4 n - 3 pictures, made one at a time.
* **Its own clip files:**
  Stingray writes MP4 and GIF itself, without `ffmpeg` or other programs. In the MP4 every picture is coded on its own, so a two-second clip of 640×352 is about 2 MB.

---

## 2. Checkpoints & Recommended GGUFs

| Model | Parameters | Resolution | Frames | Recommended Quantization | Typical Size | Hugging Face Repository |
|---|---|---|---|---|---|---|
| **Wan2.1-T2V-1.3B** | 1.3B | 480p / 720p | 16–81 frames | `Q4_K_M` | ~1.1 GB | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) *(no verified public GGUF repo)* |
| **FastWan2.2-TI2V-5B** | 5B | sides divisible by 32; 640×352 and larger | 49 (2 s) to 121 (5 s) | `Q8_0` | 5.4 GB, and 1.4 GB for `wan2.2_vae.safetensors` | see the plan |
| **Wan2.2-TI2V-5B-Turbo** | 5B | the same | 49 (2 s) to 121 (5 s) | `Q8_0` | 5.4 GB, and the same `wan2.2_vae.safetensors` | [hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF) |
| **Wan2.1-T2V-14B** | 14.2B | 720p | 16–81 frames | `Q4_K_M` | ~9.2 GB | [Wan-AI/Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) *(GGUF: [city96/Wan2.1-T2V-14B-gguf](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf))* |
| **Wan2.2-I2V-A14B** | 14B × two experts | 480p / 720p | 5+ frames (4 n + 1) | `Q4_K_M` | 9.65 GB per expert, plus 613 MB per LoRA | [QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF), with paired LoRAs from [lopi999/Wan2.2-I2V_General-NSFW-LoRA](https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA) |

---

## 3. Usage & Code Examples

### CLI Video Generation

```bash
# Two seconds from words. The text encoder and its tokenizer are the same for every Wan.
stingray image \
  -m models/wan2.2/FastWan2.2-TI2V-5B-q8_0.gguf \
  --vae models/wan2.2/wan2.2_vae.safetensors \
  --umt5-encoder models/wan2.1/models_t5_umt5-xxl-enc-bf16.safetensors \
  --umt5-tokenizer models/wan2.1/umt5-tokenizer.json \
  -p "a red fox trots through fresh snow towards the camera, low morning sun, cinematic" \
  --frames 49 -W 640 -H 352 --backend vulkan \
  -o fox.mp4
```

Add `--init-image photo.jpg` and the clip begins with that picture, in its shape and with about as many points as `-W` and `-H` ask for. Say in the prompt what should move. The Turbo file is the better one for this. The number of steps follows from the file's name ("fastwan" or "turbo"), so keep it.

### Wan 2.2 A14B Image-to-Video (experimental)

Use the low-noise checkpoint for `-m`, give its matching high-noise checkpoint, and pair each expert with its own LoRA. The A14B VAE/transformer path currently runs on the processor; the example uses a small smoke-test clip, not a recommended quality preset.

```bash
stingray image \
  -m models/wan2.2-a14b/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf \
  --high-noise-model models/wan2.2-a14b/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf \
  --low-noise-lora models/wan2.2-a14b/NSFW-22-L-e8.safetensors \
  --high-noise-lora models/wan2.2-a14b/NSFW-22-H-e8.safetensors \
  --high-noise-boundary 0.8 \
  --vae models/wan2.1/Wan2.1_VAE.safetensors \
  --umt5-encoder models/wan2.1/models_t5_umt5-xxl-enc-bf16.safetensors \
  --umt5-tokenizer models/wan2.1/umt5-tokenizer.json \
  --init-image start.jpg -p "a cinematic scene, gentle motion" \
  --frames 5 -W 128 -H 128 --steps 4 --backend cpu -o smoke.mp4
```

`--lora` is intentionally not used here: the two adapter options must stay paired with their respective experts, with the same number of adapters on each side. The real CLI path has produced a five-picture MP4 with both experts and both adapters on CPU; this confirms loading, conditioning, denoising and export, not visual quality. Larger resolutions and more steps will be substantially slower on CPU.

The 64×32, five-frame CPU smoke clip was reviewed by the owner and did not look right. Do not treat successful MP4 export as a quality pass. No more quality investigation is currently planned.

A clip has 4 n + 1 pictures (49, 81, 121); other numbers are rounded up. The first files the command looks for are the ones beside the model, so `--vae` and the two `umt5` options can be left out there.
