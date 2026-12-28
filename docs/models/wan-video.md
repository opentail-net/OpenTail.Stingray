# Wan Video Family (Wan 2.1 & 2.2 3D Video DiT)

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [stable-diffusion](stable-diffusion.md). Verification: [STATUS.md](../STATUS.md); measured commands: [RUNNING.md](../RUNNING.md).

| Property | Value |
|---|---|
| **Provider** | Wan Video Team |
| **Model Formats** | GGUF (`wan2.1-t2v-1.3B-Q4_K_M.gguf`) & SafeTensors |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.Wan.WanPipeline`, `WanVaeDecoder3D` |
| **Modalities** | Text-to-Video with Wan 2.1/2.2; Image-to-Video with Wan 2.2 5B or the experimental Wan 2.2 A14B paired experts |
| **Architecture** | 3D Spatio-Temporal Diffusion Transformer (3D DiT) |
| **Video Exporter** | MP4 (H.264), GIF, or one PNG for each picture, by the output's name |
| **Status & Confidence** | Single pictures with Wan 2.1 are admitted. Clips, and Wan 2.2 5B, work and are checked against their references, but the owner has not judged them ([STATUS](../STATUS.md)) |

---

## 1. Overview & Architectural Highlights

**Which file:** for a clip from words FastWan 2.2 5B (three steps), for one that starts from a picture Wan 2.2 5B Turbo (four steps), both 24 pictures a second. Measured 2026-12-27 with Q8_0 on a Ryzen 5700G's integrated graphics, busy PC, whole runs with loading: FastWan 640×352 from words, 49 pictures (2 s) 298.4 s and 18.4 GB, before the decoder became faster; Turbo 512×512 from a picture, 49 pictures 314.4 s and 18.4 GB; Turbo 640×352 from a picture, 121 pictures (5 s) 609.7 s and 19.5 GB. At 256×256 FastWan draws nothing sensible, in the reference program either. What was checked and how is in [the plan](../4-performance/diffusion/2026-12-23-wan22-5b-plan.md).

![Six pictures from the two-second fox clip](../diffusion-samples/wan22-5b-fox-clip.jpg)

Six pictures from the clip made from words. From a picture FastWan has two weaknesses, in the reference program too: the contrast jumps after the first picture, and movements come out larger than asked. Turbo keeps the picture's light and colours, but in a five-second clip it drew a grid of posts on open water, in the reference program too.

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

A clip has 4 n + 1 pictures (49, 81, 121); other numbers are rounded up. The first files the command looks for are the ones beside the model, so `--vae` and the two `umt5` options can be left out there.
### Wan 2.2 A14B image-to-video with paired LoRAs

A14B I2V uses two matched Q4_K_M transformer files. Pass the low-noise expert with `--model`, the high-noise expert with `--high-noise-model`, and each expert's matching LoRA separately. `--wan-low-noise-lora` and `--wan-high-noise-lora` accept an optional `:strength` suffix. Do not swap the two LoRAs. The current local LoRAs are from `lopi999/Wan2.2-I2V_General-NSFW-LoRA`, so check the checkpoint and adapter terms before any redistribution or paid use.

```bash
stingray image \
  -m F:/_models/video/wan2.2-a14b/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf \
  --high-noise-model F:/_models/video/wan2.2-a14b/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf \
  --wan-low-noise-lora F:/_models/video/wan2.2-a14b/NSFW-22-L-e8.safetensors \
  --wan-high-noise-lora F:/_models/video/wan2.2-a14b/NSFW-22-H-e8.safetensors \
  --init-image start.png \
  -p "a person turns to smile at the camera while snow falls" \
  -W 128 -H 128 --frames 33 --backend vulkan -o a14b-i2v.mp4
```

The paths for the Wan 2.1 VAE and UMT5 encoder/tokenizer can be supplied with `--vae`, `--umt5-encoder`, and `--umt5-tokenizer`. Stingray can discover those companion files when they are in the shared `wan2.1` folder. The default A14B schedule uses 40 steps, guidance 3.5 and shift 5. The example asks for 33 pictures, which is about two seconds at 16 fps. A quick run with `--steps 2` is only a wiring smoke and should not be used to judge output quality.

The paired-expert, both-LoRA I2V path has passed synthetic and real-weight checks. A 33-picture 128×128 Vulkan run with two steps and seed 42 took 270.2 seconds including model load. It produced a two-second MP4, but a sparse frame check showed severe distortion by the end. Treat this as a wiring and latency datapoint only. It is not a quality pass, and the low resolution/two-step schedule is not a representative product setting. The four-step comparison took 395.0 seconds. A 40-step default-schedule run took 3697.0 seconds including load, with about 24 GB process peak observed. All three runs showed severe end-frame corruption, including the default schedule. These runs do not establish a useful-quality clip. Investigate the corruption before attempting a larger or more expensive run. Keep this path experimental.
