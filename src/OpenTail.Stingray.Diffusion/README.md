# OpenTail.Stingray.Diffusion

Diffusion and multimodal video/audio generation for .NET 10: managed C# running in-process, with no Python, no subprocesses and no separate inference server, and NativeAOT compatible. The GPU paths call the vendor Vulkan or CUDA driver libraries, and ONNX-based components use ONNX Runtime; the diffusion math itself is C#.

Supports the entire modern image, video, and acoustic diffusion landscape: **Stable Diffusion 1.5, SDXL, Stable Diffusion 3 / 3.5, FLUX.1, FLUX.2 (dev, Klein 4B and 9B), FLUX.3 Klein, Krea-2, Stable Audio 3, Z-Image-Turbo, Qwen Image & Edit, Qwen-Image 2.1, Wan 2.1 / 2.2 Video, and HunyuanVideo / 1.5**, accelerated natively on CPU (AVX2/AVX-512) and GPU (Vulkan / CUDA).

[![.NET 10](https://img.shields.io/badge/.NET-10-blue)]()
[![NativeAOT](https://img.shields.io/badge/NativeAOT-ready-green)]()
[![Licence: proprietary and commercial](https://img.shields.io/badge/Licence-proprietary%20and%20commercial-red.svg)](https://github.com/opentail-net/OpenTail.Stingray/blob/main/LICENSE)

> **Part of the [OpenTail.Stingray](https://github.com/opentail-net/OpenTail.Stingray) ecosystem by [opentail.net](https://opentail.net)**

---

## Supported Architectures & Models

| Model Family | Core Backbone | Text Conditioning | Schedulers | Latent Channels | VAE | Capabilities |
|---|---|---|---|:---:|:---:|---|
| **Stable Diffusion 1.5** | 4-Stage UNet + Spatial Cross-Attn | CLIP-L (768d, ViT-L/14) | Euler, Euler-A, DDIM, DPM++ 2M, DPM++ 2M Karras, DPM++ SDE (Karras), LCM | 4 | 4-ch AutoencoderKL | Text-to-Image, Img2Img, ControlNet, LoRA |
| **Stable Diffusion XL (SDXL)** | 3-Stage UNet + 2048d Cross-Attn | Dual: CLIP-L (768d) + OpenCLIP-bigG (1280d) + Pooled (1280d) + Micro-Coords | Euler, Euler-A, DDIM, DPM++ 2M, DPM++ 2M Karras, DPM++ SDE (Karras), LCM | 4 | 4-ch AutoencoderKL | Text-to-Image, Img2Img, LoRA |
| **Stable Diffusion 3 / 3.5** | MMDiT Dual-Stream + Single-Stream DiT | Triple: CLIP-L (768d) + OpenCLIP-bigG (1280d) + T5-XXL + Pooled (2048d) | Rectified Flow-Matching | 16 | 16-ch AutoencoderKL | Text-to-Image |
| **FLUX.1 (schnell / dev)** | MM-DiT Dual-Stream + Single-Stream DiT | Dual: CLIP-L + T5-XXL | Rectified Flow-Matching | 16 | 16-ch AutoencoderKL | Text-to-Image |
| **FLUX.2 (dev / Klein 4B and 9B)** | MM-DiT Dual-Stream + Single-Stream, 4D RoPE | dev: Mistral-Small 24B; Klein: Qwen3-4B or 8B | Rectified Flow-Matching (Klein: 4 steps) | 32 (128 after 2x2 packing) | 32-ch AutoencoderKL | Text-to-Image; Klein also changes a picture as the prompt asks |
| **FLUX.3 Klein** | DiT with separate blocks for picture, followed pictures and text, then single-stream | Qwen3-VL 4B | Rectified Flow-Matching (16 steps) | 32 (FLUX.2's VAE) | 32-ch AutoencoderKL | Text-to-Image |
| **Krea-2 (Turbo / Raw)** | Single-Stream DiT | Qwen3-VL 4B | Rectified Flow-Matching (Turbo: 6 steps) | 16 | 16-ch Qwen/Wan VAE | Text-to-Image |
| **Qwen-Image 2.1 (and Turbo)** | 32-block Single-Stream DiT, RoPE {16,56,56} | Qwen3-VL 8B | Rectified Flow-Matching (Turbo: 8 steps) | 64 | Its own, 16 pixels a place | Text-to-Image, Image Editing |
| **Stable Audio 3** | Continuous MMDiT Audio Transformer | T5-XXL + Continuous Timing Fourier Features | Rectified Flow-Matching | 64 | Semantic-Acoustic Latent Decoder | Variable-Length Audio (1s-6min), 44.1kHz Stereo, TPDF Dithered WAV |
| **Z-Image-Turbo** | S3-DiT Scaled Transformer | Qwen3-4B LLM Text Encoder | Rectified Flow-Matching (4 steps) | 16 | 16-ch AutoencoderKL | Distilled Text-to-Image |
| **Qwen Image & Edit** | 60-layer MM-DiT + 3D-RoPE {16,56,56} | Qwen2.5-VL (3584d) | Rectified Flow-Matching (s=3.0) | 16 | 16-ch Qwen/Wan VAE | Text-to-Image, Image-to-Image Edit |
| **Wan 2.1 / 2.2** | Video DiT (1.3B / 5B / 14B) + 3D-RoPE {44,42,42} | UMT5-XXL (4096d) | Rectified Flow-Matching (s=3.0/5.0) | 16; 48 for the 5B | Causal Wan VAE (2.1: 16-ch, 2.2: 48-ch) | Text-to-Video, Image-to-Video (2.2 5B only), Dual-Model A14B |
| **HunyuanVideo / 1.5** | 54-layer Dual/Single DiT + 3D-RoPE {16,56,56} | Dual: LLaMA-3/Qwen-VL + CLIP-L/ByT5 | Rectified Flow-Matching (s=7.0) | 16 | 16-ch Causal VAE | Text-to-Video, Image-to-Video, Video Sequences |

---

## Key Capabilities

* **100% Native C# Engine:** Every tensor operation, cross-attention layer, normalization kernel, scheduler step, 3D/4D RoPE calculation, and VAE decode runs directly inside the .NET 10 CLR / NativeAOT runtime.
* **Unified Abstractions (`IDiffusionPipeline`):** Consistent API across UNet, DiT, MMDiT, and Video DiT model families with standardized generation requests (`InitImagePath`, `MaskImagePath`, `Strength`, `ControlImagePath`, `VideoFrames`) and progress reporting.
* **Video Generation & Exporters:**
  * `Mp4Writer`: MP4 clips without other programs: H.264 (constrained baseline, every picture coded on its own).
  * `GifWriter`: Standalone zero-dependency GIF89a streaming animator with 256-color uniform palette quantization, Netscape 2.0 infinite looping, and variable-length LZW compression.
  * `VideoFrameExporter`: Saves `.mp4` clips, looping `.gif` animations or numbered 24-bit PNG frame sequences (`_frame_0001.png`).
* **FLUX.2 (`Flux2/`):**
  * `Flux2Pipeline.Load` runs FLUX.2 dev; `Flux2Pipeline.LoadKlein` runs the distilled Klein 4B and 9B, and also changes a picture as the prompt asks.
* **FLUX.3 Klein (`Flux3Klein/`), Krea-2 (`Krea2/`), Qwen-Image 2.1 (`QwenImage21/`):** text to picture; Qwen-Image 2.1 also changes given pictures. The folder `Flux3/` was written before FLUX.3 came out and is not used.
* **Stable Audio 3 Engine (`StableAudio/`):**
  * `StableAudioDiT`: Continuous MMDiT transformer supporting variable sequence lengths (1s to 6min) with continuous duration/start timing Fourier embeddings.
  * `AcousticVaeDecoder`: Decompresses continuous 64-channel latent frames into pristine 44.1 kHz stereo audio waveforms.
  * `StableAudioPipeline`: Full end-to-end music and sound generation exporting directly to TPDF dithered 44.1 kHz stereo WAV files.
* **1–4 Step Distillation & Real-Time Streaming:**
  * `LcmScheduler`: Latent Consistency Model ODE solver ($c_{\text{skip}}$ / $c_{\text{out}}$ scaling) for ultra-fast 1–4 step generation with LCM-LoRAs.
  * `StreamBatchPipeline`: StreamDiffusion temporal batch pipelining (Batch = Time Step) and Residual Classifier-Free Guidance (R-CFG) for real-time 30–60 FPS processing.
* **Universal Multi-Scheduler:**
  * **Euler & Euler Ancestral:** Discrete 1000-step linear beta schedule.
  * **DPM++ 2M & DPM++ 2M Karras:** 2nd-order Adams-Bashforth ODE solver with Karras $\sigma$-distribution ($\rho = 7.0$).
  * **DPM++ SDE & DPM++ SDE Karras:** 2nd order with fresh noise, two network passes a step; for SDXL Lightning models.
  * **DDIM:** Deterministic inversion and sampling trajectory.
  * **Rectified Flow-Matching:** Euler flow trajectory with configurable flow shift ($s = 3.0, 5.0, 7.0$).
  * **LCM:** 1–4 step consistency trajectory.
* **LoRA (`LoraWeights`), Stable Diffusion 1.5 and SDXL:** `.safetensors` add-ons are worked into each weight as it is read, $W + s \cdot \frac{\alpha}{r}(B \times A)$; `loras:` of both `Load` methods. An add-on that does not fit the model is an error.
* **Masks (`InpaintMask`) and ControlNet (`ControlNetModel`, `CannyEdges`):** Stable Diffusion 1.5 has both, SDXL has masks; parameters of `Generate`.
* **Universal VAE Subsystem:**
  * `VaeDecoder`: Decodes 4-channel and 16-channel latents to RGB pixels $[3, H, W]$ and video frames $[3, T, H, W]$.
  * `VaeEncoder`: Encodes input images to Gaussian latent distributions for **img2img** and **video initialization (I2V)**.
* **Integrated Super-Resolution (`RRDBNet`):** Built-in ×2 and ×4 Real-ESRGAN upscaling with bicubic blending support.
