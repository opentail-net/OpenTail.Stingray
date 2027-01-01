# Krea-2 Turbo and Raw

[← Back to Architecture Cards](README.md)

Related: [z-image-turbo](z-image-turbo.md), [stable-diffusion](stable-diffusion.md).

**First picture on the real weights: 2026-12-23**, 512x512, 8 steps, on the integrated graphics of a Ryzen 5700G: 288.0 and 346.1 s with loading and 8.2 GB at the peak (two runs on a
busy PC; stable-diffusion.cpp 306.3 s, one run). **After the speed work, 2026-12-24:** 6 steps, GPU 98.4 s, CPU 278.3 s, 8.5 GB at the peak on the GPU ([current times](../diffusion-samples/README.md#time-and-memory)). Face, hands, writing and scene follow the prompt; see the [comparison](../diffusion-samples/README.md). On small made-up weights the graphics route agrees with
the processor. No stage has been compared with stable-diffusion.cpp, whose Krea-2 source this follows.

**6 steps are the default since 2026-12-23**: over seven pictures at 512x512 (two seeds of six friends, a handshake, a fisherman's sign, a pianist's hands, a menu, an anime scene) no loss was seen against 8, in 186 to 189 s
instead of 242 to 249 s, with loading. `--steps 4` takes 130 to 136 s: hands, faces and letters still hold, fine texture does not.

### Defaults and timing evidence

The CLI defaults to `--backend auto`: Krea tries Vulkan, falling back to CPU if unavailable. `--backend cpu` forces CPU. The default is Turbo, six steps, no CFG; Raw uses 52 steps and CFG 4.5. Historical 512×512 six-step timing with loading: Vulkan 98.4 s, CPU 278.3 s (2026-12-24, Ryzen 5700G). These are machine-specific, not guarantees.

On AMD Cezanne (PCI `1002:1638`), the Vulkan Q4_K GEMM uses 32-row-tile strips for the measured Krea-2 projection shapes. The strip controls the order of the workgroups. Six-step Turbo renders at seed 42027 produced byte-identical PNGs. Full 512×512 renders took 98.2–99.7 s with the previous schedule and 94.8 s with the new schedule. At 1024×1024 the times were 430.2 and 417.2 s. Alternating both shaders in the same render reduced warmed denoising step times by 4.7% and 3.5%, respectively, on the Ryzen 7 5700G.

2026-12-31 exploratory Vulkan runs, Q4_K_M, six steps, seed 42027, same detailed portrait prompt, wall time and peak process working set (GiB). Provisional single runs, not controlled benchmark averages:

| Resolution | Standard | Experiment | Outcome |
|---|---:|---:|---|
| 512×512 | 118.7 s / 7.69 GiB | joint GQA 124.4 s / 7.61 GiB | Slower; opt in only |
| 1024×1024 | 460.5 s / 9.39 GiB | joint GQA 554 s / 9.00 GiB | Slower; opt in only |
| 512×512 | 124.1 s / 7.73 GiB | two-block batch 117.2 s / 7.68 GiB | Identical pixels; provisional |
| 1024×1024 | 453.2 s / 9.46 GiB | two-block batch 457.2 s / 9.34 GiB | Identical pixels; no speed win |

Later on 2026-12-31 the experimental attention path (`STINGRAY_VULKAN_JOINT_GQA`, slower and not bit-identical) made way for the usual attention kernel, which now lets four query heads share a head of keys and values: always on, the same numbers, and faster ([measured](../4-performance/diffusion/2026-12-31-operation-screen-plan.md)). `STINGRAY_KREA2_BATCH=2` batches two blocks (default one). `STINGRAY_PROFILE_KREA2=1` prints stage wall times without prompt contents. An FP16 down-projection cache experiment took 125 s / 12.97 GiB versus 126.1 s / 7.62 GiB at 512px; it was not worth the memory and is not retained. The experimental conversion failed a synthetic indexing check, so its timing is not quality-validated and must not be used as a speed claim.

**Add-ons (LoRA), since 2026-12-24:** `--lora file.safetensors`, one or more, each with its strength after a colon. Checked by eye with Krea's own soft watercolour add-on
([with and without](../diffusion-samples/README.md#steering-a-picture)); no number was compared with a reference.

**Raw** is the undistilled base that Turbo was made from: the same network, more variety, a negative prompt, and about seventeen times Turbo's work for a picture (52 steps, each run with and without the prompt).
Krea means it for training and advises Turbo for drawing.

| Property | Value |
|---|---|
| **Provider** | Krea |
| **Model Formats** | GGUF with the original tensor names (`Krea-2-Turbo-Q4_K_M.gguf`, `Krea-2-Base-Q4_K_M.gguf`) |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.Krea2.Krea2Pipeline` |
| **Steps, Turbo** | 6 Euler steps unless `--steps` says otherwise (Krea uses 8), no guidance, flow shift 1.15 |
| **Steps, Raw** | 52 Euler steps, guidance 4.5, flow shift from 0.5 to 1.15 with the picture's size |
| **Backends** | The transformer's blocks and the picture decoder on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor |
| **Text Conditioning** | Qwen3-VL 4B, the outputs of twelve of its layers |
| **Status** | Draws well by eye on the real weights; stages not compared with a reference |

---

## 1. Architecture

* Text fusion: two transformer blocks look across the twelve encoder layers of one token, a 12 to 1 projection joins them, two more blocks look across the tokens.
* 28 equal blocks on the text tokens followed by the picture tokens: 48 query heads and 12 key/value heads, a sigmoid gate on the attention output,
  a SiLU-gated MLP, one time modulation shared by all blocks plus a stored offset for each.
* Rotary positions on three axes (32, 48, 48), base 1000; all text tokens are at position zero.
* Picture decoder: the one Qwen-Image uses (16 channels).

---

## 2. Files

| Component | File | Hugging Face repository |
|---|---|---|
| **DiT, Turbo** | `Krea-2-Turbo-Q4_K_M.gguf` | `realrebelai/KREA-2_GGUFs` (third party), folder `TURBO` |
| **DiT, Raw** | `Krea-2-Base-Q4_K_M.gguf` | the same, folder `BASE` |
| **Text encoder** | `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | `unsloth/Qwen3-VL-4B-Instruct-GGUF` |
| **Decoder** | `qwen_image_vae.safetensors` | the one used for Qwen-Image |

The encoder and the decoder are looked for in the model's folder, then in the folder above. `--qwen-encoder` and `--vae` override that.

---

## 3. Usage

```bash
stingray image -m models/krea-2-turbo/Krea-2-Turbo-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

The noise levels are those of Krea's own code and of diffusers: `--steps` of them evenly spaced from 1, shifted by e^1.15, then 0. stable-diffusion.cpp spreads its levels down to 1/1000, so the last
of its 8 steps removes 0.3% of the noise: `--steps 7` here comes close to its picture with 8. Pictures made here before 2026-12-23 evening used its levels.

Width and height must divide by 16. A picture of 1024x1024 takes 399.3 s with 6 steps on the integrated graphics, 9.1 GB at the peak (2026-12-31, one run; on 2026-12-25 it took 426.7 to 433.3 s, 4 steps 288.2 s and 8 steps 565.1 s). Six friends at a table came out with six sound faces each time; 6 steps
looked as good as 8, 4 a little softer (seed 42, judged by eye).

Parity hooks: `STINGRAY_KREA2_DUMP_COND_PATH`, `STINGRAY_KREA2_INJECT_NOISE_PATH`, `STINGRAY_KREA2_DUMP_LATENT_PATH`.

### Raw

```bash
stingray image -m models/krea-2-turbo/Krea-2-Base-Q4_K_M.gguf -p "a red fox in snow" --negative-prompt "blurry" -W 1024 -H 1024 --backend vulkan --seed 1 -o out.png
```

* Only the file's name tells Raw from Turbo: a word of it is `raw` or `base`, and none contains `turbo`. Anything else runs as Turbo.
* `--cfg-scale` is 4.5 by default, which is what Krea calls 3.5: Krea counts from the prompt's own velocity, this engine, like stable-diffusion.cpp, from the empty prompt's. 1 turns guidance off and halves the time.
* Krea made Raw for pictures up to 1024 on a side, and Turbo for 1024 to 2048.
* Raw's GGUF has two matrices that Turbo's lacks, `last.up` and `last.down`. Neither Krea's code nor diffusers reads them, and neither does this engine.
