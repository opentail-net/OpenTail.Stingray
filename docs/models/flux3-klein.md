# FLUX.3 Image Klein

[← Back to Architecture Cards](README.md)

Related: [flux](flux.md), [krea-2](krea-2.md).

**First pictures on the real weights: 2026-12-24**, 512x512, 16 steps, Q4_K_M, on the integrated graphics of a Ryzen 5700G: 112.7 and 120.3 s with loading for short prompts, 132.9 s for a
prompt of 230 words, and 3.2 to 3.4 GB at the peak (one run each). After the speed work of the same day: GPU 97.3 s, CPU 305.1 s, 3.7 GB on the GPU ([current times](../diffusion-samples/README.md#time-and-memory)). Six friends at a table, the words on a shop sign and the makers' own example (a man with his dog) follow the prompt, judged by eye.
On small made-up weights the transformer and the text states agree with numbers from the makers' published code, and the graphics route agrees with the processor. No stage has been compared on the real weights.

| Property | Value |
|---|---|
| **Provider** | Black Forest Labs |
| **Model Formats** | GGUF with the original tensor names (`flux-3-image-klein-Q4_K_M.gguf`, `flux-3-image-klein-base-Q4_K_M.gguf`) |
| **Engine Implementations** | `OpenTail.Stingray.Diffusion.Flux3Klein.Flux3KleinPipeline` |
| **Steps, quick model** | 16 Euler steps unless `--steps` says otherwise, no guidance; each step is also told the next noise level |
| **Steps, slow model (`base`)** | 50 Euler steps, guidance 4, a negative prompt. One picture so far, 256x256 with 25 steps: 115.6 s, right by eye |
| **Steps, slow model with the turbo add-on** | 8 steps (or 4), no guidance: `--turbo`, see below |
| **Backends** | The transformer's blocks and the picture decoder on a graphics device through Vulkan where there is one (`--backend cpu` turns that off); the prompt is read on the processor |
| **Text Conditioning** | Qwen3-VL 4B, the outputs of eight of its layers |
| **Status** | The quick model draws well by eye on the real weights |

---

## 1. Architecture

* Three kinds of rows: the picture, pictures to follow, the text. Each has five blocks of its own; then 28 blocks run over all rows together.
* A block's attention and gated MLP read the same normalised rows, and their sum is added once. The time modulation is shared by all blocks of a stage.
* Rotary positions on four axes; the text counts along the fourth.
* The prompt is filled up to a multiple of 80 tokens, and the transformer sees the filling.
* Picture decoder: FLUX.2's.

---

## 2. Files

| Component | File | Hugging Face repository |
|---|---|---|
| **Transformer, quick** | `flux-3-image-klein-Q4_K_M.gguf` | `unsloth/flux-3-image-klein-GGUF` (third party) |
| **Transformer, slow** | `flux-3-image-klein-base-Q4_K_M.gguf` | `unsloth/flux-3-image-klein-base-GGUF` (third party) |
| **Turbo add-on for the slow one** | `Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors` | `NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps` (third party) |
| **Text encoder** | `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | `unsloth/Qwen3-VL-4B-Instruct-GGUF` |
| **Decoder** | `flux2-vae.safetensors` | the one used for FLUX.2 |

The encoder and the decoder are looked for in the model's folder, then in the folder above, then in the folders beside the model's own. `--qwen-encoder` and `--vae` override that.

---

## 3. Usage

```bash
stingray image -m models/flux3-klein/flux-3-image-klein-Q4_K_M.gguf -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

* Width and height must divide by 16.
* The tensors, not the file's name, tell the quick model from the slow one.
* The makers advise long, detailed prompts, which their own prompt writer makes from short ones; it is not built in here.

### The turbo add-on

```bash
stingray image -m models/flux3-klein/flux-3-image-klein-base-Q4_K_M.gguf --turbo models/flux3-klein/Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors -p "a red fox in snow" -W 512 -H 512 --seed 1 -o out.png
```

* 8 steps, or 4 with `--steps 4`; it was made for these two only, and for the slow model only.
* The add-on is a small correction beside each of the model's matrices, plus a last layer of its own for every step. The model's weights stay packed as they are.
* 512x512 on the same integrated graphics, with loading, one run each (2026-12-24): 8 steps 70.1 and 73.9 s, and 83.1 s for the prompt of 230 words; 4 steps 42.0 and 42.7 s; 3.9 GB at the peak.
  Six friends, the shop sign and the man with his dog come out right in 8 steps, the friends and the sign in 4 too. Fine detail is rougher than the quick model's.
* Its author says that small and distant faces are weak, as in the slow model itself.

The [server](../guides/images-and-video.md#over-http) draws with it too, without the turbo add-on. Not built: changing a picture (`-i`), pictures to follow from the command line, box control.

Parity hooks: `STINGRAY_FLUX3_DUMP_COND_PATH`, `STINGRAY_FLUX3_INJECT_NOISE_PATH`, `STINGRAY_FLUX3_DUMP_LATENT_PATH`.
