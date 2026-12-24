# FLUX.3 Image Klein

**Owner, 2026-12-24: "download, code for, add, test"**, then for the community's turbo add-on: "download it too (I suspect it will be worse)".

Goal: `stingray image -m flux-3-image-klein-Q4_K_M.gguf -p "..."` draws a picture on the graphics chip and on the processor, as the makers' own code would.

## Files (all in `F:\_models\diffusion`)

| File | Size | For |
|---|---|---|
| `flux3-klein\flux-3-image-klein-Q4_K_M.gguf` | 3.67 GB | the makers' quick model: 16 steps, no guidance (a "flow map": it is also told the next noise level) |
| `flux3-klein\flux-3-image-klein-base-Q4_K_M.gguf` | 3.65 GB | the slow model: 50 steps with guidance 4; needed by the add-on |
| `flux3-klein\Flux-3-Klein-turbo-pdd-4_8-steps-comfy.safetensors` | 0.70 GB | NoiseToNova's add-on for the slow model: 8 or 4 steps, no guidance |
| `krea-2-turbo\Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | 2.5 GB | reads the prompt; already here for Krea-2 |
| `flux2-vae.safetensors` | 0.3 GB | FLUX.2's picture decoder; already here |

Black Forest Labs has no turbo version of its own (looked on Hugging Face, 2026-12-24).

## References

Black Forest Labs' own code (`flux3/{dit,sampling,text_encoder,pipeline,autoencoder}.py`, Apache-2.0) is the truth; stable-diffusion.cpp `flux3.hpp` agrees with it on everything below. Read, not run.
Expected numbers come from our own small PyTorch script with made-up weights, `C:\Git-Public\example\flux3-ref\make_golden.py` (outside the repo).

## What the model does

- **Three kinds of rows ("modes")**: `image` (being drawn), `image_cond` (pictures to follow, optional), `txt`. 5 early blocks for each mode on its own rows only, then 28 blocks over all rows joined in the order image, image_cond, txt.
- **Block** (one for all): `m = (1 + scale) * LayerNorm(x, no weights, eps 1e-6) + shift`; `q, k, v` from `m`; RMS norm (eps 1e-6, stored scale used as it is) on `q` and `k`, then the positions; `gate, up = mlp_in(m)` halves;
  `x += g * (attn_out(attention) + mlp_out(silu(gate) * up))`. No biases anywhere.
- **Modulation**: `shift, scale, g = lin(silu(vec))` in that order, one `lin` for each stage and mode: `{early,single}_stream_modulations.{image,image_cond,txt}.lin`. All blocks of a stage share it.
- **Time**: `vec = time_in(e(t)) + ref_time_in(e(t_next))`, where `e` is 256 values of 1000 t, cosines first, period 10000, and `time_in` is linear, SiLU, linear. `t` is the level for `image` and **0 for the other modes**; `t_next` is the same for all.
  The slow model has no `ref_time_in`.
- **Positions**: four axes of a quarter head each, theta 10000, neighbouring pairs rotated. Image row r, column c: (0, r/2, c/2, 0). Followed picture i (from 0): (0, r/2, c/2, -(1+i)). Text row i: (0, 0, 0, i).
- **Last layer**, image rows only: `shift, scale = final_layer.image.adaLN_modulation.1(silu(vec of image))`, LayerNorm as above, `final_layer.image.linear`.
- **Noise levels**: `t = 1 - i/steps`, then `16 t / (1 + 15 t)`; `x += (t_next - t) * velocity`. Slow model: `velocity = empty + 4 * (prompt - empty)`, the empty prompt encoded like any other.
- **Text**: Qwen3-VL-4B, `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, at most 4096 tokens, filled up at the end with `<|endoftext|>` to a multiple of 80. States after layers 4, 8, ... 32 side by side: 8 x 2560 = 20480.
  The transformer sees the filling rows too. A filling row sees the prompt but neither itself nor other filling rows, and stands at position 1, so **all filling rows are the same**: one is computed and repeated.
- **Decoder**: FLUX.2's, as in `Flux2Pipeline`: rows [h*w, 128] with h, w = size / 16.

## Contracts this must satisfy

| Contract | What callers rely on | How it is met |
|---|---|---|
| `IDiffusionPipeline.Generate(ImageGenerationRequest)` | writes the picture; steps 0 = the model's own default; guidance 1 = nobody set it | as `Krea2Pipeline` |
| `IVisionOpsBackend.AdaLNModulate`, `ScaleGateAdd` | rows from 0; existing callers unchanged | new overloads with a first row; the default throws, the existing ones pass 0 |
| `Flux2KleinTextEncoder` | 512 rows, layers 9, 18, 27, rows at their own positions, theta 1e6 | unchanged numbers; its layers move into a shared class |
| `Flux2Pipeline` decoding | same pictures | the shared helper is its code, moved |
| `QwenImage21RoPE.Build(int positions)` | Krea-2, Qwen-Image 2.1 | converts and calls the new form; same numbers |
| Files named flux2, flux1, krea | go where they go today | FLUX.3 is asked first and only by `flux3`, `flux.3`, `flux-3`, `flux_3` |

## Steps

### Part 1: text to picture

Steps 1 to 10 are done (2026-12-24). Read against this plan: one mistake found and fixed (the processor changed the projected prompt that every step reads). Tests: `Flux3FastTests` and `VulkanHeadNormRopeTests` 14 of 14, the shared classes 80 with 22 heavy ones skipped, those heavy classes run on their own 24 of 24, `Tests.Vulkan.Fast` 53, `ImageRoutingTests` 15.

- [x] 1. `TextEncoders/Qwen3HiddenStates.cs`: the layers of `Flux2KleinTextEncoder` moved into a class that takes the weights, theta, the layers to return, and the filling rows' count and position. `Flux2KleinTextEncoder` uses it.
- [x] 2. `QwenImage21RoPE.Build` for positions with halves and any number of axes.
- [x] 3. `Flux3Klein/Flux3KleinParams.cs`: sizes from the file. (The folder `Flux3/` already holds older guesswork, written before the model came out; whether it goes is the owner's decision.)
- [x] 4. `Flux3Klein/Flux3KleinModel.cs` on the processor, with followed pictures.
- [x] 5. First row for `AdaLNModulate` and `ScaleGateAdd` on Vulkan (each mode scales its own rows of the joined tensor).
- [x] 6. `Flux3Klein/Flux3KleinGpuBlocks.cs`.
- [x] 7. `Flux3Klein/Flux3KleinTextConditioning.cs`.
- [x] 8. `Flux2Vae.DecodeTokens` shared with `Flux2Pipeline`; `Flux3Klein/Flux3KleinPipeline.cs`.
- [x] 9. Command line: `IsFlux3`, `RunFlux3`; the text encoder is also found in a folder beside the model's folder.
- [x] 10. Fast tests against the script's numbers: velocity without and with two followed pictures, text states with filling, noise levels, positions, template and filling, file names, device against processor.
- [x] 11. Real pictures (2026-12-24, 512x512, 16 steps, seed 42, first try, one run each):

  | Prompt | Whole run | Each step | Peak memory | By eye |
  |---|---|---|---|---|
  | six friends at a table | 120.3 s | 6.2 s | 3.2 GB | six people, all six faces, natural hands |
  | shop sign "Fresh Bread Daily" | 112.7 s | 6.2 s | 3.2 GB | every letter right |
  | the makers' example, 230 words | 132.9 s | 7.4 s | 3.4 GB | follows the caption: leash, clothes, bench, light |

  Side by side with Krea-2 and FLUX.2 Klein in watercolour (samples page). **Approved by the owner, 2026-12-24: "all good for watercolor. admit"** (the quick model; the turbo add-on with 4 steps is "not worth it imo").
- [x] 12. Docs: `docs/models/flux3-klein.md`, `flux.md`, models README, STATUS and the [samples page](../diffusion-samples/README.md).

### Part 2: the turbo add-on

The author's own code is in the add-on's page (`PDDWrapper`, read 2026-12-24, not run) and agrees with the rules below.

Steps 13 to 15b are done (2026-12-24). Tests: `Flux3TurboTests` 13 of 13 (among them: the add-on's names and sizes against the real slow model), `Flux3FastTests` 8 of 8, `ImageRoutingTests` 15, `ImageCommandSmokeTests` 6 with 5 skipped.
The diff was read against this plan; nothing to fix. On the processor the add-on is kept as float numbers, about 1 GB; on the chip at half precision.

- [x] 13. `Flux3Klein/Flux3KleinTurbo.cs`: opens the add-on, which the slow model alone takes. It gives, by a matrix's name in the model's file, its two low-rank parts (`diffusion_model.<name>.lora_A.weight` [128, in], `lora_B.weight` [out, 128], factor `alpha` / 128 = 1), the noise levels, and the last layer of a jump. A matrix the model lacks, or a wrong size, is an error, so nothing is left out silently.
- [x] 14. Low-rank additions beside the packed weights, `y = W x + B (A x)`: the picture's early blocks and the 28 joint blocks (six matrices each; in the joint blocks for the text rows too), `emb_in.image`, `early_stream_modulations.image.lin`, `single_stream_modulations.image.lin` and `final_layer.image.adaLN_modulation.1`. The weights stay packed, because packing the sum again would lose part of a small addition.
  - On the processor: in `Flux3KleinModel.Linear`, by name.
  - On Vulkan: per block, two more products and an addition for each matrix, with the low-rank parts at half precision, the format the chip multiplies fastest (0.1 to 0.5% of their values are small enough to lose digits there).
    `SgemmSiluGate` takes packed weights only, so with the add-on the gated values are made first (`SiluGateMul`) and used for both products. `AddInPlace` splits long additions by itself (checked).
- [x] 15. Levels and last layer: jumps of 128 / steps on the add-on's grid; 8 and 4 steps, others are refused with a message. A step at grid point n uses level `sigmas[n]`, goes to `sigmas[m]` (0 after the last), and its last layer is the sum over n..m-1 of `heads[i]` times its share of the level difference. That matrix replaces `final_layer.image.linear`; no guidance (it is trained in).
- [x] 15a. Command line: `--turbo <file>` (the picture command has no option for add-ons yet). Used only when named, and only by FLUX.3's slow model; any other model refuses it with a message. Steps default to 8 with it.
- [x] 15b. Tests: low-rank addition on the processor equals the same matrices added up front; device equals processor with the add-on; the fused last layer against a small case worked out by hand; steps other than 8 and 4 refused; an add-on for another model refused.
- [ ] 15c. The same prompts and seeds: 16 steps without the add-on, 8 and 4 with it. **Drawn 2026-12-24** (samples page): the quick model does everything as asked in all four prompts (107.4 to 120.3 s); the add-on miscounts the bottles and lemons with 8 steps and the lemons with 4, and its skin is harsher (67.8 to 73.9 s and 39.8 to 42.0 s). Still open: the owner's verdict.

### Part 3: later, if wanted

- [ ] 16. Changing pictures (`--init-image`): one picture up to 4 MP, or up to ten of 1 MP.
- [ ] 17. The makers' prompt writer (`flux-3-image-klein-pup`, a Qwen3.5 9B, 5.6 GB). They say to always use it; short prompts may look weaker without it.

## Estimates

16 steps at 512x512 were estimated at about 110 s of drawing; measured: 93 s for a short prompt, 112 s for a long one (step 11).
