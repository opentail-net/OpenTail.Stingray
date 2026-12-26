# Chroma1: HD, Flash, Base and Radiance

Owner's request of 2026-12-26: download and support **all four**. Correctness first; speeds are rough figures, as another program works on this PC.

Chroma1 (lodestones, 8.9 billion values) is FLUX.1-schnell's transformer with two changes: one small network gives every block its shifts, scales and gates (FLUX has a layer of its own in
each block for that), and only T5 reads the prompt (no CLIP). Radiance draws pixels itself, with no picture decoder.

Nothing is built until its box is ticked. None of the four is on the approved list until the owner has seen the pictures.

## The files (`F:\_models\diffusion\chroma1\`)

| Model | File | Size |
|---|---|---|
| HD | `Chroma1-HD-Q4_K_M.gguf` (silveroxides) | 5.57 GB |
| Flash | `Chroma1-HD-Flash-Q4_K_M.gguf` (silveroxides) | 5.57 GB |
| Base | `Chroma1-Base-Q4_K_M.gguf` (silveroxides) | 5.57 GB |
| Radiance, 1 April | `Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf` (stduhpf) | 6.21 GB |
| Radiance, the makers' newest | `latest_x0_full_20M_dataset_run_1024.safetensors` (lodestones, 2026-07-27) | 19.01 GB |

HD, Flash and Base have the same tensors and shapes, so **only the file's name tells them apart**. All use FLUX.1's `ae.safetensors`, `t5xxl*.safetensors` and `tokenizer_2/tokenizer.json`.

## References

- stable-diffusion.cpp `3c7d6a5`, `src/model/diffusion/flux.hpp` (runs here, so it is the check with numbers).
- ComfyUI `42fcf290`, `comfy/ldm/chroma/` (read only): the authority for Radiance's newer files.
- diffusers `pipeline_chroma.py` and the makers' model cards.
- The makers' own program for Radiance, `inference_reference_code.py` and `src/models/radiance.py` in lodestones/Chroma1-Radiance (read on 2026-12-26, not run): the authority for its settings and its newest file.

## Contracts this must satisfy

- `IWeightLoader`: `TryGetRaw` gives [rows, columns] of a GGUF matrix and declines for safetensors; `ReadF32` always works. The FLUX transformer reads through `GgufModel` today and must read through this, for the makers' file.
- `EulerFlowScheduler.Denoise`: gives (latent, level) and expects the velocity; `sign: -1`.
- `T5Encoder.Encode(tokens, validLen)`: rows after `validLen` are seen by nobody, but get a result.
- `IDiffusionPipeline`: a guidance of 1 in the request means that nobody set it (Krea-2).
- FLUX.1 itself must draw the same picture as before, byte for byte.

## The maths

1. **Table of settings.** 344 rows of 3072, from the noise level alone, so both guidance passes share it. Row `i` starts as [level, 16 values; guidance **0**, 16 values; `i`, 32 values], each the usual
   cosines then sines of 1000 times the number. Then `in_proj`, five times `x += out_layer(silu(in_layer(rmsnorm(x))))`, `out_proj`.
   Order: 38 single blocks x (shift, scale, gate); the picture side of 19 double blocks x (shift, scale, gate) x (attention, MLP); their text side alike; the last layer's shift and scale.
2. **Text.** T5 sees the real tokens only. The transformer sees those **and one row of padding**. So: T5 over `real + 1` tokens with `validLen = real`, and no mask in the transformer. At most 512.
3. **Places.** Text at 0, picture at (0, row, column). Files with a tensor called `__sequential__` (Radiance from 22 May 2026) number the text 0, 1, 2, ... on the first axis.
   The makers' program always does (`make_text_position_ids`). stable-diffusion.cpp does not know this, so it can check the newest file only with our numbering off.
4. **Radiance.** Patches of 16 pixels through `img_in_patch`. After the last block, four small networks per patch, whose weights are made from the patch's row (gate, value, output; each column
   normalised), run over its 256 pixels; then one 3x3 convolution. With `__x0__` the model predicts the picture, so velocity = (noisy - predicted) / level. `__32x32__` files are refused.
5. **Levels.** The beta schedule: `rint(ppf(1 - i/n) * 999) + 1` thousandths, repeated ones left out, then 0.

| Model | Steps | Guidance | Levels | Source |
|---|---|---|---|---|
| HD | 26, Euler | 3.5 | beta 0.6, 0.6 | ComfyUI's own workflow, "the shift intended by the creator" |
| HD, the other way | 40, Euler | 3.0 | even, shift 3 | the makers' model card and `scheduler_config.json`: to be compared by eye |
| Flash | 8, Heun (15 passes) | none | even | the makers' note on the upload: "heun 8 steps CFG=1", and their `scheduler_config.json` (shift 1, no beta) |
| Base | 26, Euler | 3.5 | beta 0.6, 0.6 | as HD; the makers' scheduler file asks for the beta schedule |
| Radiance | 28, Euler | 3.5, away from an **empty** text | the makers' own: quantiles of a parabola, moved towards the noise by e | the makers' program (`cfg=3.5 steps=50 mu=1.0`, "28 is a fast setting") |
| Radiance, the other way | 30, Euler | 3.5 | beta 0.4, 0.4 | ComfyUI's workflow: harsher colours in the first sample, so not the default |

## Steps

- [x] C1. The FLUX transformer reads any weight file; the settings come from the table or FLUX's own layers; places on the first axis. FLUX.1's pictures unchanged.
- [x] C2. The table, beta levels, Heun steps, the pipeline (text, guidance, both backends).
- [x] C3. HD against stable-diffusion.cpp with the same noise: text, one step, whole picture. Then Flash and Base.
- [x] C4. Radiance: patches, the pixel head, picture prediction, numbered text. The 1 April file against stable-diffusion.cpp.
- [x] C5. The makers' newest Radiance file (safetensors, numbered text). It runs, whole and as our compressed copy. Its numbered words have no independent check: the reference does not know them.
- [x] C6. Command line, server, settings list, guides, samples. The server drew a 256x256 picture with Flash on 2026-12-26 (`POST /v1/images/generations`, 200, 56.5 s with loading the picture model).
- [x] C7. Duplicate code out; time and peak memory; processor against graphics chip. Figures: [the model's page](../models/chroma.md#time-and-memory).
- [ ] C8. The owner looks at the pictures; then STATUS, the approved list and Bullshark.

## Results

Q4_K_M on a Ryzen 7 5700G and its integrated graphics, 2026-12-26. "Difference" is the length of the difference divided by the length of the reference.

| Check | Against | Difference |
|---|---|---|
| T5's rows, after the first attention, the first block and the end | transformers 5.7.0 in 32 bits (the makers' code), the same file | 0.00000 at each |
| T5's rows | stable-diffusion.cpp on the processor | 0.0006 |
| HD, velocity of one step at full noise, 128x128 | stable-diffusion.cpp on the processor | 0.007 |
| HD, latent after 2 steps, 128x128 | the same | 0.016 processor, 0.017 graphics chip |
| Flash, velocity of one step, 128x128 | the same | 0.011 graphics chip |
| Base, velocity of one step, 128x128 | the same | 0.007 graphics chip |
| Radiance (1 April), velocity of one step, 128x128 | the same | 0.004 processor and graphics chip |
| Radiance (the makers' newest, 19 GB), velocity of one step, 128x128, our numbering of the words off | the same | 0.0007 processor |
| Radiance (1 April), whole guided picture, 256x256, 4 steps | the same program on the graphics chip | 0.023 (cosine 0.9997) |
| Radiance (1 April), whole guided picture, 128x128, 28 steps, the reference's empty text (below) | the same program on the graphics chip, with its 16-bit arithmetic off | 0.060 processor, 0.062 graphics chip (cosine 0.998) |
| The same picture, our graphics chip | our processor | 0.0067 |
| Radiance (1 April), one step, 512x512, full noise and level 0.6 | the same program, 16-bit arithmetic off | 0.0008 and 0.0005 processor, 0.0009 and 0.0005 graphics chip |
| Radiance (1 April), one step, 1024x1024 | the same | 0.0033 processor, 0.0042 graphics chip |
| Radiance (newest, compressed), one step, 512x512 and 1024x1024, graphics chip | our processor | 0.0001 and 0.0001 |
| Radiance (newest), our compressed copy, one step at three levels, 128x128 | the 19 GB file, our processor | 0.008, 0.003, 0.004 |
| The same, 28 guided steps | the same | 0.22 (cosine 0.977): the same scene |
| Flash, whole picture, 256x256, 3 Heun steps | the same, with its 16-bit arithmetic off | 0.056 (cosine 0.998) |
| HD, whole guided picture, 256x256, 6 steps | the same, in 16 bits | 0.159 (cosine 0.992): the same picture to the eye |
| Radiance's levels for 4 and 28 steps | the makers' lines in PyTorch | 0.00001 |
| FLUX.1-schnell before and after all changes | itself | the same bytes, on both |

The one-step rows are tests: `ChromaRealWeightsTests` (heavy, all passed on 2026-12-26, about 170 s).

- **Empty marker tensors.** Radiance's file holds `__x0__` with a length of 0, which our GGUF reader refused as damaged. A length of 0 is now allowed for a tensor of one dimension, as ggml does; a zero in any larger shape is still refused.
- **The pixel head's weights are made on the graphics device.** 512x512, one pass, quiet PC: 3.3 s with everything on the processor, 2.75 s with the weights made on the device 256 patches at a time, **1.6 s** with 1024 at a time and no fresh buffers for every patch (three runs each; the processor alone went to 2.5 s). With half-precision weights the device's product is 0.0009 off (3E-7 with full ones), as for every block of the transformer; with this file's 8-bit ones the check above gives the processor's figure.
- **Radiance's settings matter.** The same prompt and seed gave a burnt, over-red picture with ComfyUI's schedule and negative text, and a natural one with the makers' own.
- **HD with 26 steps or the makers' 40** gives nearly the same picture (539 s against 890 s, busy PC), so 26 is the default.

- **Radiance's fisherman fades to black at the bottom**, with both files, at 512x512 and 1024x1024. It looked like a mistake of ours and is not one that these checks can find: the first picture that the April file predicts at 512x512 has
  the mean brightness 0.08, -0.10, -0.25, -0.36 by quarters from the top, in the reference and in ours. The newest file goes further (0.21 to -0.46), without a reference for its numbered words. HD and Flash do not do it.

Four traps in the reference, none of them ours:

- **On this graphics chip its T5 is 5.8% off** the makers' code, as it reckons in 16 bits there. Use `--backend te=cpu` for any comparison. This also explains the 0.998 for T5 noted for SD 3.5 on 2026-09-24.
- **Its `--flow-shift 1` is not "no shift"** for Chroma: the number is an exponent, so 1 means 2.72 times. No shift is `--flow-shift 0`.
- **In 16 bits on this graphics chip its long Radiance pictures are wrong**, with burnt contrast: after 28 guided steps at 128x128 it is 0.38 from its own 32-bit run, where ours is 0.06. Set `GGML_VK_DISABLE_F16=1` for any whole
  picture. At 256x256 its 16-bit picture was 0.51 from ours, which first looked like our mistake.
- **It reads an empty negative text as a space** (tokens 3 and 1). The makers' tokenizer gives only the end mark (1), and so do we. One guided step is 0.053 apart for that reason alone, and 0.017 with the same tokens.
