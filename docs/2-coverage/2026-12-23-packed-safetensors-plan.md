# Safetensors packed by ComfyUI's tools: int8 convrot, W4A8, NVFP4

**State, 2026-12-23: written and tested on made-up matrices and on real rows. No model has been run from such a file yet.**

Comfy-Org publishes many picture models in these three packings. Safetensors is only the container; the numbers inside need unpacking first.

| Packing | Bits | How the weight is stored |
|---|---|---|
| `int8_tensorwise`, with `convrot` | 8 | Rotated in groups of 256 columns (a Hadamard matrix that is its own inverse), then whole numbers with one scale for each row |
| `asym_w4a8_int8` | 4 | Rotated the same way. Two codes in a byte, low half first; a code picks one of 16 levels, times a scale for each 16 weights, rounded to 8 bits, times a scale for the row |
| `nvfp4` | 4 | Not rotated. Two 4-bit floating-point numbers in a byte, high half first, times a scale for each 16 weights and one for the matrix. The block scales lie in NVIDIA's tile order (128 rows by 4 blocks) |

The tensor `module.comfy_quant` beside `module.weight` names the packing. References: comfy-kitchen (Apache-2.0) and stable-diffusion.cpp (MIT).

**Checked on real numbers** with a scratch script, three rows of two layers of `Comfy-Org/MiniMax-H3-Image`, against the bf16 file of the same model (cosine):
int8 convrot 0.99992 and 0.99996, W4A8 0.99731 and 0.99739, NVFP4 0.99540 and 0.99560. With the block scales of NVFP4 in plain order: 0.775 and 0.904.

## Contracts this must satisfy

- `SafetensorsLoader.ReadF32` gives the weight as the model needs it, `GetShape` its shape once unpacked, `GetDtype` the name of the packing. A caller that accepts only certain types refuses with that name.
- `TensorNames` leaves out the tensors that only serve to unpack a weight; `Contains` and `ReadRaw` still find them.
- Files without a `comfy_quant` tensor take the same path as before.
- `QuantizedWeightCache`: the result is that of the unpacked numbers, within the rounding of Q8_0.

## Steps

- [x] 1. `PackedMatrix` (Core): settings, unpacking, rotation; a packing we do not know is named in the error.
- [x] 2. `SafetensorsLoader` uses it, so every model that reads safetensors gets it. ComfyUI's scaled 8-bit floating point (`float8_*` with `weight_scale`) is multiplied by its scale.
- [x] 3. `QuantizedWeightCache` (processor route of the picture models) keeps such a weight as Q8_0 instead of 32-bit numbers: a quarter of the memory.
- [x] 4. `PackedSafetensorsTests` (Core, 13) and `QuantizedWeightCacheInPlaceTests` (Diffusion, 5) pass.
- [x] 5. The real rows above through our own loader: the same six cosines, to the last digit but one.
  Found on the way: `MatMulBatched` with `floatActivations` still rounded its inputs to 8 bits for Q2_K, Q3_K, Q6_K and Q8_0 weights, below 32 rows
  (Q2_K and Q3_K: 128). Only the picture models ask for it (SD 3.5, Krea-2, Qwen-Image 2.1 on the processor, and the T5, UMT5 and Klein text readers). Now exact;
  it costs about 5 ms for a matrix of 4096x4096 (one busy PC). No picture has been compared before and after.
- [x] 5a. The packing named in the file's header (`__metadata__`, `_quantization_metadata`) instead of beside each weight. Comfy-Org's NVFP4 file of Z-Image Turbo
  has only this form. Four more tests in `PackedSafetensorsTests` (17 in all).
- [ ] 6. The first real picture from a packed file: Z-Image Turbo from `Comfy-Org/z_image_turbo`, NVFP4 (4.5 GB) and int8 (6.2 GB), against its bf16 file (12.3 GB) and
  our Q4_0 (3.7 GB). The files are being downloaded.
- [ ] 7. Graphics chip: these weights go up at half precision (16 bits) today. Keeping them at 8 or 4 bits there needs a product that rotates the input; worth it only if step 6 shows a file worth using. GGUF Q4_K_M already stays small on the chip.
- [ ] 8. Chat models: `SafetensorsTensorSource` refuses these packings by name. Not planned; GGUF covers them.

MiniMax-H3-Image itself stays as it was: the model code is a foundation only, see `2026-11-30-popular-diffusion-models-plan.md`, phase 6.
