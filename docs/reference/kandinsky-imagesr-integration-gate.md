# Kandinsky ImageSR 2.0 Flash integration gate

Reviewed 2026-12-27 against the official Kandinsky Lab model cards and source. This is a technical admission gate, not a runnable Stingray model route. No weights were downloaded or executed for this review.

## Candidate and license

Use **Kandinsky ImageSR 2.0 Flash, GGUF Q8_0** as the first target. The official GGUF repository publishes a 2.2 GB transformer file. It is MIT-licensed. It is a 2B, one-step, prompt-free image enhancer and upscaler with ×1, ×2 and ×4 modes. It can synthesize fine texture and lettering, so results need to be checked at intended display size.

The GGUF repository contains the transformer file only. Its official loader pairs that file with the matching Flash BF16 model bundle for transformer configuration and VAE files. Do not combine Flash transformer weights with the original 4B configuration. The model card identifies the bundled FLUX.1-schnell VAE as Apache-2.0. Keep the MIT and Apache notices with redistributed files after exact repository terms have been checked.

Sources

- [Official Flash GGUF model card](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF)
- [Official Flash BF16 model card](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash)
- [Kandinsky Lab ImageSR source](https://github.com/kandinskylab/kandinsky-image-sr)

## Hardware assessment

The 2.2 GB Q8 transformer is small enough for this 64 GB system-memory machine. The matching VAE, temporary activations, image tiling buffers, and runtime are additional. A file-size check alone does not establish a useful latency or GPU fit. The official fast 2D neighborhood kernel is NATTEN for CUDA. The official non-NATTEN fallback is a tiled PyTorch SDPA implementation, and the documentation does not provide AMD/Vulkan timings. Stingray would need its own 2D local-attention implementation before its Vulkan backend can accelerate the transformer. A CPU route looks technically possible, with speed still unknown.

The official H100 numbers are not a host estimate. The Flash BF16 card reports 0.204 s for 256²→1024² and 4.58 s for 1024²→4096² with the FLUX VAE, excluding loading and PNG export. The model's own documentation warns that these are warmed H100 runs. Use them only as an upstream reference.

## Exact Stingray work required

The pinned source reviewed in `C:\Git-Public\example\reference-kandinsky-image-sr` implements the following model-specific behavior.

1. **GGUF admission and tensor mapping.** Recognize architecture `kandinsky-imagesr`, parse its serialized transformer config, verify that config against the matching Flash bundle, and load Q8 linear tensors while keeping non-linear tensors in the bundle's specified precision. The upstream GGUF quantization code validates exact tensor names and quantized matrix shapes. Stingray's generic GGUF loader does not yet admit this image architecture.
2. **Kandinsky-5 Flash transformer.** Port the baked visual modulation, 2D RoPE, Q/K RMSNorm, adaptive shift/scale/gates, Flash-specific packed QKV, per-block attention-head and feed-forward widths, and bridge residual injected before block 35. Flash has 47 blocks with hidden width 2560. The existing Stingray image transformers do not implement this layout.
3. **Exact 2D neighborhood attention.** Implement non-causal 31×31 spatial neighborhoods with the upstream edge-shift convention. Keep the CPU path memory bounded by processing 16×16 query tiles and their masked key windows, as the official fallback does. Add a separate Vulkan kernel only after CPU parity is established. Existing global or temporal attention helpers are not equivalent.
4. **Input/VAE/output path.** Implement RGB normalization, bicubic ×1/×2/×4 preparation, replicate padding to the minimum size and patch grid, FLUX AutoencoderKL encode, overlapped tile placement, boundary-aware Hann blending, one-step latent update, overlapped decode, and the five-level undecimated binomial wavelet correction. The generic `VaeEncoder` and `VaeDecoder` may cover the FLUX VAE blocks, but the ImageSR tiling and blend policy needs separate validation.
5. **Independent parity before a sample.** Compare preprocessing and encoding, one complete transformer block, the bridge boundary, the final latent, VAE decode, and wavelet correction against the pinned official implementation. Synthetic tests can validate tensor layout and window masking, but real-weight parity is required before admitting the model.

The reference source implements Python/PyTorch behavior in `src/kandinsky_image_sr/fast.py`, `pipeline.py`, `baked_transformer.py`, and `quantization.py`. The reviewed checkout is commit `f8119222e190be41486adda7c5153751c198ff39` under `C:\Git-Public\example\reference-kandinsky-image-sr`. It is not copied into Stingray and is not a runtime dependency.

## Admission comparison

After parity closes, use the same three approved source images for SeedVR2, Kandinsky ×2 and ×4, and Real-ESRGAN. Record input/output dimensions, mode/creativity, total time including load, peak system and graphics memory, and output hashes. Compare edge/detail retention, skin and hair texture, text readability, color shifts, halos, and invented detail. Keep the default creativity at the official level 4 until the owner reviews the bake-off. A fast result with a changed face or lettering should not be scored as a win.

## Gate status

- Checkpoint candidate: **selected and downloaded** — Flash Q8_0, 2.2 GB transformer, MIT. The transformer SHA-256 is `44cc74a132d8f06a570b2ec6954d8542772bf0b54e9314bf576a871991af80b9`. Matching Flash configs, 168 MB FLUX VAE, and repository license file are also downloaded under `F:/_models/diffusion/kandinsky-imagesr-flash-q8_0/bundle`.
- PC memory fit: **plausible by checkpoint size**; full working-set and latency are unmeasured.
- CPU/Vulkan Stingray support: **not implemented**.
- Native milestones: **partially implemented and verified** — internal C# window/index/mask helpers for exact 31×31 shifted neighborhoods and bounded 16×16 query tiles, Flash config and 479-entry GGUF inventory validation, a single-block-at-a-time reader that expands Q8_0/F16/F32 tensors to F32, a 47-block F32 transformer assembly, and standalone VAE grid/blend/wavelet correction helpers. 30 focused Kandinsky tests pass. The opt-in real-file test loads only one transformer block from the downloaded GGUF. The F32 assembly consumes already patch-embedded tokens and has no integrated loader or image encoder. The VAE helpers do not yet encode/decode with the FLUX VAE. These slices do not constitute a runnable model route.
- Input projection: **verified** — the GGUF reader can load the Flash input weight and bias, and the native patch embedding projects channel-last latent patches in upstream order. Three focused tests passed, including an opt-in read and projection of the real input tensor on synthetic latents. This helper is not yet wired into a complete image pipeline.
- Streaming assembly: **verified at component level** — the reader loads shared time, bridge, and output tensors and supplies each visual block and its tables on demand. The transformer applies the upstream SiLU before output modulation. Synthetic tests compare eager and streaming execution and verify layer order and repeat loading. An opt-in real-file check constructs the shared state without running the transformer. Full image inference remains unrun.
- FLUX VAE component: **verified on real weights** — Stingray's existing CPU `VaeEncoder`/`VaeDecoder` round-tripped a synthetic 64×64 RGB input through the bundled 16-channel VAE with the Kandinsky scaling factor `0.3611` and zero latent shift. Latent and decoded values were finite and output range/shape were valid. This does not verify tiled encode/decode or the Kandinsky transformer-to-VAE connection.
- Official runtime dependency: **not accepted as a product workaround**. The target is native Stingray support.
- License: upstream model card states MIT for ImageSR and Apache-2.0 for the bundled FLUX VAE. Preserve notices and verify exact files before a paid offering.
- Next code milestone: add Kandinsky's tiled encode/decode orchestration around the verified VAE and streaming transformer, then compare intermediate tensors against the pinned upstream implementation. Add a public Stingray enhancement route only after numerical parity and memory behavior are established. No full ImageSR inference has run, and no quality or end-to-end timing result is claimed.
