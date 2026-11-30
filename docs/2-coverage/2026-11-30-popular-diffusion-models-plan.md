# Popular diffusion models: coverage plan (2026-11-30)

**Status: plan, nothing started.** Owner request: cover the popular diffusion models that we do not cover yet, and decide which of them we should cover. Rule 14 applies throughout: a family stays out of STATUS.md, the README and the catalogs until a real checkpoint is verified (CLAUDE.md rules 8, 10, 12, 13 and 14).

## 1. Scope

The popularity list (downloads last month, as given by the owner) maps to these repositories. The list counts ComfyUI repackages, so the canonical repository is the one the plan works against.

| Owner list entry | Downloads | Repackage (list count) | Canonical repo (checked 2026-11-30) | Covered now |
|---|---|---|---|---|
| Qwen-Image-2.1 | 8.8 M | `Comfy-Org/Qwen-Image-2.1` | `Qwen/Qwen-Image-2.1` | No (we have original Qwen-Image, Q3_K_S) |
| MiniMax-H3-Image | 5.24 M | `Comfy-Org/MiniMax-H3-Image` | `MiniMaxAI/MiniMax-H3-Image` | No (foundation code only, unverified) |
| Krea-2 | 4.76 M | `Comfy-Org/Krea-2` | `krea/Krea-2-Raw`, `krea/Krea-2-Turbo` | No (no code) |
| Stable Diffusion XL | 4.72 M | not checked | not checked | Partly (SDXL code exists; STATUS lists only SDXL-Turbo) |
| Qwen-Image-2.1-Turbo-GGUF / Qwen-Image-2.1-GGUF | 2.18 M / 1.41 M | not checked | not checked | No (same family as Qwen-Image-2.1) |
| FLUX.2 Klein 4B | 1.63 M | `Comfy-Org/Flux-2-Klein-4B` | `black-forest-labs/FLUX.2-klein-4B` | Partly (FLUX.2 code claims Klein; no Klein row) |
| FLUX.1 Dev | 1.55 M | not checked | not checked | Partly (schnell verified; dev runs on Vulkan and CPU 2026-11-30 after a detection fix; 20 steps sharp, 4 steps soft; not pixel-matched) |
| P-Image-OSS | 1.48 M | `PrunaAI/P-Image-OSS-Comfy` | `PrunaAI/P-Image-OSS` | No |
| RealVisXL 5.0 | 1.45 M | `SG161222/RealVisXL_V5.0` | `SG161222/RealVisXL_V5.0` | Probably (SDXL UNet layout; not verified) |

## 2. Facts checked (primary sources)

Architecture numbers come from each repository's `config.json` (vendor source). Sizes come from the Hugging Face tree listing. Items marked **secondary** came from search summaries and are not yet confirmed.

**Qwen-Image-2.1** (`Qwen/Qwen-Image-2.1`, not gated):
- `transformer/config.json`: `QwenImage21Transformer2DModel`, 32 layers, 32 heads, head dim 128, in_channels 64, patch 1.
- `text_encoder/config.json`: `Qwen3VLForConditionalGeneration` (`qwen3_vl`).
- Files: transformer 13.6 GB (2 shards), text encoder 16.7 GB (4 shards), VAE 1.29 GB. Repo total 30.9 GB.
- Our `QwenImageModel` is fixed at 24 heads and head dim 128 (`src/OpenTail.Stingray.Diffusion/QwenImage/QwenImageModel.cs`), so the block structure and head count are new work.
- **Secondary:** single-stream DiT (block-causal attention); VAE 64-channel. To confirm from the transformer's key names.

**FLUX.2 Klein 4B** (`black-forest-labs/FLUX.2-klein-4B`, not gated):
- Transformer: `Flux2Transformer2DModel`, 5 double-stream and 20 single-stream layers, 24 heads, head dim 128 (hidden 3072), in_channels 128, joint_attention_dim 7680.
- Text encoder: `Qwen3ForCausalLM`, 36 layers, hidden 2560.
- Files: transformer 7.4 GB (a second copy `flux-2-klein-4b.safetensors` is also 7.4 GB), text encoder 7.7 GB, VAE 0.16 GB. Needed set about 15.3 GB.
- Our `Flux2Params` (`src/OpenTail.Stingray.Diffusion/Flux2/Flux2Params.cs`) defaults to the dev model: hidden 6144, 48 heads, 8 double, 48 single, context 15360. These are init properties, so Klein is mainly a parameter set plus a different text encoder.
- joint_attention_dim 7680 = 3 × 2560, which matches the "3-layer tap of a Qwen3 hidden state" that **secondary** sources describe. Our dev path uses a Mistral encoder (`Flux2MistralHiddenTapsTests`), so the Qwen3 tap path is new.

**RealVisXL 5.0** (`SG161222/RealVisXL_V5.0`, not gated):
- `unet/config.json`: `UNet2DConditionModel`, block_out_channels [320, 640, 1280], cross_attention_dim 2048, attention_head_dim [5, 10, 20]. This is the SDXL UNet layout.
- Files: single fp16 checkpoint 6.6 GB; diffusers folder fp16 parts about 6.9 GB in total.

**Krea-2** (`krea/Krea-2-Raw`):
- **Gated:** the config and weight files return HTTP 401, so the licence has to be accepted on Hugging Face and a token supplied. This is an owner action.
- Search summaries give: 12 B DiT, diffusion transformer, Krea 2 Community License, Raw is the base model (not for inference), Turbo is distilled to 8 steps at CFG 0. Text encoder per a third-party ComfyUI note: Qwen3-VL 4B. **Secondary, unconfirmed.**
- Files (the tree listing is readable; the file contents return 401): transformer 25 GB (3 shards), text encoder 8.5 GB, VAE 0.48 GB. A 25 GB single-file copy `raw.safetensors` is also listed. Repo total 57.8 GB.

**MiniMax-H3-Image** (`MiniMaxAI/MiniMax-H3-Image`):
- `transformer/config.json`: `MiniMaxH3DiTModel`, 50 layers, 56 heads, hidden 5376, patch [1, 2, 2].
- **Resolved from the safetensors headers (2026-11-30):** `q_norm`/`k_norm` are 128 long, `qkv_proj` is 21504×5376 (three projections of 7168 = 56 heads × 128), and `out_proj` is 5376×7168. So the model has 56 heads of head dimension 128 and hidden size 5376. The attention inner width is 7168, and the config's `attention_head_dim` 128 is correct.
- Files: 190 GB in total. Two full copies of the 12-shard transformer exist (`transformer/` and `transformer_diffusers/`, about 5.5 GB per shard, about 66 GB per copy). The official card gives the DiT as 68.65 GB in BF16.
- The repo's `MiniMaxH3/` folder holds a foundation only (AdaLN, dual schedulers, VAE decoders, synthetic tests). `docs/2-coverage/2026-10-03-minimax-h3-port-plan.md` says it is not a complete pipeline, and `docs/1-correctness/2026-10-03-unverified-port-claims.md` lists it as unverified.
- **Secondary:** the image variant is the H3 DiT without the audio branch, and uses the H3 text encoder.

**P-Image-OSS** (`PrunaAI/P-Image-OSS`):
- Files: transformer 7 shards (about 65 GB), text encoder 2 shards (about 9.5 GB), a separate prompt upsampler 4 shards (about 19 GB), VAE 5.3 GB. Repo total 93 GB.
- **Secondary:** base model is MiniMax-H3, so it depends on the same DiT as item 5.2. Its config was not fetched in this pass.

**Quantised variants (header reads, 2026-11-30; HTTP range requests only, nothing downloaded)**
- MiniMax-H3 `Comfy-Org` pruned bf16 (38.4 GB): 578 tensors, BF16 471, F16 51, F32 6, U8 50. Embedded config. 50 blocks, the same as the original model. Pruning is not yet shown to be lossless.
- MiniMax-H3 pruned `int8_convrot` (20.0 GB): 978 tensors, I8 200, U8 250, BF16 271, F32 206, F16 51. Scheme not in our loaders today.
- MiniMax-H3 pruned `w4a8` (12.0 GB): 1378 tensors, F8_E4M3 200, I8 200, U8 250, BF16 271, F32 406, F16 51. Scheme not in our loaders today.
- P-Image-OSS `PrunaAI/P-Image-OSS-Comfy` bf16 (38.6 GB): 532 tensors, BF16 420, F32 112. Plain.
- P-Image-OSS `w4a8` (12.7 GB): 1284 tensors, F8_E4M3 168, I8 208, U8 208, BF16 212, F32 488. Scheme not in our loaders today.
- Qwen-Image-2.1 `Comfy-Org` bf16 (13.6 GB): 265 tensors, all BF16. Plain.
- Krea-2 `Comfy-Org` raw `fp8_scaled` (12.5 GB): 686 tensors, F8_E4M3 256, BF16 174, F32 256 (scales). Metadata `_quantization_metadata`. Our `Fp8Converter.cs` may cover it; to check in code.
- What this shows: plain bf16 files can be read with a standard reader. The `int8_convrot` and `w4a8` schemes need format support, or a GGUF variant. A header shows dtypes and names, not numerical correctness, so each variant still needs a parity check before use.

**Other facts**
- The Hugging Face metadata calls for the `blobs=true` option returned HTTP 401 for these public repositories, so sizes come from the tree endpoint instead.
- Downloads: one candidate's weights at a time (memory: disk constraint). The models folder is already about 57 GB.

## 3. Contracts this plan must satisfy

- **C1 (rule 14):** a new family is an unadvertised, internal port until a real checkpoint is verified. Its code sits in a `NOT admitted` block, and it has no STATUS row, README entry or catalog entry until promotion.
- **C2 (rule 8):** before fixing code that looks wrong, read the reference implementation at a recorded revision. Where `examples/stable-diffusion.cpp` is present, it is the first oracle. It is a reference, not a source of truth: it may not support every family listed here.
- **C3 (rules 12 and 13):** a real-weight test must show a real run time and a logged weight load. A silent skip is not evidence. iGPU timings are not discrete-GPU evidence.
- **C4 (rule 7):** after a family's port is complete, a measured performance pass and a DRY pass come before it is called finished.
- **C5:** each family gets its own plan section and its own dated evidence. Commits are per family. Scratch files stay out of the repository.
- **C6 (CLAUDE.md, standing):** check the model folders on every drive before saying a checkpoint is missing. Models from other drives are in `_models` folders, not only in `models/`.

## 4. Assumptions (labelled, to verify)

- **A1:** Qwen-Image-2.1 is single-stream. Verify from the transformer key names before design.
- **A2:** Klein's text path is a Qwen3-4B with a 3-layer tap. Verify against the reference's text-conditioning code.
- **A3:** Krea-2's text encoder and block structure are as the secondary sources describe. Unconfirmed until the gated config is readable.
- **A4:** the SDXL and RealVisXL VAE and text encoders are the standard SDXL ones. Check the config files before loading.
- **A5:** no quantised or FP8 variant of the big repos exists at a size we can run here. The Comfy-Org repackages may have one. **Not checked yet**, and it decides whether items 5.2 and 5.3 are possible at all.

## 5. Phases (in order, cheapest and most certain first)

### Phase 0: inventory (no downloads)

- [x] 0.1 Free space, 2026-11-30: C 6.6 GB, E 3.5 GB, F 3.1 GB, G 27.1 GB, H 20.7 GB, I 86.9 GB, J 76.5 GB, K 3.9 GB, L 11.5 GB, M 17.8 GB. Downloads go to I: or J:. The models folder is already about 57 GB.
- [x] 0.2 Comfy-Org and PrunaAI variants found and their formats read from headers (section 2). Smaller MiniMax-H3 and P-Image variants exist, but their schemes are not yet supported by our loaders. A5 is partly settled: plain bf16 is loadable, the rest needs format work or GGUF. GGUF search (0.3) found `unsloth/Qwen-Image-2.1-GGUF` and `unsloth/Qwen-Image-2.1-Turbo-GGUF`. Quality of these quantisations is not yet checked.
- [x] 0.3 Canonical SDXL base: `stabilityai/stable-diffusion-xl-base-1.0` (4.73 M downloads). FLUX.1-dev: the file tree is readable; its file contents were not tested. GGUF repositories for Qwen-Image-2.1 found (see 0.2).
- [x] 0.4 Head dimension resolved from the headers: 56 heads × 128, hidden 5376 (section 2). The full model code still has to be read before a port.
- [x] 0.5 Owner answers recorded in section 6.

### Phase 1: SDXL family (SDXL base and RealVisXL 5.0)

- [x] 1.1 Verify the SDXL base UNet, text encoders and VAE against the SDXL config files (A4). **Done 2026-11-30** for the UNet: the config (`stabilityai/stable-diffusion-xl-base-1.0`, `unet/config.json`) gives block channels 320/640/1280, layers per block 2, transformer layers [1,2,10], cross-attention dim 2048, attention head dim [5,10,20] (head dim 64 at every level), addition text_time with 256 per time id and 2816 in total, flip_sin_to_cos true. Our code: channels 320/640/1280, ContextDim 2048, HeadDim 64, AdmInChannels 2816, attention depths [0,2,10] (the config's first 1 belongs to the attention-free DownBlock2D), cos-first time embedding (flip_sin_to_cos). The text encoders and VAE were not separately re-checked against their configs; the 1024 runs match sd-cli by eye and in composition.
- [x] 1.2 Real-weight run on CPU and Vulkan, same prompt, 1024² or 512² as the reference allows, seed 42. Record time and a logged weight load. Check the image by eye. **Status 2026-11-30** (harness commit 7c0f0dcb, real weights): base Vulkan 1024² **642.0 s**, image clean; base Vulkan 512² **148.2 s** and base CPU 512² **339.3 s**; both show a fine background texture on seed 42, but the two paths give different images at 512²: a fresh Vulkan run (134.8 s) gives mean absolute pixel difference 21.0 and max channel difference 200 against the CPU image. The earlier 40.9 figure is retracted: it compared against a file that the leading-spacing experiment had overwritten (same file name, identical hash). At 1024² the pair agrees (mean 0.20, max 45). Component parity on the real weights (`SdxlUNetGpuParityTests.cs`, all asserted): UNet per call, cosine 1.000000, max 2.0e-4, also across four changing calls with alternating conditional and unconditional inputs; VAE decode, cosine 1.000000, max 3.4e-5 at 512² and 2.6e-4 at 1024²; the CLIP encoders run on the CPU in both paths; the SDXL base file stores fp16 weights, so the GPU's fp16 upload is exact (`time_embed.0.weight`: 0 of 409,600 values change). Step count at 512² seed 42: 2 steps mean 0.57 (max 7), 4 steps mean 2.87 (max 179). The best-supported reading is that fp32-level differences in the UNet are carried by the sampler over steps and grow at 512²; this is not proven, because no perturbation test has been run yet. Seeds 1 and 2 at 512² (Vulkan, 139.1 s and 134.7 s): seed 1 shows a horizontal band across the apple, seed 2 is clean apart from faint table streaks. The logged load of 0.1 s is only the memory-map (\SafetensorsLoader\); page-in and GPU upload happen inside generate, so generate times include them. A diffusers-style 'leading' timestep spacing (steps_offset 1) was tried for SDXL and reverted: it made the image much worse (dark disc, stripes), cause not isolated, not in the tree.
- [x] 1.3 Compare against `sd-cli` on the same prompt, if the reference supports the checkpoint (`examples/stable-diffusion.cpp`, commit `de298c2`). **Status 2026-11-30** (Vulkan0, same settings): 1024² seed 42 **484.0 s** (sampling 399.9 s), image clean; 512² seed 42 **114.2 s**, image clean. At 512² seeds 1 and 2 the reference also gives artifacts (a plaid background, and a 2×2 panel for seed 2), so 512² is not a clean size for this checkpoint. At 1024² Stingray Vulkan is 642.0 s against 484.0 s, about 1.33×. The reference was not compared pixel for pixel: the two noise sources differ, so only the failure classes are comparable.
- [x] 1.4 RealVisXL 5.0 fp16 checkpoint: same run, same comparison. It uses the SDXL path, so most of the work is shared. **Status 2026-11-30** (1024², seed 42, 20 steps, CFG 7.5, same prompt): Vulkan **601.0 s**, image clean (a coherent apple on a white surface, no texture); sd-cli Vulkan0 **486.2 s** (sampling 406.1 s), image clean; Stingray is about 1.24× slower. CPU run at 1024² **1522.8 s**, image clean; CPU vs Vulkan mean 0.16, max 76 (same composition). Items 1.2 to 1.4 are ticked on the 1024² evidence; the 512² question for the base model stays open and is not part of these gates.
- [x] 1.5 Add STATUS rows only after 1.2 to 1.4 pass, with dated evidence (rule 10).
- [ ] 1.6 Performance pass and DRY pass (C4). **Status 2026-11-30 (measurements only; no optimisation kept yet):** 1024x1024, Vulkan, 4 steps, warm (`SdxlPerfStageTests`, pipeline stage log): text encode 1.5 s; each denoise step about 28 s (two UNet forwards, CFG 7.5); VAE decode 37 s; total 150.5 s. **Correction 2026-11-30:** the earlier reading that half of each forward is not GPU time was a measurement artifact. The breakdown read only the last chunk's marks (the UNet forward submits three chunks). A warm forward takes 13.1 s wall; inside it, `EndBatch` (submit plus GPU wait, for the three chunks) takes 12.3 s, so the GPU is busy about 94% of the time and CPU recording is about 0.8 s. The lever is GPU kernel efficiency, not CPU overhead. Per-category shares of the GPU timeline, all chunks (`SdxlUnetTimestampBreakdownTests`, `STINGRAY_SDXL_PROFILE_BATCH=1`): self-attention 36%, feed-forward 32%, ResBlocks 23%, cross-attention 9%. Those are shares only: the timestamp segments sum to 18.0 s, more than the 12.3 s wait, so the timestamp period or its overlap is not calibrated and the absolute values are not trusted.

**GEMM check 2026-11-30** (`SdxlGemmLadderBenchmarkTests`, the UNet's production shapes, mixed FP32 activations and FP16 weights): 4096x640x5120 727.9 GFLOP/s; 4096x2560x640 838.2; 1024x1280x10240 746.1; 1024x5120x1280 979.3; attention projections 640 to 1003. The GEMMs already run at or above the isolated 611 GFLOP/s figure, so GEMM tuning is not the main lever. The least efficient part is attention: the tiled FP16 kernel runs at about 287 GFLOP/s at 4096 tokens (`docs/done/085-sdxl-attention-microbenchmark-analysis.md`), about a fifth of the forward. ResBlock 3x3 convolutions (implicit GEMM, FP16 weights, `SdxlConvLadderBenchmarkTests`): 320 channels at 128x128 648.5 GFLOP/s; 640 at 64x64 694.8; 1280 at 32x32 637.2. Also close to the GEMM rate, so they are not the main lever (their GroupNorm and SiLU passes are not included in this figure).

**Attention baseline 2026-11-30** (`SdxlAttentionBaselineBenchmarkTests`: the production `MultiHeadAttentionTiled` with FP32 Q, K, V, median of 7 after a warm-up): L1 self (4096 x 4096, 10 heads, head dim 64) 153.2 ms, 280 GFLOP/s; L1 cross (4096 x 77) 4.9 ms; L2 self (1024 x 1024, 20 heads) 21.0 ms, 255 GFLOP/s; L2 cross (1024 x 77) 2.9 ms. The UNet makes 10 L1 self calls and 60 L2 self calls per forward, so self-attention is about 2.8 s of kernel time per forward, roughly a fifth of it. Reaching 600 GFLOP/s would save about 1.4 s per forward. Next: a variant kernel with larger key tiles and the softmax spread over all threads, parity-gated, measured against this baseline. Hypothesis, not tested: the sd.cpp gap (1.33x overall) may come from FP16 activations, which would be a precision decision for the owner. Parity is kept: `Sdxl_UNet_Gpu_MatchesCpu_512` cosine 1.000000, max abs diff 1.7e-4. Reference, sd-cli Vulkan at 1024 (1.3): 484 s total, 400 s sampling. DRY pass not started: the SDXL UNet has CPU and GPU paths for the same blocks, and its `TsMark` helper is a copy of the SD 1.5 one.

### Phase 2: FLUX.1-dev (quick check, same code as verified schnell)

**Status 2026-11-30 (corrected after a detection bug was found): dev runs on Vulkan and CPU with guidance and the shift applied. The earlier dev numbers in this plan (commits 74891732 and 9d88783e) were made without either, because the dev GGUF was detected as schnell; they are superseded by the runs below.** Licence is not a blocker (owner: the project does not distribute weights). The gated `black-forest-labs/FLUX.1-dev` returns 401 without a token, so the DiT is the ungated `city96/FLUX.1-dev-gguf` `flux1-dev-Q4_K_S.gguf` (Hub commit 3c60ac659f4b1f2ab3ca8bd4488272069b36a148; 6,805,988,640 bytes; GGUF magic checked), stored in `M:\_models`. The VAE, text encoders and tokenizers are the schnell set already on F:. **The disk blocker recorded earlier is withdrawn:** M: has 17.84 GiB free, so the download leaves 11.5 GiB, above the 10 GiB margin. No checkpoint was deleted.

Findings (2026-11-30):
- **Detection bug, fixed 2026-11-30:** `FluxParams.FromMetadata` set `HasGuidanceIn` only from the `flux.guidance_embed` key, which the city96 dev GGUF does not have, so dev ran as schnell (no guidance embedding, no shift). It now also reads the `guidance_in` tensors. `FluxTimeShiftTests` covers both paths. Guidance scaling: `FluxDiT` scales guidance by 1000 in its sinusoidal embedding. BFL's `timestep_embedding` defaults to `time_factor=1000.0` (`examples/flux/src/flux/modules/layers.py:28`), so this matches.
- **Schedule bug, fixed:** dev used a fixed sigma shift of 3.0 at every resolution. BFL's `get_schedule(shift=True)` (`examples/flux/src/flux/sampling.py:289-305`) uses `exp(mu)`, with `mu` linear in the packed token count (0.5 at 256 tokens, 1.15 at 4096). At 512x512 (1024 tokens) that is 1.878; 3.0 matches only near 1024x1024 (3.158). `ImagePipeline.FluxTimeShift` now computes it this way; dev takes it only after the detection fix above. Schnell is unchanged (no shift). sd.cpp's FLUX scheduler (`examples/stable-diffusion.cpp/src/runtime/denoiser.hpp:721-775`) uses the same formula. Golden values: `FluxTimeShiftTests`, computed with CPython from BFL's formulas.

Real-weight runs (512x512, 4 steps, guidance 3.5, seed 42, prompt "a red apple on a wooden table"):
- Vulkan: **121.3 s** (fixed run). The earlier 160.1 s and 183.2 s runs had no guidance and no shift; superseded.
- CPU: **158.5 s** (fixed run). Vulkan and CPU agree closely on the same noise (mean difference 0.69, max 6.3, no pixel off by more than 10). CPU, 20 steps, with the sd.cpp noise and the BFL shift: 639.2 s.
- Reference, `sd-cli` CPU (`--diffusion-model`, `--vae`, `--clip_l`, `--t5xxl`, `--sampling-method euler --scheduler flux --cfg-scale 1.0 --guidance 3.5 -s 42`): sampling 203 s. Its apple is sharper and more detailed. Ours is softer, with a faint red halo around the apple. **Not pixel-matched.** With the fix, same noise (sd-cli `--rng cpu`): at 4 steps ours stays softer (sharpness 1.60 against sd-cli's 1.90; open, not explained); at 20 steps ours is sharp and close (5.36 against 6.51).
- Schnell regression on the shared path (`FluxRealWeightsTests.GenerateApple_4Steps_Flux_Vulkan`): passes, 137.9 s cold, 118.1 s warm (fixed run; schnell is unaffected by the detection change).

Checklist:
- [x] 2.1 Guidance path checked against BFL, and dev detection fixed 2026-11-30 (the earlier check did not catch that dev ran as schnell). Shift and detection covered by `FluxTimeShiftTests` (7 of 7 pass without weights). Reference: BFL `examples/flux` and sd.cpp `denoiser.hpp`, both local checkouts under `examples/` (git-ignored; their revisions are not recorded here).
- [x] 2.2 Real-weight run on Vulkan and CPU, with a visual check (above). `sd-cli` was run with the same prompt, size, steps and seed; the result is the same subject, but the images are not pixel-matched.
- [x] 2.2b Done 2026-11-30. The noise is matched: `TorchCpuMt19937` (test-only) ports sd.cpp's `rng_mt19937.hpp` `randn`, and the reference is `sd-cli --rng cpu`. The noise enters through `STINGRAY_FLUX_INJECT_NOISE_PATH` (no-op unless set). Results, 512x512, seed 42, guidance 3.5, CPU, same noise: at **4 steps** the image is still soft with a halo, so the noise was not the cause. At **20 steps** (the regime the `Generate` doc gives for dev) ours is a sharp, coherent apple with the same composition as sd-cli's. Timings on this machine: ours 645.3 s for the whole generate; sd-cli 1,052.4 s (sampling 1,020.9 s). Not pixel-matched. **Superseded:** these 2.2b images were made before the detection fix, so dev ran without guidance and shift. See the fixed numbers under Real-weight runs above.
- [x] 2.4 Decided 2026-11-30: keep BFL's packed-token count (1024 tokens, shift 1.878). The sigma-shift sequence length differs between references. BFL and diffusers use the packed token count (1024 at 512x512, shift 1.878), which this code follows. sd.cpp's `get_image_seq_len` uses the latent pixel count (64 x 64 = 4096 at 512x512, shift exp(1.15) = 3.158; `examples/stable-diffusion.cpp/src/stable-diffusion.cpp:2989`, FLUX VAE scale factor 8 from `vae.hpp:73`). Measured after the detection fix (512x512, 20 steps, CPU, same sd.cpp noise): BFL 639.2 s, sd.cpp convention 638.5 s. The two images differ by a mean of 8.8 (26% of pixels by more than 10). Sharpness is the same (5.36 against 5.42). The BFL image is slightly closer to sd-cli (mean difference 16.9 against 18.8). By eye the sd.cpp version is closer in tone (darker background, glossy highlight), but neither is clearly better, so the tie goes to BFL: it is the model authors' sampler, and diffusers follows it too. The override `STINGRAY_FLUX_SCHEDULE_SEQ_LEN` stays as a diagnostic.
- [x] 2.3 FLUX.1 STATUS row updated 2026-11-30 with the dev line and its open caveat. The row colour is unchanged, because the schnell evidence it rests on is unchanged.

### Phase 3: FLUX.2 Klein 4B

- [ ] 3.1 Set `Flux2Params` for Klein (hidden 3072, 24 heads, 5 double, 20 single, context 7680) and check the 4-dimensional context RoPE axes against the reference. **Status 2026-11-30:** `Flux2Params.Klein4B` added from the downloaded `transformer/config.json`; `Flux2KleinConformanceTests` locks it to that config and passes with no weights (2 of 2). The RoPE axes (4 x 32, sum 128) match the config. The check against the reference RoPE implementation is still open.
- [ ] 3.2 Implement the Qwen3-4B text path with the 3-layer tap (A2). Golden-check the text embeddings against the reference. **Route decided 2026-11-30:** the Klein text encoder is `Qwen3ForCausalLM` with Qwen3-4B's exact shapes (hidden 2560, 36 layers, 32 query and 8 KV heads, head dim 128, rope theta 1e6, vocab 151936). Its weights are BFL's own bf16 safetensors, so the engine's GGUF Qwen3 path is not used: a GGUF of the same shapes could differ in weights. The tap is diffusers `hidden_states[9, 18, 27]`, the outputs after 9, 18 and 27 layers, read before the final norm, which is engine tap index 8, 17 and 26. The prompt is the Qwen3 chat template with `enable_thinking=False`, at most 512 tokens (`pipeline_flux2_klein.py`). No Python reference is available, so the text embeddings are checked by a structural test and by the end-to-end image against sd-cli (3.3). **Status 2026-11-30:** the encoder is written (`Flux2KleinTextEncoder`) and its real-weight tests pass (3 of 3, 127.8 s): the template gives 19 tokens, starting at `<|im_start|>` (151644) and containing `<think>` and `</think>`; the output is 512 x 7680 with no non-finite values; and the real-token rows are identical with and without padding (max abs diff 0, max value 7306). The embeddings still have no independent golden.
- [ ] 3.3 Parity: one double block and one single block against the reference, then a full forward. Then a real-weight run. **Status 2026-11-30:** the Klein path is wired (`Flux2Pipeline.LoadKlein`: Klein DiT parameters, the Qwen3 encoder with all 512 text positions, the shared denoising loop and VAE). Real-weight smoke test, 64 x 64, 2 steps, CPU, seed 42: finite output at every step, 113.2 s generate (`Flux2KleinEndToEndTests.Klein_RealWeights_Smoke_64x64_2Steps_Cpu`). Investigation 2026-11-30 (3.3 is NOT ticked). The 512 x 512 four-step Klein run on Vulkan and on CPU gives the same object collage, not an apple (visual check fails; the two paths agree to a max channel difference of 1). The Klein text encoder is verified: its next-token prediction for 'What is the capital of France?' puts 'The' first (logit 42.3). The Klein VAE has the same tensor names and shapes as the existing FLUX.2 VAE, and the decode (batch-norm un-normalise, 2x2 unshuffle) matches the reference index by index. sd-cli's Klein reference at 512 x 512, four steps, seed 42, with the Q8 Qwen3-4B GGUF as its encoder, gives a coherent apple. The fault is therefore in our Klein-specific path after the encoder and is not yet isolated. FLUX.2 dev is separate and is fixed: its Vulkan prefill dropped the text taps (commit 4e86ddf5); the four-step dev image is now an apple, matching sd-cli. The step log (STINGRAY_FLUX2_STEP_LOG=1) and the reference-free controls (timestep sensitivity, stale state, two-step velocity cosine) are in Flux2SdCppParityTests. Block-level parity has no Python reference here. **Resolved 2026-11-30:** the Klein fault was an aliasing bug in our encoder. Its taps stored references to the residual buffer that the in-place layer update keeps changing, so all three taps held the final layer's values, and the DiT received the same final-layer features three times. Fixed (each tap is copied at capture). Verified on real weights: the taps match the GGUF Qwen3-4B forward on the same tokens (cosine 0.999994 on all three); the 512 x 512, four-step Vulkan image is a coherent apple (130.3 s; sd.cpp's Klein at the same size: 109 s); the 256 x 256, four-step CPU image with sd.cpp's golden noise matches sd.cpp's (mean absolute channel difference 2.8). Item 3.3 stays unticked only for block-level parity, which has no Klein golden.
- [x] 3.4 Download the Klein set (about 15.3 GB) one component at a time, checking free space first (0.1). **Status 2026-11-30:** the DiT uses the root single-file checkpoint `flux-2-klein-4b.safetensors` (7,751,105,712 B, equal to the Hub size; header 16,552 B; 149 BF16 tensors with the BFL names that `Flux2DiT` reads; `txt_in` 3072x7680, `double_blocks.0.img_attn.qkv` 9216x3072, `single_blocks.0.linear1` 27648x3072, no `guidance_in`). The diffusers-layout transformer copy first downloaded here was removed, because its 169 names would need a remap. The text encoder (Qwen3-4B shapes, 2 BF16 shards, 7.5 GB), tokenizer and scheduler config are in `text_encoder/` and `tokenizer/`, each checked by size.
- [ ] 3.5 STATUS row only after 3.3 and a visual check. Performance pass and DRY pass (C4).

### Phase 4: Qwen-Image-2.1 (and its GGUF variants)

- [x] 4.1 Confirm A1 from the transformer's key names (single-stream or dual-stream, 32 layers, 32 heads). **Done 2026-11-30:** the GGUF (unsloth Q5_K_S, 265 tensors, no metadata keys) has 32 `transformer_blocks`, each with exactly 8 tensors: `attn.to_q/to_k/to_v/to_out.0`, `attn.norm_q/norm_k` and a gated FFN `img_mlp.gate_up` [4096, 24576] and `img_mlp.out` [12288, 4096]. **Correction 2026-11-30:** an earlier version of this item said 'dual-stream'. That was wrong: there are no text-stream block weights, so text and image tokens share one set of block weights (single-stream). The top level has a global `modulation.1` [4096, 16384], `img_in` [64, 4096], `txt_in` as an MLP (`in_layer` and `out_layer`, both [4096, 4096]) with `text_norm` [4096], plus `time_text_embed`, `norm_out.linear` and `proj_out`. Hidden 4096, head dim 128 (so 32 heads). The official `Qwen/Qwen-Image-2.1` `transformer/config.json` (`QwenImage21Transformer2DModel`) agrees: 32 layers, 32 heads, head dim 128, in/out 64.
- [ ] 4.2 Design note (draft 2026-11-30; the original task was: which parts of `QwenImageModel` are reusable and which are new): **Revised 2026-11-30 (supersedes the earlier draft, which assumed the dual-stream `QwenImageModel` could be reused by changing its constants; that is wrong):** 2.1 is a single-stream DiT. The original Qwen-Image block is dual-stream, with separate `img_mlp`/`txt_mlp` (GELU-style `net.0.proj`/`net.2`), so `QwenImageModel` is not the right base. The closer reuse is parts of `Flux2DiT`'s single-stream block, not the whole block: FLUX.2 fuses QKV with the MLP into one `linear1` and writes through `linear2`, while 2.1 keeps separate `to_q`/`to_k`/`to_v` and `to_out.0` and uses its own `img_mlp.gate_up`/`out` gated FFN. Reusable as they stand: the SiLU-gated FFN arithmetic, the per-head QK-norm, the `Flux2DRoPE` positions and the shared-modulation pattern. The 2.1 width (4096, 32 heads) and its tensor names need a parameter preset and a name map, then a block-level parity check. Still new: the global `modulation.1` layout, the `txt_in` MLP, the 2.1 VAE decoder (64 in, 4 out), and the text recipe. New work: the text encoder (Qwen3-VL 8B text tower: 36 layers, hidden 4096, 32/8 heads, intermediate 12288) and the 2.1 VAE. **Checked 2026-11-30 (header only):** the 2.1 VAE (`vae/diffusion_pytorch_model.safetensors`, 238 tensors) is NOT the Qwen-Image VAE already on disk (`F:\_models\qwen_image_vae.safetensors`, 194 tensors): its decoder takes 64 input channels (`decoder.conv_in` 1152 x 64 x 3 x 3) and writes 4 output channels (`decoder.conv_out` 4), which fits the README's RGBA example. So the 2.1 VAE is a new decoder to write and verify, not a reuse. The text side is partly known: `processor/chat_template.jinja` (5,292 bytes) is a Qwen3 template; the text encoder is the Qwen3-VL text tower (BF16 safetensors in 4 shards, 16 GB, too big for the free space). A Q8_0 GGUF of the same model is on the Hub (`Qwen/Qwen3VL-8B-Instruct-Q8_0.gguf`, 8.11 GB), which fits on G: with the 10 GB margin. Still unknown and needed before 4.3 can be golden-checked: which hidden state the transformer reads and whether the template is used with a system prompt, because the 2.1 pipeline source is not in diffusers `main`. Default sampling per the README: 40 steps at 2048 x 2048; the first real run here will be 512 x 512.
- [ ] 4.3 Text encoder: Qwen3-VL 8B. **Progress 2026-11-30:** the Q8_0 GGUF (`Qwen/Qwen3-VL-8B-Instruct-GGUF`, 8.71 GB, size and magic verified) is on G:; the engine's `qwen3vl` text path passes a next-token check on it (top tokens `The` 20.41 and `Paris` 16.00, test `Qwen3VlTextTowerTests`). **Recipe, assumed not verified:** the original Qwen-Image pipeline (`pipeline_qwenimage.py` in diffusers main) uses a system prompt that describes the image, drops the first 34 template tokens and takes the last hidden state. 2.1's chat template (`processor/chat_template.jinja`) is a Qwen3 template with no default system prompt, so 2.1 may differ; this must be checked before golden-checking the embeddings. Qwen3-VL's text config has RoPE base 5e6 (not 1e6). Check how much of the existing Qwen3-VL vision and Qwen3 text code can be reused (STATUS has Qwen3-VL rows). Golden-check the embeddings.
- [ ] 4.4 **Blocked 2026-11-30 on a reference:** no Qwen-Image-2.1 reference exists on this machine. The local stable-diffusion.cpp has the original Qwen-Image and Qwen-Image-Layered only (`VERSION_QWEN_IMAGE`, `VERSION_QWEN_IMAGE_LAYERED`), and the 2.1 pipeline is not in diffusers main. Per-block parity needs an independent reference, so it cannot start; a new reference must be found or built from a published revision first. Parity per block against the reference, then a full forward, then a real-weight run. Download about 31 GB as bf16, or the GGUF variant if 0.2 shows one that fits, one component at a time.
- [ ] 4.5 STATUS row only after 4.4. Performance pass and DRY pass (C4).

### Phase 5: Krea-2 (blocked on access)

**Checked 2026-11-30 (Hub listings, nothing downloaded).** The token is not needed for the Comfy-Org repack: `Comfy-Org/Krea-2` is not gated (bf16 24.5 GB; mxfp8 12.6 GB; int8_convrot 12.6 GB). There is also a third-party GGUF set, `realrebelai/KREA-2_GGUFs` (Q8_0 12.8 GB, Q6_K 9.9 GB), which is not the canonical repo and would need a source check before use. Still blocked, for two reasons: the engine has no Krea-2 code, and the smallest useful file (12.6 GB) does not fit any drive with the 10 GB margin (about 12 GB free on each of G:, H:, I: and J:).

- [ ] 5.1 **Blocked:** the repository is gated (HTTP 401). Owner: accept the licence on Hugging Face and provide access (decision D2).
- [ ] 5.2 Once readable: confirm the transformer and text encoder configs (A3), then the same parity-and-run ladder as Phase 4.
- [ ] 5.3 Krea-2 Turbo (8 steps, CFG 0) is a separate configuration of the same model. Verify it after Raw.

### Phase 6: MiniMax-H3-Image and P-Image-OSS (blocked on size)

**Checked 2026-11-30 (Hub listings, nothing downloaded).** Owner decision D1 asks for a smaller variant if one exists. Found: `PrunaAI/P-Image-OSS-Comfy` (not gated) has bf16 37.7 GB and an int8_convrot repack of 19.8 GB, and the int8_convrot scheme is not supported by our loaders. `H3-Tiny/MiniMax-H3-Tiny-ComfyUI` (not gated) is still 26 to 32 GB per bf16 checkpoint, which is about 17B parameters, so 'tiny' is not small enough for the drives. `PrunaAI/P-Q-Image-2.1` (1.9 GB) is a few-step adapter for Qwen-Image-2.1, not a base model. So neither item has a variant we can run now: each needs model code, and the smaller files need disk or a quantisation scheme we do not load.

- [ ] 6.1 **Blocked:** a full BF16 DiT is about 66 GB, larger than this machine's RAM (48 GB) and the free disk. Owner decision needed (D1). Without a smaller variant (0.2), this phase cannot run here.
- [ ] 6.2 If a variant is accepted: finish the foundation against the full code (0.4), then the golden ladder from `docs/2-coverage/2026-10-03-minimax-h3-port-plan.md`.
- [ ] 6.3 P-Image-OSS depends on the H3 DiT (see its entry in section 2). It also needs a 19 GB prompt upsampler of unknown family. It starts only after 6.2.

### Phase 7: wrap-up

- [ ] 7.1 STATUS, README and catalog rows updated only for verified families (C1, rule 10).
- [ ] 7.2 League rows for each family with dated timings and same-prompt reference timings (rules 11 and 12).
- [ ] 7.3 Any blocked family recorded with the blocker and the next step, not silently dropped.

## 6. Owner decisions needed

- **D1 (MiniMax-H3-Image and P-Image-OSS):** the full DiT (about 66 GB) does not fit this machine. Options: (a) use a smaller Comfy-Org variant if 0.2 finds one; (b) skip these two for now; (c) add hardware. Recommendation: (a) first, then (b).
  - **Answer 2026-11-30: (a).** Use a smaller variant. The variants exist (section 2), but their schemes are not yet supported, so the next step is a format decision, not a download.
- **D2 (Krea-2):** accept the Krea 2 licence on Hugging Face and provide access (token). Without this, Phase 5 cannot start.
  - **Answer 2026-11-30:** licence accepted. Anonymous requests still return 401, so a Hugging Face token is needed. No token is configured on this PC yet. Pending.
- **D3 (Qwen-Image-2.1 size):** 31 GB as bf16, or a GGUF variant. Recommendation: GGUF if 0.2 finds one at acceptable quality, otherwise bf16 one component at a time.
  - **Answer 2026-11-30: GGUF if good enough.** Candidates: `unsloth/Qwen-Image-2.1-GGUF` and `unsloth/Qwen-Image-2.1-Turbo-GGUF`. Quality check pending (quant levels and a parity comparison).

## 7. Recommended order

1. Phase 0 (inventory, no downloads).
2. Phase 1 (SDXL family: cheapest, shared code, covers two list entries).
3. Phase 2 (FLUX.1-dev: quick check).
4. Phase 3 (FLUX.2 Klein 4B: close to existing code).
5. Phase 4 (Qwen-Image-2.1: largest download count, new block structure).
6. Phase 5 and Phase 6 when the owner decisions are made.

Priority reason: Qwen-Image-2.1 has the largest count on the list, but Phases 1 to 3 cover four list entries with code we already have, so they go first.

## 8. Done when

Each family has a STATUS row only after a real-weight run with a logged weight load, a visual check, and a same-prompt reference comparison where the reference supports the checkpoint. A blocked family has its blocker written here with the owner decision it needs.
