# Popular diffusion models: coverage plan (2026-11-30)

> Finished items moved to [../done/2026-11-30-popular-diffusion-models-plan-completed-items-2026-12.md](../done/2026-11-30-popular-diffusion-models-plan-completed-items-2026-12.md) on 2026-12-22. This file keeps the open work.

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

### Phase 1: SDXL family (SDXL base and RealVisXL 5.0)

- [ ] 1.6 Performance pass and DRY pass (C4). **Status 2026-11-30 (measurements only; no optimisation kept yet):** 1024x1024, Vulkan, 4 steps, warm (`SdxlPerfStageTests`, pipeline stage log): text encode 1.5 s; each denoise step about 28 s (two UNet forwards, CFG 7.5); VAE decode 37 s; total 150.5 s. **Correction 2026-11-30:** the earlier reading that half of each forward is not GPU time was a measurement artifact. The breakdown read only the last chunk's marks (the UNet forward submits three chunks). A warm forward takes 13.1 s wall; inside it, `EndBatch` (submit plus GPU wait, for the three chunks) takes 12.3 s, so the GPU is busy about 94% of the time and CPU recording is about 0.8 s. The lever is GPU kernel efficiency, not CPU overhead. Per-category shares of the GPU timeline, all chunks (`SdxlUnetTimestampBreakdownTests`, `STINGRAY_SDXL_PROFILE_BATCH=1`): self-attention 36%, feed-forward 32%, ResBlocks 23%, cross-attention 9%. Those are shares only: the timestamp segments sum to 18.0 s, more than the 12.3 s wait, so the timestamp period or its overlap is not calibrated and the absolute values are not trusted.

**GEMM check 2026-11-30** (`SdxlGemmLadderBenchmarkTests`, the UNet's production shapes, mixed FP32 activations and FP16 weights): 4096x640x5120 727.9 GFLOP/s; 4096x2560x640 838.2; 1024x1280x10240 746.1; 1024x5120x1280 979.3; attention projections 640 to 1003. The GEMMs already run at or above the isolated 611 GFLOP/s figure, so GEMM tuning is not the main lever. The least efficient part is attention: the tiled FP16 kernel runs at about 287 GFLOP/s at 4096 tokens (`docs/done/085-sdxl-attention-microbenchmark-analysis.md`), about a fifth of the forward. ResBlock 3x3 convolutions (implicit GEMM, FP16 weights, `SdxlConvLadderBenchmarkTests`): 320 channels at 128x128 648.5 GFLOP/s; 640 at 64x64 694.8; 1280 at 32x32 637.2. Also close to the GEMM rate, so they are not the main lever (their GroupNorm and SiLU passes are not included in this figure).

**Attention baseline 2026-11-30** (`SdxlAttentionBaselineBenchmarkTests`: the production `MultiHeadAttentionTiled` with FP32 Q, K, V, median of 7 after a warm-up): L1 self (4096 x 4096, 10 heads, head dim 64) 153.2 ms, 280 GFLOP/s; L1 cross (4096 x 77) 4.9 ms; L2 self (1024 x 1024, 20 heads) 21.0 ms, 255 GFLOP/s; L2 cross (1024 x 77) 2.9 ms. The UNet makes 10 L1 self calls and 60 L2 self calls per forward, so self-attention is about 2.8 s of kernel time per forward, roughly a fifth of it. Reaching 600 GFLOP/s would save about 1.4 s per forward. Next: a variant kernel with larger key tiles and the softmax spread over all threads, parity-gated, measured against this baseline.

**Register double-buffer variant 2026-12-01 (`STINGRAY_MHA64_VARIANT=db`): reverted, not measurably faster.** Hypothesis: the 16-key kernel stalls on the global K and V loads of every tile, so fetching the next tile into registers during the current tile's work should hide that latency. Same math and operation order as the default, so the output is bit-identical (block fingerprint equal to the default; the control shows the switch is live, since `bc32` changes that fingerprint). Kernel, `SdxlUNet1024_AttentionBaseline`, three interleaved runs per variant, median of 7 per run: L1 self default 152.96, 153.86, 152.62 ms, db 153.85, 154.06, 156.31 ms; L2 self default 21.32, 21.35, 21.59 ms, db 21.14, 20.92, 21.37 ms. Best-of-7 values match. So global latency is not the limit. Per the rule that only measured-faster changes stay, the shader and dispatch were removed and the precompiled table is back at HEAD. **Query-in-registers variant 2026-12-01 (`STINGRAY_MHA64_VARIANT=qr`): reverted, net negative.** Each thread keeps its query row (16 vec4) in registers, so the score loop stops reading it from LDS. Same math and operation order, so the block fingerprint is bit-identical to the default. Kernel, same benchmark, three interleaved runs per variant: L1 self median default 150.45, 150.61, 150.70 ms, qr 150.32, 147.75, 148.09 ms (best-of-7 about 1.7% lower on all three pairs, but the medians overlap); L1 cross (77 keys) default 4.67, 4.62, 4.60 ms, qr 4.80, 4.83, 4.85 ms, about 4% slower; L2 self about equal. End-to-end gain would be well under 1% of a forward, and the cross-attention regression offsets part of it. Reverted: the shader, dispatch and precompiled table are back at HEAD.

**64-row query tiles 2026-12-01 (`STINGRAY_MHA64_VARIANT=br64`, 256 threads, K and V loaded once per 64 rows): reverted, slower.** Bit-identical to the default (block fingerprint). Kernel, same benchmark, three interleaved pairs: L1 self median default 153.07, 152.16, 152.79 ms (mean 152.67), br64 155.43, 152.70, 154.51 ms (mean 154.21); L2 self default 21.43, 20.83, 21.34 ms, br64 21.64, 21.75, 21.53 ms (about 2% slower). **Pattern across the three structural variants (`db`, `qr`, `br64`):** halving global loads or barriers per query row, or moving the query into registers, gives no gain beyond about 2%. The remaining cost is the per-thread arithmetic in the score and value loops, which `bc32` only partly addresses (9%). The next candidate is a different inner-product structure (packed FP16 dot products or a cooperative-matrix path, if this driver supports it), which is a new design rather than a tile tweak. Not started.

**Attention variant A/B 2026-11-30** (`STINGRAY_MHA64_VARIANT=bc32`: 32-key tiles, 8 scores per thread, softmax over each row's 4 threads, 4 barriers per 32 keys): kernel, median of 7: L1 self 150.3 to 136.3 ms (-9%); L2 self 20.3 to 18.6 ms (-8%). Cross-attention over 77 keys is slower: L1 4.7 to 5.2 ms, L2 2.5 to 2.7 ms. Warm denoising step at 1024 (`SdxlPerfStageTests`, second run): default 27.25 s and 26.56 s; variant 26.14 s, with a further variant run at 26.4 to 27.2 s. Direction is consistent; the end-to-end gain is about 2 to 4%, and the samples are noisy. UNet parity with the variant: cosine 1.000000, max abs diff 1.65e-4; default path unchanged (1.66e-4). Precompiled table test: 3 of 3 with the heavy gate on. **Decision (recorded for the record, no owner approval needed since numerics are unchanged):** keep the variant opt-in, not the default. A default would need a rule by key length (cross-attention is slower), and the other head-dimension-64 models that use this kernel are not measured yet. Hypothesis, not tested: the sd.cpp gap (1.33x overall) may come from FP16 activations, which would be a precision decision for the owner. Parity is kept: `Sdxl_UNet_Gpu_MatchesCpu_512` cosine 1.000000, max abs diff 1.7e-4. Reference, sd-cli Vulkan at 1024 (1.3): 484 s total, 400 s sampling. DRY pass, first step done 2026-11-30: the `TsMark` timestamp helper, copied in the SD 1.5 and SDXL UNets, now lives once in `DiffusionOps` (build 0 warnings; `Sdxl_UNet_Gpu_MatchesCpu_512` unchanged, cosine 1.000000). Second step done 2026-11-30: the conv weight and bias cache that `ConvNative` and `ConvGpuTensor` each repeated is now `ConvGpuWeights` (parity unchanged: cosine 1.000000, max abs diff 1.66e-4). Third step done 2026-11-30: the weight and bias lookup that `Lin`, `LinGpuTensor` and `ConvGpuTensor` each repeated is now `LayerWeights` (parity unchanged, cosine 1.000000). `Lin` and `LinGpuTensor` stay separate on purpose: one returns host memory and the other device memory, and their bias adds differ. Fourth step done 2026-11-30: the GPU weight-cache pair for a norm layer (`GetGpuBias` on `.weight` and `.bias`), repeated at five call sites in `GroupNormSiluGpuTensor` and the spatial transformer, is now `NormGpuWeights` (parity unchanged, cosine 1.000000, max abs diff 1.66e-4). `ResBlock` and `ResBlockGpu` are not duplicates: the CPU `ResBlock` is the non-resident fallback that runs when there is no GPU backend, and it differs from the resident GPU path in where each intermediate lives. Fifth step done 2026-12-01: the try-resident / download / free / fall-back scaffolding that `ResBlock`, `SpatialTransformer` and `UNet Forward` each repeated (four copies in this file, the attention island excepted since it returns a GPU tensor) is now the shared `TryResidentStep`. Verification gap found first: the GPU `Forward` succeeds, so the `ResBlock()` and `SpatialTransformer()` wrappers' resident branch was not run by any test. Added `Sdxl_BlockWrappers_Gpu_MatchesCpu`, which runs both wrappers on the GPU and on the CPU body, and reads back the residency flags so a silent CPU fallback cannot pass. Measured before the refactor: ResBlock `input_blocks.1.0` relative error 1.89e-6; SpatialTransformer `input_blocks.7.1` (depth 10, 16x16) relative error 6.97e-4, cosine 1.000000. The 1e-3 relative bound was set after that first measurement, and the error is fp16 weight rounding accumulated over ten blocks, not a fault. Refactor check: the output fingerprint (exact sum and sum of abs) is bit-identical to the pre-refactor run for both blocks. Full 512 parity unchanged (cosine 1.000000, max abs 1.66e-4, mean abs 1.8e-5). Not timed: the refactor adds one delegate allocation per block call, microseconds against millisecond-scale GPU work. Still open for the SDXL DRY item: the CPU `SpatialTransformer` body and the `SpatialTransformerGpu` body implement the same math twice. That is the CPU fallback and is kept on purpose. The same try-resident scaffolding also appears in `StableDiffusion/UNet2DConditionModel.cs`, `VaeDecoder.cs` and `ControlNet/ControlNetModel.cs`; moving `TryResidentStep` into a shared place is a later step for those models, outside the SDXL scope of this item. RealVisXL 5.0 runs the same `SdxlPipeline` and UNet code, so it has no separate path to deduplicate; its 1024 runs (1.4) are the evidence for that.

### Phase 3: FLUX.2 Klein 4B

- [ ] 3.1 Set `Flux2Params` for Klein (hidden 3072, 24 heads, 5 double, 20 single, context 7680) and check the 4-dimensional context RoPE axes against the reference. **Status 2026-11-30:** `Flux2Params.Klein4B` added from the downloaded `transformer/config.json`; `Flux2KleinConformanceTests` locks it to that config and passes with no weights (2 of 2). The RoPE axes (4 x 32, sum 128) match the config. The check against the reference RoPE implementation is still open.
- [ ] 3.2 Implement the Qwen3-4B text path with the 3-layer tap (A2). Golden-check the text embeddings against the reference. **Route decided 2026-11-30:** the Klein text encoder is `Qwen3ForCausalLM` with Qwen3-4B's exact shapes (hidden 2560, 36 layers, 32 query and 8 KV heads, head dim 128, rope theta 1e6, vocab 151936). Its weights are BFL's own bf16 safetensors, so the engine's GGUF Qwen3 path is not used: a GGUF of the same shapes could differ in weights. The tap is diffusers `hidden_states[9, 18, 27]`, the outputs after 9, 18 and 27 layers, read before the final norm, which is engine tap index 8, 17 and 26. The prompt is the Qwen3 chat template with `enable_thinking=False`, at most 512 tokens (`pipeline_flux2_klein.py`). No Python reference is available, so the text embeddings are checked by a structural test and by the end-to-end image against sd-cli (3.3). **Status 2026-11-30:** the encoder is written (`Flux2KleinTextEncoder`) and its real-weight tests pass (3 of 3, 127.8 s): the template gives 19 tokens, starting at `<|im_start|>` (151644) and containing `<think>` and `</think>`; the output is 512 x 7680 with no non-finite values; and the real-token rows are identical with and without padding (max abs diff 0, max value 7306). The embeddings still have no independent golden.
- [ ] 3.3 Parity: one double block and one single block against the reference, then a full forward. Then a real-weight run. **Status 2026-11-30:** the Klein path is wired (`Flux2Pipeline.LoadKlein`: Klein DiT parameters, the Qwen3 encoder with all 512 text positions, the shared denoising loop and VAE). Real-weight smoke test, 64 x 64, 2 steps, CPU, seed 42: finite output at every step, 113.2 s generate (`Flux2KleinEndToEndTests.Klein_RealWeights_Smoke_64x64_2Steps_Cpu`). Investigation 2026-11-30 (3.3 is NOT ticked). The 512 x 512 four-step Klein run on Vulkan and on CPU gives the same object collage, not an apple (visual check fails; the two paths agree to a max channel difference of 1). The Klein text encoder is verified: its next-token prediction for 'What is the capital of France?' puts 'The' first (logit 42.3). The Klein VAE has the same tensor names and shapes as the existing FLUX.2 VAE, and the decode (batch-norm un-normalise, 2x2 unshuffle) matches the reference index by index. sd-cli's Klein reference at 512 x 512, four steps, seed 42, with the Q8 Qwen3-4B GGUF as its encoder, gives a coherent apple. The fault is therefore in our Klein-specific path after the encoder and is not yet isolated. FLUX.2 dev is separate and is fixed: its Vulkan prefill dropped the text taps (commit 4e86ddf5); the four-step dev image is now an apple, matching sd-cli. The step log (STINGRAY_FLUX2_STEP_LOG=1) and the reference-free controls (timestep sensitivity, stale state, two-step velocity cosine) are in Flux2SdCppParityTests. Block-level parity has no Python reference here. **Resolved 2026-11-30:** the Klein fault was an aliasing bug in our encoder. Its taps stored references to the residual buffer that the in-place layer update keeps changing, so all three taps held the final layer's values, and the DiT received the same final-layer features three times. Fixed (each tap is copied at capture). Verified on real weights: the taps match the GGUF Qwen3-4B forward on the same tokens (cosine 0.999994 on all three); the 512 x 512, four-step Vulkan image is a coherent apple (130.3 s; sd.cpp's Klein at the same size: 109 s); the 256 x 256, four-step CPU image with sd.cpp's golden noise matches sd.cpp's (mean absolute channel difference 2.8). Item 3.3 stays unticked only for block-level parity, which has no Klein golden.
- [ ] 3.5 STATUS row only after 3.3 and a visual check. Performance pass and DRY pass (C4).

### Phase 4: Qwen-Image-2.1 (and its GGUF variants)

- [ ] 4.2 Design note (draft 2026-11-30; the original task was: which parts of `QwenImageModel` are reusable and which are new): **Revised 2026-11-30 (supersedes the earlier draft, which assumed the dual-stream `QwenImageModel` could be reused by changing its constants; that is wrong):** 2.1 is a single-stream DiT. The original Qwen-Image block is dual-stream, with separate `img_mlp`/`txt_mlp` (GELU-style `net.0.proj`/`net.2`), so `QwenImageModel` is not the right base. The closer reuse is parts of `Flux2DiT`'s single-stream block, not the whole block: FLUX.2 fuses QKV with the MLP into one `linear1` and writes through `linear2`, while 2.1 keeps separate `to_q`/`to_k`/`to_v` and `to_out.0` and uses its own `img_mlp.gate_up`/`out` gated FFN. Reusable as they stand: the SiLU-gated FFN arithmetic, the per-head QK-norm, the `Flux2DRoPE` positions and the shared-modulation pattern. The 2.1 width (4096, 32 heads) and its tensor names need a parameter preset and a name map, then a block-level parity check. Still new: the global `modulation.1` layout, the `txt_in` MLP, the 2.1 VAE decoder (64 in, 4 out), and the text recipe. New work: the text encoder (Qwen3-VL 8B text tower: 36 layers, hidden 4096, 32/8 heads, intermediate 12288) and the 2.1 VAE. **Checked 2026-11-30 (header only):** the 2.1 VAE (`vae/diffusion_pytorch_model.safetensors`, 238 tensors) is NOT the Qwen-Image VAE already on disk (`F:\_models\qwen_image_vae.safetensors`, 194 tensors): its decoder takes 64 input channels (`decoder.conv_in` 1152 x 64 x 3 x 3) and writes 4 output channels (`decoder.conv_out` 4), which fits the README's RGBA example. So the 2.1 VAE is a new decoder to write and verify, not a reuse. The text side is partly known: `processor/chat_template.jinja` (5,292 bytes) is a Qwen3 template; the text encoder is the Qwen3-VL text tower (BF16 safetensors in 4 shards, 16 GB, too big for the free space). A Q8_0 GGUF of the same model is on the Hub (`Qwen/Qwen3VL-8B-Instruct-Q8_0.gguf`, 8.11 GB), which fits on G: with the 10 GB margin. Still unknown and needed before 4.3 can be golden-checked: which hidden state the transformer reads and whether the template is used with a system prompt, because the 2.1 pipeline source is not in diffusers `main`. Default sampling per the README: 40 steps at 2048 x 2048; the first real run here will be 512 x 512.
- [ ] 4.3 Text encoder: Qwen3-VL 8B. **Progress 2026-11-30:** the Q8_0 GGUF (`Qwen/Qwen3-VL-8B-Instruct-GGUF`, 8.71 GB, size and magic verified) is in `F:\_models\diffusion\qwen3-vl-8b-gguf` (moved from G: 2026-12-22); the engine's `qwen3vl` text path passes a next-token check on it (top tokens `The` 20.41 and `Paris` 16.00, test `Qwen3VlTextTowerTests`). **Recipe, assumed not verified:** the original Qwen-Image pipeline (`pipeline_qwenimage.py` in diffusers main) uses a system prompt that describes the image, drops the first 34 template tokens and takes the last hidden state. 2.1's chat template (`processor/chat_template.jinja`) is a Qwen3 template with no default system prompt, so 2.1 may differ; this must be checked before golden-checking the embeddings. Qwen3-VL's text config has RoPE base 5e6 (not 1e6). Check how much of the existing Qwen3-VL vision and Qwen3 text code can be reused (STATUS has Qwen3-VL rows). Golden-check the embeddings.
- [ ] 4.4 **No longer blocked (2026-12-23; owner: add it to the plan, a subagent writes the code).** Two independent references exist now: diffusers at `e4de3717`
  (`transformer_qwenimage21.py`, `autoencoder_kl_qwenimage21.py`, `pipeline_qwenimage21.py`, Apache-2.0) and stable-diffusion.cpp at `addada67`
  (`src/model/diffusion/qwen_image_2_1.hpp`, MIT). Target: **Turbo**, 8 steps, no guidance, with the noise levels its own `model_index.json` lists.
  - Settled by reading both: the text encoder's hidden states are taken after the last layer and **before** its final norm (the older Qwen-Image takes them after), the
    prompt template is new, its system part is dropped, and text tokens are modulated as at time 0, so their keys and values are computed once and reused at every step.
  - [x] 4.4.1 Transformer on the processor, in a new folder `src/OpenTail.Stingray.Diffusion/QwenImage21/`, with small tests on made-up weights.
  - [x] 4.4.2 Decoder (64 channels, 16 times smaller each way, picture with transparency). `qwen_image_2.1_vae_bf16.safetensors` goes in `F:\_models\diffusion\qwen-image-2.1-aux`.
  - [x] 4.4.3 Text conditioning, pipeline, command line.
  - [ ] 4.4.4 Real weights: stage by stage against the C++ program, then whole pictures looked at. Heavy, so done by the main session.
    **2026-12-23:** the first whole picture is good (the fisherman at 512x512, Q4_K_M, on the processor): right letters, good hands, the red boat, 3.7 GB of private memory at the peak. The stage
    comparison with numbers is still to do.
  - [ ] 4.4.5 Graphics chip route, after the half-precision change of 2026-12-23 is in.
  - [ ] 4.4.6 Editing a picture (needs the vision part of Qwen3-VL and the encoder half of the VAE).
- [ ] 4.5 STATUS row only after 4.4.4. Performance pass and DRY pass (C4). Then it joins the [picture model comparison](../4-performance/diffusion/2026-12-23-picture-model-comparison-plan.md).

### FLUX.2 Klein 9B (owner: yes, 2026-12-23)

- [ ] 9B.1 Download the Q4_K_M GGUF (5.7 GB) to `F:\_models\diffusion\flux2-klein-9b`; the prompt reader Qwen3-8B is already on `E:`. Running.
- [ ] 9B.2 The comparison's prompts in stable-diffusion.cpp as the yardstick. (It was going to decide whether to build at all; the owner asked for the build on 2026-12-23, so 9B.3 no longer waits for it.)
- [ ] 9B.3 Our code: a `Klein9B` parameter set from its config, GGUF tensor names, the Qwen3-8B prompt reader, the command line (it refuses "9b" today).

### Phase 5: Krea-2 Turbo (owner: yes, 2026-12-23)

**No longer blocked (2026-12-23).** The gated repository is not needed: a GGUF of Turbo (Q4_K_M, 7.2 GB), its prompt reader Qwen3-VL 4B (2.5 GB) and our Qwen-Image decoder are enough, and
stable-diffusion.cpp has the model (`krea2.hpp`, MIT) as a reference. From its source: 28 layers, hidden 6144, twelve taps of the prompt reader, 8 steps without guidance. Turbo came first; Raw is 5.R1 to 5.R3 below.

- [ ] 5.0.1 The comparison's prompts in stable-diffusion.cpp. Not clearly better than what we have: stop here.
- [ ] 5.0.2 Our code, stage by stage against the C++ program, then pictures looked at.

**Build plan for Turbo (2026-12-23; the owner asked for the new models to be built now).** Read from `krea2.hpp`, `llm_conditioner.cpp` and `krea2.cpp` at `addada67`:

- Prompt: Qwen3-VL 4B with its own system turn, whose first 34 tokens are dropped; the outputs after layers 2, 5, 8 ... 35 (twelve), side by side for each token, before the final norm. No padding.
- Text fusion: two small transformer blocks look across the twelve layers of one token, a 12 to 1 projection joins them, two more blocks look across the tokens, then norm, linear, GELU, linear to 6144.
- 28 equal blocks on text followed by picture tokens: RMS norm with 1 + scale, one shared time modulation plus a stored offset for each block, 48 query and 12 key/value heads, a sigmoid gate on the attention
  output, a SiLU-gated MLP of 16384. Positions on three axes (32, 48, 48), base 1000, text at zero.
- Eight Euler steps without guidance, flow shift 1.15; picture decoder: the Wan 2.1 one that Qwen-Image already uses, on 16 channels and 2x2 patches.

- [x] 5.T1 Transformer on the processor in `src/OpenTail.Stingray.Diffusion/Krea2/`, with small tests on made-up weights. Written by a subagent in its own worktree.
- [x] 5.T2 Prompt reading, pipeline, command line.
- [ ] 5.T3 Real weights: whole pictures looked at, then stages against the C++ program.
- [ ] 5.T4 Graphics chip route.
- [ ] 5.T5 The comparison page and a STATUS row.

**Checked 2026-11-30 (Hub listings, nothing downloaded).** The token is not needed for the Comfy-Org repack: `Comfy-Org/Krea-2` is not gated (bf16 24.5 GB; mxfp8 12.6 GB; int8_convrot 12.6 GB). There is also a third-party GGUF set, `realrebelai/KREA-2_GGUFs` (Q8_0 12.8 GB, Q6_K 9.9 GB), which is not the canonical repo and would need a source check before use. Still blocked, for two reasons: the engine has no Krea-2 code, and the smallest useful file (12.6 GB) does not fit any drive with the 10 GB margin (about 12 GB free on each of G:, H:, I: and J:).

**Raw (owner, 2026-12-23: admit it, for the compatibility).** 5.1 to 5.3, which waited for the gated repository, are replaced by this. Krea publishes two open checkpoints: Raw, the undistilled base, and Turbo.
Read from Krea's `sampling.py`, `inference.py`, `mmdit.py` and README, and from diffusers' `pipeline_krea2.py`, all on their main branches on 2026-12-23.

Contracts this must satisfy:

- `IDiffusionPipeline.Generate(request)`: `Steps` of 0 or less means the pipeline's own default. `Guidance` is 1 when nobody set it, so 1 there means the model's default; on the command line that is -1.
- Turbo stays exactly as it is: 6 steps, fixed shift 1.15, one pass a step, no guidance.

| | Turbo | Raw |
|---|---|---|
| Steps by default | 6 (Krea 8) | 52 |
| Flow shift | e^1.15 always | e^mu, mu on a line from 0.5 at 256 picture tokens to 1.15 at 6400 (one token is 16x16 pixels) |
| Levels | 1 down to 1/steps, evenly, shifted, then 0 | the same |
| Guidance | none | Krea's 3.5, which is **4.5 here**: Krea adds 3.5 times the difference to the prompt's velocity, every pipeline here starts from the other end |
| Without the prompt | not run | `--negative-prompt`, or an empty one, through the same template |

- The two files have the same 430 tensors; Raw's GGUF has two more, `last.up.weight` and `last.down.weight`, which neither Krea's code nor diffusers reads.
- Only the file name tells them apart: Raw when a word of it is `raw` or `base` and none is `turbo`. Until now a file named `Krea-2-Base-...` ran as Turbo.
- The device's working buffers are made anew when the number of text tokens changes, so twice a step here. Left so unless a measurement says it matters.

- [x] 5.R1 Pipeline, prompt reading, command line, small tests (2026-12-24: `Krea2FastTests` 29, all passed, none skipped). Turbo at 256x256, 2 steps, seed 42 gives the same file, byte for byte, as the build before.
- [x] 5.R2 A real picture from `Krea-2-Base-Q4_K_M.gguf` (`realrebelai/KREA-2_GGUFs`, sha256 `f52b99ec...`), looked at, with its time and peak memory. First one, 256x256 and 14 steps: 226.6 s with loading, 7.8 GB at the peak; the fisherman, his hands and the word OPEN are right. **Closed there by the owner, 2026-12-24:** Raw is admitted for the compatibility and not worth more time, so no 52-step picture and no further tests for a month or so. Not checked: any stage against a reference, a real picture with a negative prompt.
- [x] 5.R3 Model page, model list, STATUS row.

### Phase 6: MiniMax-H3-Image and P-Image-OSS (blocked on size)

**2026-12-23:** our safetensors loader now has code for int8_convrot, W4A8 and NVFP4 (tested on real rows, no model run yet): `2026-12-23-packed-safetensors-plan.md`. The smallest H3-Image file is then 12.5 GB; the model code is still missing.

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
  - **Superseded 2026-12-23:** the owner wants Krea-2 **Turbo**, which needs no token (Phase 5).
- **D4 (more models, 2026-12-23):** from a list of the most downloaded ones, the owner chose FLUX.2 Klein 9B and Krea-2 Turbo and refused Animagine XL 4.0. Z-Image-Turbo's repackage tops the list (18.5 million a month),
  so it is examined on its own in the [picture model comparison](../4-performance/diffusion/2026-12-23-picture-model-comparison-plan.md).
- **D3 (Qwen-Image-2.1 size):** 31 GB as bf16, or a GGUF variant. Recommendation: GGUF if 0.2 finds one at acceptable quality, otherwise bf16 one component at a time.
  - **Answer 2026-11-30: GGUF if good enough.** Candidates: `unsloth/Qwen-Image-2.1-GGUF` and `unsloth/Qwen-Image-2.1-Turbo-GGUF`. Quality check pending (quant levels and a parity comparison).

## Qwen-Image 3.5: waiting for its weights

The owner put it above everything else on 2027-01-01. **It cannot be run on one's own machine yet.** Qwen announced it on 2026-12-30 ([announcement](https://qwen.ai/blog?id=qwen-image-3.5)): one model for making and editing
pictures, also in many steps one after the other, faster and more exact than the one before.

Checked on 2027-01-01:

| Where | Found |
|---|---|
| Hugging Face, Qwen's own account | nothing of 3.0 or 3.5; the newest picture model is `Qwen-Image-2.1-Turbo` (2026-10-09), which runs here |
| ModelScope | 3.5 and 3.0: not there (the same question finds 2.1) |
| GitHub, `QwenLM/Qwen-Image` | no word of 3.5, no code |
| The announcement | only its title and summary could be read; they name no weights |
| Two write-ups of 2026-12-30 ([SeeAPI](https://www.seeapi.com/blogs/news/qwen-image-3-5/), [CellCog](https://cellcog.ai/blog/qwen-image-3-5/)) | no weights, only in Alibaba's cloud; nothing on its size, its parts or a licence |

- [ ] Look again: `https://huggingface.co/api/models?author=Qwen&search=Image&sort=createdAt` lists Qwen's picture models, the newest first.
- [ ] Once the weights are out: read `config.json` and the tensor names of the network, the text encoder and the picture decoder, and compare them with Qwen-Image 2.1, whose parts are here. Whether it is built like 2.1 is not known.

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
