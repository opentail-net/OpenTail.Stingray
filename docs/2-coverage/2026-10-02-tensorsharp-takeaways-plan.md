# TensorSharp takeaways (2026-10-02)
> Ticked items moved to [done/2026-10-02-tensorsharp-takeaways-plan-completed-items-2026-11.md](../done/2026-10-02-tensorsharp-takeaways-plan-completed-items-2026-11.md) on 2026-11-08.

> Completed items moved to [done/2026-10-02-tensorsharp-takeaways-plan-completed-items-2026-10.md](../done/2026-10-02-tensorsharp-takeaways-plan-completed-items-2026-10.md) on 2026-10-30. This file keeps only open work.

Source: `examples/TensorSharp/TensorSharp` (BSD 3-Clause; https://github.com/zhongkaifu/TensorSharp).
Any ported code adds its file to the existing TensorSharp section of `THIRD_PARTY_NOTICES.md`.
TensorSharp's published speed numbers come from its GGML (llama.cpp) native backend, so they say
nothing about Stingray's pure-C# paths. Every item below is measured here before it is believed.

**Order (user, 2026-10-02):** 1, 2, 3, then 4.

## 1. Spin-then-park CPU worker pool (performance experiment)

- **Reference:** `TensorSharp.Models/CpuWorkerPool.cs` (~300 lines), `CpuWorkers.cs`,
  `CpuParallelBinding.cs`; its tests are `InferenceWeb.Tests/CpuWorkerPoolTests.cs`.
- **Design:**
  - Workers spin on a generation counter, so submitting a job is one interlocked write, and the
    submitting thread works too.
  - Blocks are claimed with an atomic counter.
  - Each worker spins `TS_CPU_SPIN` = 4096 times, then parks on a monitor; the park happens under
    the lock the submitter pulses, so a wakeup can't be missed.
  - Pool width is half the logical CPUs above 8.
  - Claimed: ~2.8x decode and ~15% prefill over `Parallel.For` per matmul, on a 122-core host.
- **Why it isn't a re-test of something closed:**
  - Stingray's `PersistentThreadPool` experiments (`docs/done/perf-loop-progress.md`, iteration 2,
    `DecodeMatVecDispatchPerfTests`) measured an `AutoResetEvent` OS-wait pool (a kernel wakeup on
    every call) and an unbounded pure-spin pool, on SmolLM2-1.7B shapes.
  - Bounded spin-then-park on **tiny** models was never measured. That is where the remaining decode
    gap is: SmolLM2-135M ~0.55x and Qwen2.5-0.5B ~0.75x of llama.cpp, attributed to per-call
    overhead (`2026-11-08-performance-plan.md`).
- **Expect less than claimed:** this machine has 8 cores, not 122.

### Since 2026-12-25: on by default for the steps that write words

Numbers and reasons are in the [levers plan](../4-performance/2026-12-11-qwen4-remaining-levers-plan.md), E3. `STINGRAY_CPU_POOL=spin` still puts the kernels' loops of everything on it, prompt reading too, and `off` switches it off.

### Result, 2026-10-02: shipped **opt-in** (`STINGRAY_CPU_POOL=spin`)

- **Code:**
  - The pool is `src/OpenTail.Stingray.Cpu/SpinParkWorkerPool.cs`, with `TryFor`: a busy pool
    (another thread's job in flight) makes the caller fall back to `Parallel.For` instead of
    running serialized.
  - Routing is `SimdKernels.KernelFor` / `ParallelForCapped` / `ParallelForUncapped`, used by
    every `MatVec*` kernel, decode attention (`ForwardPass.Attention`, hybrid `Attention` /
    `MtpAttnBlock`), `RowKernels`, the MoE decode sweeps (`ForwardPass.Moe`, hybrid `MoeFfnCore`)
    and Mamba2 heads.
  - Prefill/batched kernels (`MatMulBatchedF32`, `TryMatMulBatchedQ8`, `TryMatMulBatchedDualQ8`,
    the GEMM classes, `MoeBatchedExperts`, chunked GDN/attention) stay on `Parallel.For`.
  - Default (off) behaviour is unchanged: the same caps as before.
- **Tests:** `SpinParkWorkerPoolTests` (blocks run exactly once at every width, nesting,
  exceptions, concurrent submitters, park/wake, dispose, `TryFor` busy, empty ranges, bit identity
  of `MatVec`/`MatVecDual` and concurrent `MatVec` vs `Parallel.For`). ForwardPass.Fast is 771/771
  with the pool off **and** on, and running the suite with the pool on caught a real empty-range
  divide-by-zero.
- **Measurements** (interleaved off/on, Ryzen 5700G, 8 threads, generated text identical every pair):

| Variant | Finding |
|---|---|
| v1: one pool block per row pair | decode **-25..35%** (an interlocked claim per row pair) |
| v2: + attention/row kernels on the pool | still -15..30% |
| v3: coarse blocks (`STINGRAY_CPU_POOL_BLOCKS`, ~4-8 per thread) | decode +14..23% on small models; Mistral-7B tie |
| all CPU loops on the pool | decode +14..24% on every model incl. MoE, but prefill **-9..28%** (starves OpenBLAS threads, inlines nested loops) |
| **shipped: decode loops only** | see the table below |

| Model | Decode default -> spin | llama.cpp tg128 | Ratio | Prefill |
|---|---|---|---|---|
| SmolLM2-135M | 152 -> 193 t/s (+27%) | 293.8 | 0.52x -> 0.66x | neutral |
| SmolLM2-360M | 86 -> 103 t/s (+21%) | 126.4 | 0.68x -> 0.81x | neutral |
| Qwen2.5-0.5B | 69 -> 82 t/s (+19%) | 94.0 | 0.73x -> 0.87x | neutral (629-token prompt) |
| SmolLM2-1.7B | +7..20% | | | mixed |
| Mistral-7B | tie | | | tie |
| OLMoE-1B-7B (MoE) | -5% | | | **-19%** |
| LFM2-8B-A1B (MoE) | tie | | | **-18%** |
| Ornith-9B (hybrid) | -4% | | | -2% |

- **Why opt-in, not default:** a clear win for dense-model decode, but a loss for MoE prompt
  processing. MoE prefill still issues decode-style matvecs (the per-token router) between its
  batched expert loops, so the spinners compete with them. A concurrent multi-user server
  workload has also not been measured.
- **Next, if pursued:**
  - Hardware-blocked, moved to [the hardware-blocked plan](../9-external-hardware/2026-11-24-hardware-blocked-plan.md) on 2026-11-24: a measurement on a many-core host.
- **Measurement caution recorded:** mid-session this machine's memory-bound throughput dropped
  about 25% for reasons outside the code (a HEAD build showed the same drop). Only same-run
  interleaved pairs count.

## 2. Q8_K reference for the int8 alignment follow-up

- **Context:** ADR-0003's known gap plus the 2026-10-02 row check. Our per-token int8 matvec has
  1.2e-2 relative error per projection, and our int8 prefill is 0.69% further from llama.cpp PPL
  than the per-token path on SmolLM2.
- **Reference:** `TensorSharp.Models/ManagedQuantGemm*.cs` and `ManagedQuantizedOps.cs`, managed
  AVX2/AVX-512 kernels on ggml's Q8_K layout (one scale per 256, per-16 bsums). Every SIMD variant
  produces the same bits as the scalar loop.
- **Also worth copying:** `TS_CPU_QGEMM_VERIFY`, which compares a finished GEMM against the
  per-row path.
- **Use:** a second, readable implementation next to the vendored ggml for the cross-check in
  `2026-11-08-performance-plan.md` 10.2 follow-ups (Q8_KS vs Q8_K, Q3_K batched vs decode format).

### Result, 2026-10-02

The cross-check used the vendored ggml directly rather than TensorSharp's port, because it is the
primary reference. Findings are recorded in ADR-0003 "Known gap":
- both engines' kernels are exact;
- our decode Q8_KS is about 2.5x more precise than ggml's Q8_K on Q4_K;
- Q6_K is bit-identical to ggml;
- our batched Q4_K prefill uses ggml's Q8_K.

TensorSharp's managed Q8_K kernels remain a readable reference if a Q8_KS variant of the repacked
GEMM is built.

## 3. `Q1_0` and the Bonsai2 quant types

**Result, 2026-10-02 (3a):** already supported since the initial release (`DType.Q1_0/Q2_0`,
block tables, `Dequantize`, dedicated `MatVecQ1_0`/`MatVecQ2_0`). Now independently verified:
dequantization is bit-identical to ggml's `to_float` on 786k random values (`harness/ggmlx`). No
local `Q1_0` checkpoint exists, so no end-to-end or speed check.

**Result, 2026-10-03 (3b): ported, not verified.** Bonsai2 PRISM runs on the CPU hybrid-GDN pass
behind `STINGRAY_EXPERIMENTAL_PRISM=1`; without it such files are refused with a "ported but not
verified" message. Design:
- PQ2_0/PTQ1_0 are transcoded losslessly to ggml Q2_0 at load.
- The forward transform (grouped-GDN head reorder first for `ssm_out`) is applied to a copy of each
  listed projection's input; the inverse is applied on embedding rows.
- MoE, MTP-head and tied-embedding PRISM checkpoints are refused (paths the transform doesn't
  cover). CUDA and Vulkan refuse PRISM.

Tests (`BonsaiPrismTests`, 13):
- FWHT vs a dense Sylvester Hadamard matrix, both directions;
- inverse∘forward = identity at width 5120 / block 1024;
- grouped reorder vs an explicit index map;
- PTQ1_0 decode of an independent test encoder;
- transcode-to-Q2_0 bit-exact against the direct decode;
- GGUF type IDs.

Real checkpoint: coherent, correct greedy answers (see the "Ported, not verified" table).
Remaining: the publisher-reference comparison and a fast ternary kernel (0.4 t/s now).

- **Types:** GGML type 41 `Q1_0` (one F16 scale plus 128 one-bit signs per block, 1.125
  bits/weight), and the Bonsai2 publisher types `PQ2_0` (142) and `PTQ1_0` (143).
- **TensorSharp's handling:** it transcodes the Bonsai2 types losslessly to GGML `Q2_0` at load
  (`ModelBase.Bonsai.cs`, `docs/models/bonsai2.md`).
- **Bonsai2 27B** is the `qwen35` architecture Stingray already runs, so this is coverage through
  dequant/matvec kernels alone.
- **Verify:** dequantize against gguf-py / llama.cpp (once it supports the type), then a real
  Bonsai2 checkpoint if one fits on disk.

## 4. Model families: port now, prove later ("ported, not verified")

Working todo with per-family details and checklists: [ported-families-todo.md](ported-families-todo.md).

The user's policy:
- **Port** the families from their references now.
- **Prove** them when there is capacity to check real checkpoints.
- **Don't** "open the floodgates" or advertise them in the meantime.

| Family | GGUF arch | Primary reference | Secondary (TensorSharp) | Notes |
|---|---|---|---|---|
| Qwen 3.8 Flash Next | `qwen4exp` | vendored llama.cpp, if present | `Models/Qwen4Exp` | Size not yet checked |
| GLM-5.x | `glm-dsa`, `glm5next` | llama.cpp `src/models/glm-dsa.cpp` | `Models/GlmDsa` | TensorSharp: llama.cpp is not a valid reference for `glm5next` |
| DeepSeek V4 / V4.1 Flash | `deepseek4`, `deepseek41` | llama.cpp `deepseek4.cpp` | `Models/DeepSeek4` (pure-C# `DeepSeek4CpuExecutor`) | Stingray already has alpha code (plan 058); use TensorSharp's to review it. Too large for this PC **Revised 2026-10-03:** V4 smoke test uses ratio 0 only (CSA unexercised), no llama.cpp comparison; V4.1 is partial (raw-attention trunk, refuses ratios 1/2 and YaRN, no indexer, F32-only Engram) with corrected `moe_intermediate_size` 2304 and indexer heads 32. V4 (98.6 GB) can be paged from disk and checked against b10306; V4.1 (335 GB) does not fit. |
| Muse-Glimmer | `muse-glimmer` | llama.cpp `src/models/muse-glimmer.cpp` | `Models/MuseGlimmer` | |
| DiffusionGemma | - | HF reference | `Models/` (text diffusion) | No llama.cpp run of its output is recorded |
| MiniMax-H3 (video + 32 kHz stereo audio) | - | upstream | `Models/MiniMaxH3` | Diffusion project **Revised 2026-10-03:** foundation only, not a complete port: no Qwen3-VL hidden-state conditioning, no real DiT loader, no VAE encode, no conditioning modes, no upstream parity. |

### Rules for a "ported, not verified" family

1. **Not admitted:** it gets a `// <arch> — NOT admitted` comment block in
   `src/OpenTail.Stingray.Engine/ModelCompatibility.cs` (precedent: `deepseek4`, `deepseek32`),
   saying what was ported, from which reference, and what verification is missing. A user loading
   one gets the normal unsupported-architecture refusal.
2. **Not advertised:** it doesn't appear in `docs/STATUS.md`, the README, `docs/WHAT-YOU-CAN-DO.md`,
   `docs/RUNNING.md`, the model catalog, or any supported-models list.
3. **Internal record:** this file's table, one line per family (status `ported YYYY-MM-DD, not
   verified`, code location, reference used and its commit or file), plus the family's own
   detail doc if it needs one.
4. **Tests:** structural and synthetic tests are fine, but they must not be named or described as
   real-weight verification. `RealWeights` tests that no-op without a checkpoint must say so in
   their name or skip message (CLAUDE.md rule 12).
5. **Promotion to "supported"** follows the normal path: a real checkpoint, an independent
   reference (llama.cpp / `admit-arch`), timed test runs, then the admission and the STATUS row in
   the same pass.

### Ported, not verified (fill in as ported)

| Family | Ported | Code | Reference used | Missing for admission |
|---|---|---|---|---|
| Bonsai2 PRISM (`qwen35` + PQ2_0/PTQ1_0 + `prism.hadamard.*`) | 2026-10-03 | `Cpu/BonsaiQuant.cs`, `Cpu/PrismHadamard.cs`, `Engine/PrismHadamardMetadata.cs`, `HybridGdnForwardPass` (ResolveTensor transcode, FusedMatVec / BatchedProjection / GateUpDual transforms, embedding inverse); gate `STINGRAY_EXPERIMENTAL_PRISM=1` in `ModelCompatibility`; CUDA/Vulkan refuse | TensorSharp `bonsai_quant.cpp`, `BonsaiHadamardMetadata.cs`, `ggml_ops_bonsai.cpp` (BSD-3) + its model card | Publisher-reference comparison (`PrismML-Eng/llama.cpp`, branch `prism`): exact token references, PPL. Sanity so far: `Ternary-Bonsai-2-27B-PTQ1_0` (SHA-256 matches) answers "The capital of France is **Paris**." and gives a correct two-sentence Rayleigh-scattering explanation, greedy. Speed 0.4 t/s (generic Q2_0 kernel), a ternary kernel is the lever |
| Muse-Glimmer (`muse-glimmer`) | 2026-10-03 | - | - | Admitted 2026-10-03 (text, CPU only); row moved out 2026-10-31. See [muse-glimmer plan](2026-10-03-muse-glimmer-port-plan.md). |
| MiniMax-H3 (video + 32 kHz stereo audio) | 2026-10-03 | `Diffusion/MiniMaxH3/*.cs` (config, dual flow schedulers, continuous AdaLN curve table, packed sequence layout, 3D RoPE, DiT denoiser, 3D video VAE chunked decoder, audio VAE decoder, pipeline), `Tests.Diffusion/MiniMaxH3Tests.cs` (13 unit/pipeline tests passing); not advertised | upstream MiniMax-H3 HF code + TensorSharp `Models/MiniMaxH3/` | Real-checkpoint end-to-end sample generation; unadvertised in CLI/STATUS until verified **Revised 2026-10-03:** foundation only, not a complete port: no Qwen3-VL hidden-state conditioning, no real DiT loader, no VAE encode, no conditioning modes, no upstream parity. |
| MiniMax-H3-Image (draws and edits) | 2026-12-25 | - | - | Admitted 2026-12-25 for compatibility only, not on the approved list (owner); row emptied the same day. See [STATUS](../STATUS.md) and the [plan](2026-12-24-comfyui-models-plan.md). |
| MOSS-Image SFT (draws) | 2026-12-25 | `Diffusion/MossImage/*.cs`, `Diffusion/GatedBlocks/*.cs`, `HybridGdnForwardPass.ExtractHiddenStates`, `Cli/ImageCommand.MossImage.cs`; `Tests.Diffusion/MossImageTests.cs`, `MossImageRealWeightsTests.cs`; not advertised | stable-diffusion.cpp `0a45f1e`, at full precision through `tensor_type_rules` | Matches the reference on the real weights: prompt states relative L2 0.029 and 0.039 (the reference's own two backends are 0.032 and 0.045 apart), one step 0.0003 on the processor and up to 0.0010 on the chip. Missing: the 8-step add-on, a time at 1024x1024, the server, the owner's word on the pictures ([plan](2026-12-24-comfyui-models-plan.md)). |
| Ideogram 4.6 (draws) | 2026-12-25 | `Diffusion/Ideogram/*.cs`, `Diffusion/GatedBlocks/*.cs`, `Diffusion/TextEncoders/LayerStates.cs`, `Cli/ImageCommand.Ideogram.cs`; `Tests.Diffusion/IdeogramTests.cs`, `IdeogramRealWeightsTests.cs`; not advertised | stable-diffusion.cpp `0a45f1e` | Matches the reference on the real weights: prompt states relative L2 0.0046, one step 0.0017 on the processor and 0.0047 on the chip. Missing: editing, signs beside Krea-2, the server, the owner's word on the pictures ([plan](2026-12-24-comfyui-models-plan.md)). |
| SeedVR2 3B (enlarges and sharpens) | 2026-12-25 | `Diffusion/SeedVr2/*.cs`, `Diffusion/GatedBlocks/BlockSubmissions.cs`, `Diffusion/VaeGpuBlocks.cs`, `Cli/ImageCommand.SeedVr2.cs`; `Tests.Diffusion/SeedVr2Tests.cs`, `SeedVr2RealWeightsTests.cs`; not advertised | stable-diffusion.cpp `0a45f1e`; the rule for enlarging the given picture is ComfyUI's | Matches the reference on the real weights: converter relative L2 0.0035 at most, the step 0.0022 on the processor and 0.0058 on the chip. Missing: a time at 2048x2048, Real-ESRGAN beside it, the server, the owner's word on the pictures ([plan](2026-12-24-comfyui-models-plan.md)). |
| YuE2 3B (songs) | 2026-12-25 | `Diffusion/YuE2/*.cs`, `Diffusion/Songs/*.cs`, `Cli/AudioCommand.Songs.cs`; `Tests.Diffusion/YuE2Tests.cs`, `YuE2RealWeightsTests.cs`; not advertised | the same weights in transformers 5.7's Qwen3, and a converter in plain torch 2.11 | Matches the reference on the real weights: 24 words of music equal, one step of sound relative L2 below 0.00001 on the processor and 0.0016 at most on the chip, converter 0.000002. Missing: a whole song with its time, the server, the owner's word on the sound ([plan](2026-12-24-comfyui-models-plan.md)). |
| ACE-Music V1 Flash (songs) | 2026-12-25 | `Diffusion/AceMusicFlash/*.cs`, `Diffusion/Songs/*.cs`, `Diffusion/PackedAudioWeights.cs`, `Cli/AudioCommand.Songs.cs`; `Tests.Diffusion/AceMusicTests.cs`, `AceMusicRealWeightsTests.cs`; not advertised | the same weights in transformers 5.7's Qwen3.5 layers, and a converter in plain torch 2.11 | Matches the reference on the real weights: 22 words equal, one step of sound relative L2 below 0.00001, converter 0.000006. Missing: a song with singing and its time, the server, the owner's word on the sound ([plan](2026-12-24-comfyui-models-plan.md)). |
| GLM-5.x (`glm-dsa`, `glm5next`) | 2026-10-03 | `Engine/GlmDsa*.cs`, `Engine/Glm5Next*.cs`, `Tests.ForwardPass.Fast/GlmDsaSyntheticTests.cs` (11 attributes), `Tests.ForwardPass.Fast/Glm5NextSyntheticTests.cs` (4 attributes); no `glm-dsa` or `glm5next` entry in `ModelCompatibility.cs` (checked 2026-11-08) | llama.cpp `src/models/glm-dsa.cpp`, `src/models/glm5-next.cpp` (`bed0a8566`, b10306), HF `Glm5NextForConditionalGeneration`, TensorSharp `Models/GlmDsa/` | Real-checkpoint verification (>236 GiB RAM hardware required); MTP heads, vision tower deferred **Revised 2026-10-03:** smoke tests only (finite logits), no numeric oracle run. `glm5next` mHC token-state bug fixed (regression test added); K-pool sparse selection missing (throws past `indexer.top_k` keys). GLM-5.3 Q2_K_XL is downloading for a paged real-weight run. |
| DiffusionGemma (`diffusion-gemma`) | 2026-10-03 | `Diffusion/DiffusionGemma/*.cs` (Gemma-4 MoE backbone, multi-block causal prefill, persistent KV, bidirectional canvas, self-conditioning MLP, EntropyBound sampler, strict tensor loader), `Tests.Diffusion/DiffusionGemmaTests.cs` (32 `[Fact]`/`[Theory]` attributes, count checked 2026-11-08); no entry in `ModelCompatibility.cs` (checked 2026-11-08); real checkpoint guarded by `DiffusionGemmaRealCheckpointGuardTests` per Rule 14 | llama.cpp (`gemma4.cpp` backbone) + TensorSharp `Models/DiffusionGemma/` | Real-weight checkpoint verification on `unsloth/diffusiongemma-26B-A4B-it-GGUF` (Q4_K_M ~16.8 GB); unadvertised in CLI/STATUS **Revised 2026-10-04:** implementation complete and synthetically verified (31 tests in `DiffusionGemmaTests` passing); pending Phase 9/13 real Q4_K_M checkpoint verification against llama.cpp and TensorSharp. |
| DeepSeek V4 / V4.1 Flash (`deepseek4`, `deepseek41`) | 2026-10-03 | `Engine/DeepSeek4*.cs`, `Engine/DeepSeek41*.cs`, `Tests.Core/DeepSeek4AlphaTests.cs` (27 `[Fact]`/`[Theory]` attributes), `Tests.Core/DeepSeek41AlphaTests.cs` (9 attributes); "NOT admitted" stated in the `*Alpha.cs` header comments only, no entry in `ModelCompatibility.cs` (checked 2026-11-08) | llama.cpp `src/models/deepseek4.cpp` (b10306), TensorSharp `Models/DeepSeek4/` (103-case PyTorch oracle) | Real-checkpoint verification (>64 GB RAM hardware required; V4 ~98 GB, V4.1 ~335 GB); DSpark, vision, MTP deferred **Revised 2026-10-03:** V4 smoke test uses ratio 0 only (CSA unexercised), no llama.cpp comparison; V4.1 is partial (raw-attention trunk, refuses ratios 1/2 and YaRN, no indexer, F32-only Engram) with corrected `moe_intermediate_size` 2304 and indexer heads 32. V4 (98.6 GB) can be paged from disk and checked against b10306; V4.1 (335 GB) does not fit. |
| DeepSeek-V3.2 (`deepseek32`) | 2026-10-03 | `Engine/DeepSeek32Alpha.cs`, `Engine/DeepSeek32TensorSet.cs`, `Engine/DeepSeek32ForwardPass.cs`, `Tests.Core/DeepSeek32AlphaTests.cs`; `// deepseek32 — NOT admitted` block in `ModelCompatibility.cs` | llama.cpp `src/models/deepseek32.cpp`; see [058 DeepSeek lineage plan](../reference/058-deepseek-full-lineage-implementation-plan.md), Phase 1 | No real-checkpoint run; indexer Hadamard rotation and MTP are unimplemented, and MLA absorption math has not been independently verified. |
| Spark-X 2.6 (`spark2_5`) | 2026-11-24 | `Engine/Spark25Architecture.cs`, `Tests.ForwardPass.Fast/Spark25SyntheticTests.cs` | llama.cpp `src/models/spark2-5.cpp` at master `33aeb17` (scratch build, CPU). One-prompt golden: `admit-arch --golden` PASS (NearTie), 14/16 matched; the @6 difference is larger than a near-tie, recorded in the plan | More prompts; a prompt past the 512-token window; `GeluApprox` (tanh) against `LLM_FFN_GELU`; timed runs; STATUS row (owner decision, rule 14). See [spark-x plan](2026-11-24-spark-x2.6-port-plan.md) |
| Laguna-XS-2.1 / S-2.1 (`laguna`) | 2026-11-25 | `Engine/LagunaArchitecture.cs` | llama.cpp master `33aeb17` (`laguna`). One-prompt golden: `admit-arch --golden` PASS (NearTie), 15/16 matched | A second prompt family and a longer continuation; a prompt past the 512-token window; YaRN beyond 8192 context; timed runs (per-token gate path); STATUS row and facts baseline (owner decision, rule 14). See [laguna plan](2026-11-25-laguna-xs-2.1-port-plan.md) |
| Falcon-H1 (`falcon-h1`) | 2026-11-28 | - | - | Admitted 2026-11-28 (CPU text, Q8_0 0.5B; NearTie golden and heavy test). Row moved out; see [docs/STATUS.md](../STATUS.md) and the [port plan](2026-11-28-llama-cpp-port-wave-plan.md). |
| Nemotron-3.5 MoE (`nemotron_h_moe`) | 2026-11-25 | `Engine/ForwardPass.Moe.cs` (non-gated experts, latent projections), `Engine/ForwardPass.cs` (latent tensors) | llama.cpp `src/models/nemotron-h.cpp` (MoE branch) and `nemotron-h-moe.cpp` at master `33aeb17`; routing and latent path checked by reading, not run | Real-weight golden (`capture-golden`, `admit-arch --golden`) on the complete `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`; timed runs; STATUS row (owner decision, rule 14). See [nemotron plan](2026-11-25-nemotron-3.5-lightning-port-plan.md) |
| Flint (`flint`) | 2026-11-29 | `Engine/Architectures/FlintArchitecture.cs` (NotAdmitted, CPU only); `Engine/ForwardPass.Attention.cs` (learned attention sinks: `SoftmaxRowWithSink`; flash and register-values refuse sink layers); `Engine/ForwardPass.Moe.cs` (`SigmoidTopKRoute`); `Core/PreTokenizerPatterns.cs` (`flint` pre-tokenizer); `Tests.Core/FlintDescriptorTests.cs`, `Tests.Core/FlintPreTokenizerTests.cs`, `Tests.ForwardPass.Fast/SinkSoftmaxTests.cs`, `Tests.ForwardPass.Fast/SigmoidRouteTests.cs` | llama.cpp `src/models/flint.cpp` (36d818e16); GGUF from `unsloth/flint-GGUF` @ `20468edf` (third-party quant of `RecursiveSI/flint`, Apache-2.0); pre-tokenizer probe and parity texts equal `llama-tokenize` on a 6-block, 32-expert slice | Golden on the slice (`admit-arch --golden`, teacher-forced); routing parity on the slice; the generic-path sink integration test (step 9); mutants on the golden (step 11); the full checkpoint (step 12). See [flint plan](2026-11-28-flint-port-plan.md). |
| BitNet (`bitnet`) | 2026-11-29 | - | - | Admitted 2026-11-29 (text, CPU only); row moved out. See [docs/STATUS.md](../STATUS.md) and the [port plan](2026-11-29-bitnet-port-plan.md). |
| SmallThinker (`smallthinker`) | 2026-11-28 | `Engine/Architectures/SmallThinkerArchitecture.cs`, `Cpu/SimdKernels.cs` (ReluMul), `Core/ModelGraph.cs` (ExpertGatedRelu, MoeRouterFromLayerInput), `Engine/ForwardPass.Moe.cs`, `ForwardPass.Decode.cs` | llama.cpp 36d818e16 `src/models/smallthinker.cpp`; Tiiny/SmallThinker-4BA0.6B-Instruct-GGUF @ `b6ca58deaddf`, Q8_0 | Short 16-token teacher-forced golden Exact 16 of 16. Long 32-token golden (158-token prompt) 31 of 32 with one near-tie at generated position 1 (reference margin 0.048; the verdict's gap 0.61 logits). Router top-k margins go down to 1.2e-4, so the near-tie is probably numerical, not proven. Needs an Exact long case or an owner decision, then timed runs and a STATUS row. Plan: [2026-11-28 wave plan](2026-11-28-llama-cpp-port-wave-plan.md), item 18. |
| MiniCPM3 (`minicpm3`) | 2026-11-28 | `Engine/Architectures/MiniCpm3Architecture.cs`, `Engine/Architectures/FamilyModelSemantics.cs` (Granite miniCpm semantics), `Engine/ForwardPass.Decode.cs` (MLA) | llama.cpp 36d818e16 `src/models/minicpm3.cpp`; openbmb/MiniCPM3-4B-GGUF @ `816dc79b35f9`, F16 and Q4_K_M | F16 short 16-token golden Exact 16 of 16. F16 long 32-token golden 31 of 32, NearTie: one float-level tie (reference margin 0.001 logits). Q4_K_M short 15 of 16 NearTie (K-quant numerics). Needs the owner's near-tie decision (the F16 long tie blocks an Exact-only standard), then timed runs and a STATUS row. Plan: wave plan item 5. |
| bailingmoe2 (`bailingmoe2`, Ling/Ring 2.0 mini) | 2026-11-28 | `Engine/Architectures/BailingMoe2Architecture.cs`, `Engine/ForwardPass.Moe.cs` (`MaskUnselectedExpertGroups`), `Core/PreTokenizerPatterns.cs` (BAILINGMOE) | llama.cpp 36d818e16 `src/models/bailingmoe2.cpp`; inclusionAI/Ring-mini-2.0-GGUF @ `e058bacd93ac`, Q8_0 | Prompt tokens equal `llama-tokenize` on a digit, contraction and punctuation probe. Short 16-token golden 15 of 16 NearTie: routing matches llama.cpp exactly at layers 1 and 2; a 4e-4 expert boundary flips at layer 3 after about 1% hidden drift. No long case yet. Needs the owner's near-tie decision, then a long golden, timed runs and a STATUS row. Plan: wave plan item 7. |
| bailingmoe3 (`bailingmoe3`, Ling-3.0-tiny) | 2026-11-28 | `Engine/Architectures/BailingMoe3Architecture.cs`, `Cpu/KdaKernels.cs`, `Engine/ForwardPass.Kda.cs`, `Engine/ForwardPass.Moe.cs` | llama.cpp 36d818e16 `src/models/bailingmoe3.cpp`; inclusionAI/Ling-3.0-tiny-GGUF @ `01b850e29ed5`, Q8_0 | Long 32-token golden (158-token prompt) Exact 32 of 32. Short 16-token golden 15 of 16 NearTie: a group-boundary near-tie in layer 3 (margin 8.2e-4 on the biased group sums). Needs the owner's near-tie decision for the short case, or a Q8-faithful absorbed MLA path; then timed runs and a STATUS row. Plan: [bailingmoe3 KDA plan](2026-11-28-bailingmoe3-kda-port-plan.md). |
| Refact (`refact`, Refact-1.6B FIM) | 2026-11-28 | `Engine/Architectures/RefactArchitecture.cs` (ALiBi bias 8, no RoPE; RMSNorm, multi-query attention, SiLU-gated FFN are the generic paths) | llama.cpp 36d818e16 `src/models/refact.cpp`; maddes8cht/smallcloudai-Refact-1_6B-fim-gguf @ `ee4491d5`, Q8_0 | Long 32-token golden (Harwick passage) Exact 32 of 32. Short 16-token golden ("The capital of France is") 15 of 16 NearTie: at position 13 the logit gap is 0.002 (reference margin 0.065). Needs the owner's near-tie decision for the short case, then timed runs and a STATUS row. Mutant ALiBi bias 4: Diverged 11/32 and 12/16. Plan: [2026-11-28 Refact plan](2026-11-28-refact-port-plan.md). |
| Nanbeige (`nanbeige`, Nanbeige4.2-3B) | 2026-11-28 | `Engine/Architectures/NanbeigeArchitecture.cs` (descriptor only; a llama-style block with no overrides) | llama.cpp 36d818e16 `src/models/nanbeige.cpp`; Tdamre/Nanbeige4.2-3B-GGUF @ `128d8e87`, Q8_0 | Blocked: the file is a looped model (22 physical blocks run twice, `loop_count` 2, `block_count` 44). The pinned reference cannot load it (`blk.22.attn_norm.weight not found`), so there is no golden. Layer looping is not implemented. Needs the owner's decision on a reference (the nanbeige42 fork) and on looping. Plan: [2026-11-28 Nanbeige plan](2026-11-28-nanbeige-port-plan.md). |
| Seed-OSS-36B (`seed_oss`) | 2026-11-30 | - | - | Admitted 2026-11-29 (CPU text, IQ4_XS): three-case golden PASS (NearTie), four mutants FAIL, timed run. Row moved out; see [docs/STATUS.md](../STATUS.md) and the [port plan](2026-11-30-seed-oss-port-plan.md). |
| Mellum2.1-12B-A2.5B-Thinking (`mellum`) | 2026-12-02 | `Engine/Architectures/MellumArchitecture.cs` (NotAdmitted; CPU dense pass only; `ApplyMellum` sets the sliding-window layers from `attention.sliding_window_pattern`, the SWA RoPE base from `rope.freq_base_swa`, and normalised MoE top-k weights); `Engine/Architectures/BuiltInArchitectures.cs` (registered); `Core/PreTokenizerPatterns.cs` (`mellum2`) | llama.cpp 36d818e16 `src/models/mellum.cpp`; `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` Q4_K_M, revision `42f68c5f`, SHA-256 `ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755` | Teacher-forced golden (`france_short`, 24 tokens) is Diverged: 19 of 24 positions match; the first divergence is at position 5 (expected `2242` (` known`), got `302` (` the`)), with the reference margin 0.883 logits and OpenTail gap 0.607 the other way. Localise the numerical difference (MoE path, QK-norm against RoPE order, attention numerics, per-layer hidden states). Then a passing golden, a second prompt, timed real-weight runs and the STATUS row (owner decision, rule 14). See [porting inventory](2026-11-29-porting-inventory.md) section F.8. |
> **OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.**

---

## Research findings (2026-10-31)

Facts and sources are in [research/2026-10-31-coverage-facts.md](research/2026-10-31-coverage-facts.md).

- **TensorSharp licence:** the plan says BSD 3-Clause. The only source found is a third-party dev.to article; the repository's LICENSE file was not retrieved. Confirm the file before relying on the attribution in `THIRD_PARTY_NOTICES.md`.
- **Bonsai2 and `Q1_0`:** the llama.cpp docs say ternary `Q2_0` needs PrismML's `prism` fork, and that 1-bit `Q1_0` is merged into upstream llama.cpp. That supports the plan's split between `Q1_0` (already supported) and the PRISM work. Source: [PrismML llama.cpp docs](https://docs.prismml.com/run/llamacpp).
- **Names not confirmed:** `PQ2_0` and `PTQ1_0` do not appear in the search results. A 27B dev repo exists (`prism-ml/Ternary-Bonsai-2-27B-gguf-dev`) with a `Q2_0` tag. Check its file list before trusting the publisher type names or the `Ternary-Bonsai-2-27B-PTQ1_0` file name used in the table.
- **Consolidation:** the "Ported, not verified" table row for Muse-Glimmer was stale (the model is admitted), so it has been replaced with a pointer.

**Next check:** open the file list of `prism-ml/Ternary-Bonsai-2-27B-gguf-dev`, and the `prism` branch of `PrismML-Eng/llama.cpp`, to confirm the type names and the block layout.
