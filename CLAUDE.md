# CLAUDE.md

**Stopping is for wimps** (the user's own words, verbatim, as a standing directive): when working the model-porting backlog autonomously (see `docs/00-current-work.md`), do not stop or idle when one item stalls — document the blocker precisely and switch to another item in the queue. Keep making real, verified, committed progress across the backlog rather than halting the whole session on a single stuck bug.

**Be proactive about this instead of waiting to be asked** (the user's own words, verbatim, as a standing directive): when there's a known ranked backlog of models to port (see `docs/00-current-work.md` for the current ranked list), don't wait to be told to check whether a given model's checkpoint is present or to start a missing download — check the whole list against `models/`/`models/_models/` proactively, and kick off downloads (in parallel, as background tasks, for as many missing ones as reasonably fit) for whichever are absent, without being asked item-by-item. The user has given blanket authorization to download checkpoints into `models/_models/`.

Guidance for AI coding agents working on OpenTail.Stingray.

## Project Overview

OpenTail.Stingray is a high-performance LLM inference engine, image/video diffusion pipeline, multimodal vision understanding runtime, and native neural speech synthesis & recognition (TTS/ASR) engine in C# 14 / .NET 10. Reads GGUF model files and executes on CPU (AVX2/AVX-512 SIMD), Vulkan compute shaders, and CUDA/cuBLAS. Targets NativeAOT single-binary deployment.

---

## Critical Rules & Traps (Do Not Break)

## OpenBLAS: NEVER USE IT (owner directive, 2026-11-25)

- **Never load, run, measure, benchmark or enable OpenBLAS in this project.** Do not set `STINGRAY_USE_OPENBLAS=1`, do not run `scripts/setup-openblas.ps1`, and do not compare against any build with OpenBLAS on.
- **The opt-in gate stays.** The gate in `src/OpenTail.Stingray.Cpu/BlasInterop.cs` (OpenBLAS loads only when `STINGRAY_USE_OPENBLAS=1`) is kept as a guard so it can never load by accident. Every other reference to OpenBLAS in code, scripts, docs and project files must state that it is never to be used. Do not add new references, and do not treat an OpenBLAS path as a valid baseline or comparison.
- **Do not delete anything under `tools/` to do this.** Removal is a separate, owner-approved step.
- If a task seems to need OpenBLAS, stop and ask the owner instead of using it.

## Git workflow (owner rule)

- Work directly on `main`. Commit and push to `origin/main` when the relevant tests pass. If there are none, commit and ask before pushing.
- Do not create feature branches, worktrees or PRs unless the owner asks. If a change seems to need one, ask first.
- Before editing, check `git branch --show-current` is `main`.

1. **Test Runner `--nologo` Trap**:
   * **Never pass `--nologo` to `dotnet test`**. Microsoft.Testing.Platform (MTP) rejects it with exit 5 and reports *"Zero tests ran"*.
2. **Fast vs. Heavy Test Suites**:
   * Heavy tests (`Tests.ForwardPass`, `Tests.Sessions`, `Tests.Vulkan`, `Tests.Server`) skip by default to prevent memory blowups.
   * Set `STINGRAY_RUN_HEAVY_TESTS=1` to run full real-model/real-GPU test suites before committing major engine/kernel changes.
   * Everyday iteration should target `.Fast` test projects (e.g. `Tests.ForwardPass.Fast`, `Tests.Server.Fast`, `Tests.Audio`).
3. **Test Filter Syntax**:
   * Through `dotnet test`: use `--filter-class <Name>` or `--filter-method <Name>` (e.g., `dotnet test tests/OpenTail.Stingray.Tests.Audio -- --filter-class QwenAsrTests`). This has been unreliable in practice (silently reports "Zero tests ran" even for a real, discoverable test) — if it does, don't keep retrying flag variants; fall back to invoking the built `.exe` directly.
   * When invoking built test `.exe` directly (`tests/<Project>/bin/<Config>/net10.0/<Project>.exe -class <Name>`): the class name must be **fully namespace-qualified** (e.g. `-class OpenTail.Stingray.Tests.Audio.CosyVoice3ClipGenDebugTests`, not just `CosyVoice3ClipGenDebugTests`) — the bare class name silently matches zero tests. Build the test project first (`dotnet build tests/<Project> -c Release`) since the `.exe` doesn't rebuild itself.
4. **Hard Compiler & Build Constraints**:
   * `TreatWarningsAsErrors` is enabled globally — all compiler warnings must be fixed.
   * `InvariantGlobalization` is enabled — no culture-specific string operations.
   * NativeAOT / trim analyzers are active — no reflection-heavy patterns or dynamic code generation; use source-generated JSON (`OpenTailStingrayJsonContext`).
5. **Vulkan SPIR-V Shaders**:
   * Shaders are defined in `src/OpenTail.Stingray.Vulkan/Shaders.cs` and precompiled into `Shaders.Precompiled.g.cs`. If GLSL shader constants change, run `scripts/gen-spirv.ps1` (requires Vulkan SDK) or tests will fail on table drift.
6. **Subagents** (owner directive, 2026-11-17; the workflow is in the global `~/.claude/CLAUDE.md`, "How work is run"):
   * Haiku subagents: use them for research and coding as that workflow describes. Do trivial work yourself.
   * Opus, Fable or Sonnet subagents: advisory. Don't launch one on your own initiative. Launch one only when the owner asks for that model in the message itself. Don't infer this from task shape or size.
7. **Performance pass + DRY pass once a model's port is complete**:
   * When all porting/wiring work on a given model/pipeline is done (every stage golden-verified, wired end-to-end, tests passing), do a performance pass and a DRY pass on it before considering it finished.
   * Performance pass: measure, don't assume. Use real weights and a realistic (not trivially short) input, take enough samples to trust the result (a handful of runs each side, not one), and only keep a change if it's measurably better — a plausible-sounding optimization that isn't actually faster gets reverted, even if the reasoning behind it seemed sound. Write the measured numbers down (e.g. in the relevant progress doc), not just "should be faster."
   * DRY pass: check for logic duplicated across files for the same model/pipeline (e.g. an encoder and decoder that copy-pasted the same `Linear`/`LayerNorm`/attention helpers) and extract shared code, following the existing `Primitives/*Kernels.cs` convention. Re-run the affected golden/structural tests after extracting to confirm no numerical regression.
8. **Check the real reference before "fixing" code that looks wrong**:
   * `examples/` and `tools/llama.cpp` are **git-ignored** (nothing under `examples/` is tracked), so they exist only where a maintainer has placed local checkouts of the real C++/GGML reference ports and a llama.cpp build (this development machine has them); other contributors do not, and no step may assume they are present. When they are present, diff this codebase's math against them. When they are not, use another independent reference (a llama.cpp build or published reference implementation at a recorded revision, or a recorded golden) and write the revision down. If a piece of ported math looks suspicious, check the reference's actual implementation for that stage *before* rewriting it — a structure that looks like a bug is sometimes the real, intentional algorithm. Reverting a correct port because it "looked wrong" wastes a full round-trip and produces a confident-sounding wrong diagnosis.
9. **Don't commit scratch/debug output to the repo root**:
   * Investigation artifacts (one-off debug scripts, raw tensor/error dumps, tuning-iteration audio/image outputs) belong in the OS temp scratchpad while you work, not the repo root — a 2026-08-31 review found ~25 such files had been committed there over time (`chatterbox_lunch_darling_*.wav`, `*_tensors.txt`, `scratch_*.cs`, etc.), which the root-level `.gitignore` patterns now block going forward. Real, weight-driven samples still belong in `docs/audio-samples/`/`docs/diffusion-samples/` with a descriptive filename (not the repo root) — **as of 2026-10-10 these two directories are tracked again** (reversing the 2026-09-03 local-only rule) as a small, curated proof set the README links to. Keep it curated: one sample per engine, regenerated when behaviour changes, no tuning-iteration dumps, and keep the whole set to a few MB.
10. **Keep the "What actually works today" matrix (docs/STATUS.md) honest**:
    * When a pipeline's real, verified status changes (newly working, a bug found that downgrades it, a gap closed), update the status matrix in `docs/STATUS.md` (the project README until 2026-09-26; the new README links to it) in the same pass — cite the dated finding in the relevant plan or progress doc / `docs/diffusion-samples/README.md` (wherever the evidence lives), don't just assert a color. The matrix's whole value is that every row is sourced, not aspirational — an unsourced or stale row is worse than no row.
11. **Flag the performance-pass tax explicitly, don't absorb it silently**:
    * When closing out a "nearly done" item (numeric golden-parity, re-verification, a final regression run) turns out to require a real performance pass first — because CPU iteration is too slow to get a result in reasonable time, a heavy test times out, or a golden fixture can't be generated without first speeding something up — say so explicitly as a separate, additional cost, not as part of the original estimate. Name it as its own line item (e.g. "blocked on a perf pass before this can be verified") rather than quietly spending the time or reporting the original task as simply slow/still-running. This has real planning value: a "5 more minutes" item and a "needs a perf pass first" item are different amounts of work, and conflating them misleads whoever is prioritizing across a list of many such items (see the audio/diffusion completion-percentage sitreps in this project's session history for the shape of that kind of list).
12. **A green "RealWeights" test does not mean it ran against real weights — check the timing**:
    * A large fraction of this project's `*RealWeights*`-style tests follow an `if (modelPath is null) return;` pattern: when the checkpoint they look for isn't present in this machine's `models/` directory, they silently no-op and report "passed" rather than skipping visibly. This machine's `models/` holds a curated, rotating working set (per the disk-space discipline above), not every checkpoint every test wants — a 2026-09-04 sweep found this affects a much wider set than expected, including core LLM tests (SmolLM2, Qwen2.5, QwenCoder), several ASR/TTS engines (Silero VAD, Parakeet, FunASR, QwenASR, ForcedAligner, Chatterbox, Kokoro, F5-TTS, CosyVoice v1/v2), and diffusion checkpoints (FLUX VAE, SD3, Wan). **The tell**: a genuine real-weight run takes multi-second wall-clock and usually logs a weight-loading line (`[ForwardPass] Pre-faulted...`); a silent no-op reports "passed" in ~0.1-0.4s regardless of how many `[Fact]`s ran. Before citing any test run as verification of anything, check the per-class time, not just pass/fail — "N passed, 0 failed" alone is not evidence N real checks happened. See the "Broad finding, 2026-09-04" entry in `docs/done/audio-review-old-progress-DO-NOT-BOTHER-READING.md` for the full list found so far (not exhaustive — treat any untimed test claim with the same suspicion until re-confirmed).
13. **A GPU path losing to CPU on THIS machine is not evidence the GPU path is bad — it's evidence about THIS machine**:
    * This dev machine has no discrete GPU — only a Ryzen 5700G's integrated AMD Radeon graphics, sharing system RAM with the CPU. A 2026-09-04 benchmark on MiniMax-Music3's Flow-matching DiT (`MiniMaxMusic3TransformerGpuParityTests`) measured CPU=298ms vs GPU=761ms for one 36-layer forward pass — GPU 2.5x *slower*, entirely plausible on this hardware given per-call `Upload`/`Sgemm`/`Synchronize` dispatch overhead dominating a workload this small, and an iGPU with no dedicated VRAM bandwidth advantage over the CPU it shares memory with.
    * **Do not conclude "the GPU code path doesn't help" or "GPU work here was wasted" from an iGPU-only timing result.** The actual, provable question is whether the SAME code is faster on a real discrete GPU (dedicated VRAM, real compute throughput) — which this machine cannot answer either way. Ways to actually get evidence, not a guess, when it matters: (a) run the same parity/benchmark test on a machine or cloud instance with a real discrete GPU and compare, (b) reason from the FLOP/bandwidth numbers directly (model size, matmul dimensions, per-call payload size) against that GPU's published compute/bandwidth specs rather than assuming, (c) if a batched/fused dispatch path is added (fewer, larger GPU calls instead of one round-trip per matmul) re-measure on whatever hardware is available, since dispatch-overhead-bound results on weak/integrated GPUs specifically do not generalize to dispatch-amortized workloads on strong ones. State which of these you actually did before drawing a conclusion — do not present an iGPU-only measurement as if it settled the question.

14. **"Ported, not verified" families stay internal**:
    * A family ported from its reference code before a real checkpoint could be checked (policy set 2026-10-02) is **not admitted** and **not advertised**:
      * it gets a `// <arch> — NOT admitted` block in `ModelCompatibility.cs`, like `deepseek4`;
      * it stays out of STATUS.md, the README, WHAT-YOU-CAN-DO, RUNNING and the catalogs.
    * It is listed only in the "Ported, not verified" table of [docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md](docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md), with its date, the reference used and what is missing.
    * Promotion follows the normal admission path: a real checkpoint, an independent reference, timed runs, then the STATUS row.

15. **Run `stingray scout` first when triaging or admitting an unfamiliar GGUF checkpoint or architecture** (plan: [docs/3-product-and-runtime/2026-10-09-checkpoint-scout-and-ai-admission-plan.md](docs/3-product-and-runtime/2026-10-09-checkpoint-scout-and-ai-admission-plan.md); playbook: [docs/reference/architecture-admission-agent-playbook.md](docs/reference/architecture-admission-agent-playbook.md)). Scope: GGUF checkpoints. SafeTensors vision, audio and diffusion packages are a separate workflow (`stingray inspect`), not covered by this rule.
    * **Pick the entry point, and read the dossier before downloading unnecessarily, opening `admit-arch` or writing engine code.** Remote Hugging Face checkpoint (weights are never downloaded): `stingray scout -r <owner/repo> -f <file> --format json`, adding `--revision <commit>` when a specific revision matters; to compare quantisations use `stingray scout -r <owner/repo> --quants --budget <host-RAM>`. Local GGUF: `stingray scout -m <file.gguf> --format json`. The dossier covers dtype coverage, tokenizer findings, feature hypotheses, resource estimate and nearest relatives.
    * **Check feasibility before any real run.** When a model run is being considered, give scout the real host RAM budget and context (`--budget <host-RAM> -c <ctx>`): without `--budget`, feasibility is not assessed. An estimate is an estimate, not a guarantee. A blocked or unknown estimate is never silently treated as safe: resolve the uncertainty (see the playbook) or document the blocker and take the next item, and never run a checkpoint known to exceed the available budget.
    * **Scout is advisory evidence, not an admission authority.** Its similarity ranking and feature hypotheses never decide admission, never justify changing `general.architecture` handling, and never substitute for an independent reference (rule 8) or a golden. Follow rule 14 and the existing admission criteria. If a ranking or rule is wrong or noisy, say so, fix or remove that rule rather than working around it, and record the miss in the plan's calibration notes.
    * **Keep investigation artifacts out of the repo root (rule 9).** Saved scout reports and pretest receipts go to the scratchpad/temp. `scripts/scout-pretest.ps1` (if present) is opt-in and non-destructive, makes no admission decision, and still obeys the memory budget and rule 12.

---

## Standard Build & Test Commands

```bash
dotnet build                                                 # Debug build
dotnet build -c Release                                      # Release build (NativeAOT optimizations)
dotnet test tests/OpenTail.Stingray.Tests.ForwardPass.Fast  # Run fast forward pass tests
dotnet test tests/OpenTail.Stingray.Tests.Audio              # Run audio (TTS/ASR) tests

# Run CLI Text Inference
dotnet run --project src/OpenTail.Stingray.Cli -c Release -- -m models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf -p "prompt" --temp 0 -g -1

# Run API Server Host (OpenAI / Anthropic compatible)
STINGRAY_MODEL=models/SmolLM2-1.7B-Instruct-Q4_K_M.gguf dotnet run --project src/OpenTail.Stingray.Server.Host -c Release

# NativeAOT Publish
dotnet publish src/OpenTail.Stingray.Cli -c Release -r win-x64 -f net10.0
dotnet publish src/OpenTail.Stingray.Server.Host -c Release -r win-x64
```

---

## Architecture Topology

The solution (`OpenTail.Stingray.slnx`) is organized into four core layers:

1. **Core** (`OpenTail.Stingray.Core`) — Central types & abstractions (`IComputeBackend`, `IForwardPass`, `ITokenizer`, `ITokenConstraint`), GGUF memory-mapped parser, BPE/SPM tokenizers, Jinja chat templates, and grammar-constrained JSON schema decoding.
2. **Compute Backends**:
   * `OpenTail.Stingray.Cpu` — AVX2/AVX-512 SIMD kernels (`SimdKernels`), Q4_K/Q6_K/Q8 dequantization (`Dequantize`), Gated-DeltaNet kernels (`GdnKernels`).
   * `OpenTail.Stingray.Cuda` — cuBLAS GEMM, NVRTC runtime kernels (`CudaTextKernels`, `CudaWsKernels`), GPU buffer pools.
   * `OpenTail.Stingray.Vulkan` — Vortice.Vulkan compute shaders, SPIR-V pipeline cache.
3. **Engine** (`OpenTail.Stingray.Engine`) — Forward pass dispatch (`ForwardPass`, `CudaForwardPass`, `HybridGdnForwardPass`), paged KV cache (`PagedKvCache`), token sampling (`Sampler`), continuous batching (`ContinuousBatchingEngine`), and speculative decoding (`MtpDecoder`, `DSparkDecoder`).
4. **Domain Pipelines**:
   * `OpenTail.Stingray.Audio` — Native TTS/ASR (`CosyVoice 2/3`, `Qwen3-TTS 12Hz`, `Fish Speech S2 Pro`, `Kokoro-82M`, `F5-TTS`, `MeloTTS`, `Piper`, `Chatterbox-Turbo`, `Orpheus-TTS`, `Parler-TTS`, `OpenAI Whisper`, `NVIDIA NeMo Parakeet ASR`, `Alibaba Qwen3-ASR & ForcedAligner`, `Silero VAD`).
   * `OpenTail.Stingray.Diffusion` — Text-to-image/video (`ZImageDiT`, `FluxDiT`, `RRDBNet` Real-ESRGAN upscaler, `VaeDecoder`).
   * `OpenTail.Stingray.Vision` — Multimodal vision (`UnifiedVisionPipeline` for Gemma 4 `gemma4uv`/`gemma4v`, Gemma 3, Llama 4).
   * `OpenTail.Stingray.TurboQuant` — KV cache compression (KVarN Hadamard + Sinkhorn variance normalization).
   * `OpenTail.Stingray.Sessions` — Hot-session lifecycle, prefix sharing, and revisioned state management.
5. **Frontends**:
   * `OpenTail.Stingray.Cli` — CLI entry point (`run`, `image`, `perplexity`, `list-metadata`, `list-tensors`).
   * `OpenTail.Stingray.Server` / `Server.Host` — High-performance ASP.NET Core endpoint library and runnable AOT host.

---

## Documentation References

* **Subsystem Architecture & Layouts**: [docs/reference/OpenTail.Stingray-Design.md](docs/reference/OpenTail.Stingray-Design.md)
* **Adding a model family (architecture descriptors vs the planner)**: [docs/reference/adding-an-architecture.md](docs/reference/adding-an-architecture.md)
* **Model Command Examples & Archive**: [docs/reference/claude-reference-archive.md](docs/reference/claude-reference-archive.md)
* **Active Engineering Backlog**: [docs/00-current-work.md](docs/00-current-work.md)
* **Coverage tooling** (`pull`, `admit-arch`, `gen-vision-scaffold`): [docs/reference/061-coverage-tooling.md](docs/reference/061-coverage-tooling.md)
* **Investigating a numerical discrepancy** (before keeping or adding any "slow but exact" path; "reproducible is not accurate"): [docs/reference/numerics-investigation-method.md](docs/reference/numerics-investigation-method.md)

---

## Coverage tooling: `pull` / `admit-arch` / `gen-vision-scaffold`

Three CLI commands exist specifically to speed up this project's "run any GGUF from Hugging Face"
goal — see [docs/reference/061-coverage-tooling.md](docs/reference/061-coverage-tooling.md) for full usage and how
each works internally. Short version:

* `stingray pull -r <owner/repo>` — download a GGUF straight from a Hugging Face repo id (quant
  selection, sharded-checkpoint support, resumable download). Use this instead of fetching
  checkpoints by hand before running/admitting a new architecture.
* `stingray admit-arch -m <path> [--reference-tokens ids] [-p prompt]` — triages a GGUF whose
  `general.architecture` isn't yet in `ModelCompatibility`'s allowlist: tokenizer/tensor
  inventory, a real bypassed forward-pass run, and (given a reference token sequence captured
  from `llama-server`/`llama-tokenize`) a pasteable `ADMIT`/`REJECT` verdict block. Use this as
  the first step whenever admitting a new text-generation architecture — it does not replace
  capturing a real independent reference, only the mechanical comparison against it.
* `stingray gen-vision-scaffold -m <mmproj> -a <arch>` — real tensor/metadata inventory plus a
  starter `<Arch>VisionEmbedderParityTests.cs` for a new vision architecture. The independent
  oracle is the real vendored `tools/llama.cpp/llama-mtmd-cli.exe`/`llama-mtmd-debug.exe`
  binaries, not a hand-written reimplementation — **do not add new Python reference scripts**
  (`scripts/*_ref.py`); that pattern predates this project's no-Python rule and is not being
  extended.

## Max effort: a capacity limit, not a target

When any model is set to Max effort, that is a capacity limit, not a target to spend as many tokens as possible. Choose the approach that fits each task:

- **Find the best route first.** Before executing, work out the optimum way to accomplish the task, and weigh the options.
- **Straightforward tasks and tests:** take the simple, direct route. A plain command or a short edit is the right tool when it does the job.
- **Repetitive or bulk work:** where scripting cuts token use (many similar files, repeated checks, long output to condense), spot that first and script it.
- **Difficult tasks:** give them the care and attention they deserve, and verify the result (run it, read the output, check the edge cases) before reporting it.


## AFK and autonomous continuation

When the owner requests AFK or autonomous work, proactively suggest a recurring
local continuation nudge if it would help recover from a stalled session.
Use the requested cadence or suggest 30 minutes. Create it only with the
owner's authorization, and reuse an existing matching schedule when possible.

The nudge should carry this instruction

> Continue the authorized work from the current thread and handover. If already
> working, treat this as confirmation and avoid duplicating active work. Otherwise
> inspect live ownership, repository state and the plan, then carry the next
> meaningful verified improvement forward. Respect project instructions, preserve
> other work, record evidence and push authorized changes. If genuinely blocked,
> record the blocker and pursue another useful scoped opportunity. Never wait for
> the next nudge to work.

Keep the schedule cancellable. When the work is complete or the owner stops it,
remove or pause the schedule you created and report that change. Let later
check-ins handle pending CI without repeated polling. Respect approval boundaries,
resource limits and the project's review and merge rules.
