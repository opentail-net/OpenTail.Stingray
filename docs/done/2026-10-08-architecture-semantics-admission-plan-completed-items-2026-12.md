# Completed items split from 2026-10-08-architecture-semantics-admission-plan.md (2026-12-22)

Finished items moved word for word out of [../2-coverage/2026-10-08-architecture-semantics-admission-plan.md](../2-coverage/2026-10-08-architecture-semantics-admission-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Exercise results (Phase 8, analysis only: no new model was added)

## Appendix A: caller classification (done 2026-10-08)
`ModelHyperparams.FromGgufMetadata` is **removed**. Every caller was one of:
- **B (needs architecture semantics) -> `ArchitectureModelResolver.ResolveHyperparams(source)` / `(metadata)`**: ~490 call sites in
  Engine (`Model`, `ModelDescription`, `EmbeddingEngine`), Cli (`Run` draft model, `Perplexity`, `StaticPlan`, `AdmitArch`),
  Audio (CosyVoice, FishSpeech, Orpheus, QwenASR/TTS, FunASR), Diffusion text encoders, benchmarks and tests. Audio references Engine;
  Diffusion reaches it through Audio. Mechanical rewrite; Audio/Diffusion synthetic sources resolve to the same descriptors as before.
- **A (generic facts)**: only `ModelHyperparams.CreateBaseline` (Core), used by the resolver and by baseline tests.
- **C (raw-parser tests)**: none remain; the equivalence tool below calls the resolver.
`examples/SharpInference08086` is a frozen reference copy outside the solution and was not touched.

> from: ## Appendix A: caller classification (done 2026-10-08)

## Appendix B: ModelGraph.cs arch-keyed rules (done 2026-10-08)
| Rule | Class | Where it lives now |
|---|---|---|
| SmolLM3 NoPE, Cohere2, Gemma4, Gemma3, EXAONE4, Muse-Glimmer, AFMoE, Granite/GraniteMoE/GraniteHybrid/MiniCPM, Llama4, Jais/Jais2, Nemotron-H (ReLU^2, NoPE), GPT-2/StarCoder NoPE, Hunyuan/Maincoder QK-norm order, OLMo unweighted norm, OLMoE/Qwen3MoE/PhiMoE/GraniteMoE/LFM2MoE/Hunyuan-MoE top-k renorm, PhiMoE RMS+bias, Falcon/StableLM parallel residual, GLM4-MoE post-attn-norm role, Qwen3-VL interleaved mrope | B | descriptor `ApplyModelSemantics` (`FamilyModelSemantics.cs`, `Gemma4ModelSemantics.cs`, inline one-liners) |
| NEOX vs NORM RoPE pairing for registered archs | B | `ArchitectureDescriptor.UsesNeoxRope` (applied by the resolver; `{ns}.rope.is_neox` still overrides) |
| NEOX table for archs with NO descriptor (BERT family, Dream, Grok, DBRX, ...) | A | stays in Core; only used by embedding/other paths |
| `qwen3vlmoe` interleaved mrope | B (pending) | stays in Core until it gets a descriptor |
| `"llama"` default of top-k renorm | A | stays: applies to relabelled llama-namespace MoE files whose canonical id is not `llama` |
| RWKV `wkv.head_size`, GDN (`qwen35moe` + probe flag), Mamba-2 hybrid (`granitehybrid`, `nemotron_h`) and short-conv hybrid (`lfm2`, `lfm2moe`) layer-topology extraction | C/A (structural) | stays in Core: it parses `head_count_kv==0`-style layer topology into `LayerTypes`/`Mamba2`/`Gdn`; moving it would force the baseline to produce wrong GDN output that a hook then undoes. A new hybrid is the plan's Exercise C (genuinely new computation) |
| DeepSeek2 MLA / YaRN attention correction | A | metadata-driven (`key_length_mla`, `rope.scaling.type`), not arch-keyed; factory already reads `ctx.Hyperparams` |
| Chat/thinking policy, `PrefillHandoffFamilies` | D/E | untouched |
