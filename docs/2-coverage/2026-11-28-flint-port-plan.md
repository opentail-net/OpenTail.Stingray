# Flint (`flint`) port plan (2026-11-28)

> Finished items moved to [../done/2026-11-28-flint-port-plan-completed-items-2026-12.md](../done/2026-11-28-flint-port-plan-completed-items-2026-12.md) on 2026-12-22. This file keeps the open work.

Status (corrected 2026-12-22): **ported, not admitted.** Engine code, tests, mutants and the full-checkpoint run are done. Step 10 is NearTie on the Q8_0 slice and Exact on F16; admission waits for the near-tie decision. Target: CPU text generation (NotAdmitted until the golden and the mutants pass). Wave-plan item 16.

## Checkpoint

- Official weights: `RecursiveSI/flint` (Apache-2.0, 15 safetensors shards, bf16). No official GGUF was found.
- Quant used for the reference and the slice: `unsloth/flint-GGUF` @ `20468edfc38ab43d6914cc88b08cbecb05d0fc62`, `flint-Q8_0.gguf`, 42.3 GB, SHA-256 from the scout row. Third-party quant; provenance recorded here.
- Scout (remote, metadata only, 2026-11-28): `architecture` flint, every quant `Unsupported` (not in the registry). Output `scratchpad\scout-flint-unsloth.json`.
- Slice (synthetic-stage checkpoint): `H:\_models\llm\flint-slice-l6-e32\flint-slice-l6-e32.gguf`, 1,309,162,240 data bytes, 91 tensors. Blocks 0 to 5 (both dense lead blocks, three sliding RoPE blocks, one full no-RoPE MoE block), first 32 of 256 experts (byte prefix), full vocab (150144). Built by `scratchpad\slice_flint.py` (HTTP ranges, not in the repo).
- Reference: `build-cpu-evalcb\bin\Release\llama-completion.exe` (36d818e16) loads the slice and generates. Probe prompt `The capital of France is`: `llama-tokenize --ids` gives `[630, 6963, 297, 9865, 332]`. Greedy 16 tokens: `/algreement locftware Polyaccioliniplasty diplomplastyoupeplasty/sparkiply-ar/bi`. This is noise, expected for a pruned model. The golden tests parity, not quality.
- The 36d818e16 `convert_hf_to_gguf.py` has no `FlintForCausalLM` entry, so the HF route has no oracle converter. The GGUF slice is the route.

## Metadata (from the Q8_0 header)

`block_count` 49, `embedding_length` 2048, `attention.head_count` 32, `head_count_kv` 4, `key_length` = `value_length` = 128, `feed_forward_length` 6144 (dense blocks), `expert_count` 256, `expert_used_count` 6, `expert_feed_forward_length` 512, `expert_shared_count` 2 (shared FFN width 1024), `expert_gating_func` 2 (sigmoid), `expert_weights_norm` true, `expert_weights_scale` 1.0, `leading_dense_block_count` 2, `attention.sliding_window` 513, `attention.sliding_window_pattern` and `attention.rope_pattern` (49 bools), `rope.freq_base` 10000, `layer_norm_rms_epsilon` 1e-6, `context_length` 262144. Tokenizer `gpt2` BPE, `tokenizer.ggml.pre` = `flint`, `add_bos_token` false, EOG ids 150001, 150003, 150005, 150018.

Layer pattern (from the two patterns, identical): layers 0, 1, 5, 9, 13, ..., 45, 48 are full attention with **no RoPE**; the rest are sliding with RoPE.

## Contracts this must satisfy (from the reference, 36d818e16)

1. **Blocks.** `il < leading_dense_block_count` (2): dense FFN. Otherwise: MoE plus a shared expert. Source: `src/models/flint.cpp` 45 to 69, 143 to 176.
2. **Attention.** Q, K, V projections without bias. `q_norm` and `k_norm`: RMS over the 128 head dims, eps from the GGUF, per head. RoPE NEOX (`LLM_ARCH_FLINT` is in the NEOX group, `llama-model.cpp` 3972) applied only when `rope_pattern[il]` is true. The reference sets `n_rot = has_rope(il) ? n_rot : 0` (`llama-model.cpp` 3051), and `build_rope` returns its input when `n_rot == 0` (`llama-graph.cpp` 1813). Scale `1/sqrt(128)`. Output projection without bias.
3. **Attention sinks.** Per layer, F32 `attn_sinks.weight` of length 32 (one logit per head). The sink enters the softmax denominator only; it contributes no value. Source: `build_attn(..., attn_sinks, ...)` (`flint.cpp` 128 to 130) and `ggml_soft_max_add_sinks` (`llama-graph.cpp` 3252). The gpt-oss path (`GptOssGraph.SoftmaxWithSink`) implements the same contract and is reused.
4. **Masks.** Sliding layers (`sliding_window_pattern[il]` true): key `k` is visible to query `q` iff `q - k < 513` (`llama-hparams.h` 571 to 575, `LLAMA_SWA_TYPE_STANDARD`: masked when `p1 - p0 >= n_swa`). Full layers: causal, no window. The RoPE base is the same on both layer types (`flint.cpp` 73 to 81).
5. **Dense FFN.** `down(silu(gate(x)) * up(x))`, width 6144, no bias.
6. **MoE router.** `logits = ffn_gate_inp (BF16) . x` (256). `scores = sigmoid(logits)`. Top-6 by score. No selection bias (`ffn_exp_probs_b` is `TENSOR_NOT_REQUIRED` and absent here). Weights are the selected scores divided by their sum (`expert_weights_norm`), times 1.0. Expert FFN: `down_e(silu(gate_e(x)) * up_e(x))`, width 512.
7. **Shared expert.** `down_sh(silu(gate_sh(x)) * up_sh(x))`, width 1024, added to the routed sum (`flint.cpp` 164 to 174).
8. **Residuals.** `ffn_inp = attn_out + x`; `x_out = ffn_out + ffn_inp`.
9. **Output.** `RMS(x) * output_norm`, then `output.weight` (not tied to `token_embd`).
10. **Tokenizer.** `pre` = `flint` maps to `LLAMA_VOCAB_PRE_TYPE_FLINT` (`llama-vocab.cpp` 2453, regexes at 286 to 290). Port the regex list exactly. Probe ids must equal `[630, 6963, 297, 9865, 332]`.
11. **Not used.** The `*_s` scale tensors (the `TAG_MOE_AMAX_SCALE` path) do not exist in this GGUF. The reference checks them as optional, so they are not handled here.

## What OpenTail already has, and what is missing

- Present: per-layer NoRoPE in several families (`FamilyModelSemantics`, `Llama4Architecture`, `JambaArchitecture`); a sliding-window pattern in `FamilyModelSemantics`; a dense leading block and shared experts (ernie4_5-moe, deepseek-style paths); QK RMS norm (qwen3, gemma); the gpt-oss `SoftmaxWithSink`; a sigmoid MoE branch in `ForwardPass.Moe.cs` (today tied to Llama-4 weighting; the bailingmoe2 path needs the bias-free routing variant check).
- Missing: **sinks in the generic CPU attention** (`ForwardPass*.cs` has no sink path; sinks exist only in `GptOssForwardPass`). Missing too: the flint pre-tokenizer, the descriptor, and sigmoid routing with normalised top-k and no bias, if the current branch does not already cover it.

## Step 6 design: attention sinks in the generic CPU path (2026-11-29)

Read-only survey of `src/OpenTail.Stingray.Engine/ForwardPass.Attention.cs` before any edit:

- Softmax sites that a flint layer can reach: `ComputeBatchedCausalAttention` (line 13, materialised, full causal, no window argument), `PrefillCoreAttention` materialised branch (lines 300 to 308, windowed through `AttnStart`), its BF16 variant (line 444 to 452), and the single-token `Attention` (line 1091 to 1195).
- Flash-64 (line 172) and the register-values path (line 229) use online softmax with no sink term. They must refuse when a layer has sinks.
- Sliding window: `AttnStart(endSeq, 513)` keeps keys with `q - k <= 512`, which equals llama's standard SWA (`p1 - p0 >= n_swa` masked). No change needed.

Contract for the change:
1. A layer may carry an optional sink array (`attn_sinks.weight`, F32, one value per query head). Absent means today's behaviour exactly.
2. When present, each query head's softmax is `max' = max(max(scores), sink)`; numerators `exp(s - max')`; denominator adds `exp(sink - max')`; the sink has no V row. This is the ggml contract (`ops.cpp` 5541 to 5551) and the same as `GptOssGraph.SoftmaxWithSink` (`GptOssAlpha.cs` 153).
3. Null sink keeps the existing `SimdKernels.SoftmaxInPlace` call, so other families' output and speed are unchanged (one null check per head).
4. Flash-64 and the register-values path are disabled for layers with sinks, so no path silently drops the sink term.
5. Loader: read `blk.N.attn_sinks.weight` when present; families without it are unaffected.

Tests (step 6 deliverable): a hand-computed softmax-with-sink vector; a generic-attention check that a sink of minus infinity equals no sink, and a very large sink drives key weights to zero; mutants: sink dropped from the denominator, and sink added to the V sum.

## Steps

- [~] 10. Golden: capture the reference on the slice, prompt `The capital of France is`, 16 greedy tokens, teacher-forced. Record Exact, NearTie or Diverged with margins. Run 2026-11-29: `stingray capture-golden` with the pinned 36d818e16 `llama-server` and `llama-tokenize` (the tool's default is the b10306 tree, so the paths are given explicitly); slice SHA-256 `dcf0b49f453b52f6165df422a4ec5b9e90e750f2b9b1879959d4297c494b4e1d`; prompt ids `[630, 6963, 297, 9865, 332]`, equal to ours. `stingray admit-arch --golden`: **PASS (NearTie), 14 of 16 matched, 10 confident (need 8).** Mismatch @2: expected 104378, ours 54536, gap 0.416, reference margin 0.31. Mismatch @10: expected 110960, ours 71444, gap 2.988, reference margin 0.146. Stepwise and prefill agree (max |diff| 0). The golden is kept in the scratchpad and not committed: it belongs with the descriptor only once the verdict is understood. Verdict caveat, read in `Engine/Verification/GoldenParityRunner.cs` 198: a mismatch is a near-tie when its gap is at most 0.02, or when the reference margin is below 1.5 logits. So @10 counts as a near-tie although our top token is 2.99 logits above the reference's token; that is the owner's open NearTie decision, and it is not a float tie. Next: routing parity on the slice, to see whether an expert flip at @2 or @10 explains the gap.

- Found in step 7 (shared sigmoid path, not flint): (a) llama normalises the weights when `n_expert_used == 1` too (the sum is 1, so the weight is 1); OpenTail's `NormalizeMoeTopKWeights && k > 1` leaves it at the raw sigmoid. Owner decision: fix in the shared path with a k=1 test, or keep. (b) llama skips the weights scale when it is 0; OpenTail multiplies by 0. flint has scale 1.0, so neither affects this port.

## Open items

- The slice verifies the code path, not answer quality. Full-model verification is step 12.
- Quant provenance is third-party (Unsloth). Record the revision; no official GGUF exists.
- If the golden reads NearTie, the owner's near-tie policy decides admission (see the wave plan's owner decisions).

## Log

- 2026-11-28: plan opened. Steps 1 to 4 done. Slice and reference evidence above. No code changed.
- 2026-11-29 (loop pass): step 5 done. The first CJK test missed a mutant: the final alternation already matches CJK letters (category Lo), so a CJK run stays whole on its own. The case that separates a CJK run from a following Latin word (`漢字abc`) is what needs the CJK stage, and that case is now in the tests.
- 2026-11-29 (routing investigation, step 10): the 16-token golden's position-2 and position-10 disagreements come from an earlier drift, not from the router. What was measured (scratch tools, not in the repo):
  - Reference routing (`ffn_moe_logits`, `ffn_moe_argsort`, `ffn_moe_weights_norm`, layers 2 to 4, 22 positions) against OpenTail's router inputs and choices, matched by logits: selections agree at most positions; flips occur where the top-6 scores are near-tied (weights differ by 1e-3 to 2e-2). The raw router logits already differ at position 0 (0.03 to 0.15), so the hidden state is the source.
  - Sink formula: the reference's token-0 attention ratio (kqv / V) matches exp(s) / (exp(s) + exp(sink)) to 1e-5 on all 32 heads, with s = (RMS-normed Q . RMS-normed K) / sqrt(128) and the slice's attn_sinks. The earlier mismatch was the dump: `Qcur` / `Kcur` are emitted before flint's q/k norm and RoPE, so the first occurrence is pre-norm.
  - Layer 0 attention: OpenTail's pre-projection attention output matches the reference's Q8 path to 5e-4 (positions 0 to 3). The F16 reference differs from its own Q8 path by 4e-3 at the same stage, so the F16 file is not a clean yardstick here.
  - Layer 0 dense block (6144-wide SiLU FFN, no routing): OpenTail's output differs from the reference's Q8 path by 6.7e-3 relative, the first real discrepancy after attention. The reference's Q8 and F16 differ by 1.1e-2 at the same stage, so the reference's own activation quantisation is large for this model.
  - The reference's Q8 and F16 paths differ by 2e-2 to 4e-2 per layer, so the NearTie verdict at position 10 may be largely quantisation noise amplified through six layers. That is the owner's decision; no change is made here.
  - Next: instrument OpenTail's dense gate, up and SwiGLU (temporary StageCapture points) and compare with the reference Q8 dumps `ffn_gate_0`, `ffn_up_0`, `ffn_swiglu_0`. Tools: `scratchpad/compare_flint_routing.py`, `sink_formula_normed.py`, `ZzFlintStagesTmp.cs` (untracked, not for commit), and an F16 slice at `H:/_models/flint-slice-l6-e32/flint-slice-l6-e32-f16.gguf` (requantised with the 36d818e16 `llama-quantize`; built in the reference's `build-cpu-evalcb`, OpenBLAS off).
- 2026-11-29 (F16 golden, dense block, step 10): the engine matches the reference on the F16 slice exactly. Golden: `llama-server` 36d818e16 on `flint-slice-l6-e32-f16.gguf` (the Q8_0 slice requantised to F16 by the 36d818e16 `llama-quantize`, built in the existing Release tree with OpenBLAS off), same prompt and hyperparameter guards. `stingray admit-arch`: **PASS (Exact), 16 of 16 matched, 11 confident (need 8)**; stepwise and prefill agree (max |diff| 0). The reference's own Q8 and F16 continuations already differ from the seventh token. So the Q8 NearTie (14 of 16) comes from the reference's activation quantisation on the Q8 path, which OpenTail's full-precision arithmetic does not reproduce. This is evidence for the owner's NearTie decision; no change to the verdict is made here.
  - Dense block instrumentation (temporary StageCapture points, removed): the FFN input, gate, up and SwiGLU outputs of layers 0 and 1 are each as far from the reference's F16 path as the reference's Q8 path is. The FFN shows no isolated error; its error is inherited from the attention residual. Layer 1's FFN input already differs by 3e-2 at position 0.
  - The F16 golden stays out of the repository: `Goldens/` holds only admitted families, and `GoldenParityTests` would run a NotAdmitted family's golden. It is kept in the scratchpad (`flint-f16.golden.json`, no machine paths).
  - Step 11 (mutants on the F16 golden, each must diverge): sinks off, sliding window off, RoPE on the no-RoPE layers, softmax instead of sigmoid, normalisation off, shared expert off. Not run yet.
