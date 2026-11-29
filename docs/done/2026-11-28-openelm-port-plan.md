# OpenELM (`openelm`) port plan (2026-11-28)

Status: **Admitted 2026-11-28** for CPU text generation on the Q8_0 checkpoint below. Golden exact on both recorded cases (llama.cpp 36d818e16), the four mutants each diverge, and the named test passes on the real weights. Timed runs: see the STATUS row.

Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/openelm.cpp` (160 lines); RoPE group: `src/llama-model.cpp` (GPTNEOX group, returns `LLAMA_ROPE_TYPE_NEOX`).

## Checkpoint

- `mradermacher/OpenELM-270M-GGUF` at revision `a7c55ba8e1c93d4b1cea941650721dd70f3735d0`, file `OpenELM-270M.Q8_0.gguf` (289 MB, SHA-256 `1f8701d37b90...` verified).
- Local copy: `E:\_models\openelm-270m-q8`.

## Metadata and layout (`list-metadata`, `list-tensors`, and the engine's per-layer values from a trace)

- 16 blocks, embedding 1280, vocab 32000, context 2048, RoPE dimension 64, freq base 10000, RMS epsilon 1e-6, tokenizer `llama` (SentencePiece), pre `default`. Head dimension 64 (`attention.key_length`).
- Per-layer arrays: `attention.head_count` (query heads), `attention.head_count_kv` (KV heads), `feed_forward_length` (FFN width).
- Query heads: 12 (layers 0 to 4), 16 (layers 5 to 11), 20 (layers 12 to 15). KV heads: 3, 4, 5 on the same three bands. The fused `attn_qkv` row count is `(nh + 2*nkv) * 64` per layer: 1152, 1536, 1920.
- FFN width: 768, 1024, 1280, 1536, 1792, 2048, 2560, 2816, 3072, 3328, 3584, 3840, 4352, 4608, 4864, 5120 (one per layer).
- No bias tensors. No `output.weight` (tied to `token_embd`). QK norms present (`attn_q_norm`, `attn_k_norm`, each 64).

Correction (2026-11-28, found while debugging): an earlier draft of this plan said the KV head count was constant at 3 and the query heads 12/18/24. Both were misreadings: the row counts are totals (`nh + 2*nkv`), not query heads. The values above come from the engine's own per-layer trace.

## Contracts this must satisfy (from `openelm.cpp`)

- Embedding `tok_embd`; no embedding norm; no position embedding.
- Each layer: `attn_norm` RMSNorm; `attn_qkv` fused as Q rows (`nh * 64`), then K rows (`nkv * 64`), then V rows (`nkv * 64`), contiguous; Q and K each normalised by an RMSNorm over the head dimension (`attn_q_norm`, `attn_k_norm`, 64 long, shared across heads); NeoX RoPE on Q and K; attention with scale `1/sqrt(64)`, GQA (the layer's query heads over its KV heads); `attn_output` (`nh * 64` to 1280); residual.
- FFN: `ffn_norm` RMSNorm; SiLU-gated FFN with the layer's own width (`ffn_gate`, `ffn_up` to the layer width; `ffn_down` back to 1280); residual.
- Output: `output_norm` RMSNorm; tied output.

## Design (as built)

- **Descriptor owns the per-layer semantics** (`OpenElmArchitecture.cs`): `NumHeads` and `NumKvHeads` are the per-layer maxima (buffer sizes); `LayerNumHeads`, `LayerKvHeads` and `LayerIntermediateDim` carry each layer's value; `IntermediateDim` is the maximum; `UsesNeoxRope`. The generic `ModelGraph` reader is unchanged for every other family (an earlier version changed it for all array-valued FFN widths; moved into the descriptor on 2026-11-28).
- **Fused QKV split** (`ForwardPass.cs`, the `attn_qkv` branch and the bias branch): the Q and K/V slice sizes use the layer's own head counts. Before this fix they used the model-level maxima, which reads past the tensor for every layer below the maximum (the cause of the crash below).
- **Per-token decode** (`ForwardPass.Decode.cs`): `_intermDim` is set to the layer's width at the top of each layer. The K/V scratch is zeroed and the full cache width (`KvDim`) is appended when `LayerKvHeads` is set (the same contract as per-layer head_dim); `PagedKvCache.Append` requires the full width, and its rows are packed with a zero tail.
- **Batched prefill is off** when `LayerIntermediateDim` is set (`ForwardPass.ShortConv.cs`, `RecurrentBatchedPrefillApplies`): the batched trunk uses one width for every layer. Prefill runs token by token.
- `UsesNeoxRope` (the reference's NEOX group). The model graph already lists `openelm` in its NeoX switch, so the flag is redundant and kept for the family declaration.

## Bugs found on the way (2026-11-28)

1. **Bypass output repeated two tokens** (3252, 19128) on "The capital of France is". The engine used 5 KV heads for every layer (the maximum, with no per-layer array set), where the GGUF has 3, 4 or 5 per layer; the fused split therefore misread every layer below the maximum.
2. **`AccessViolationException` at context 768 and above** (not at 512; not sequence-length dependent: the 6-token France prompt also crashed at 1024). Root cause: the fused QKV split used the model-level counts (20 query, 5 KV) for every layer, so layers below the maximum read K and V from the next layer's data. Fixed by the per-layer split.
4. **The default CLI plan picked the Vulkan dense pass** (this machine has an integrated AMD GPU, and `CommonForwardPassFactory` sends dense models there when Vulkan is present). `GpuForwardPass.UploadWeightRows` threw `ArgumentOutOfRangeException` for this checkpoint, because the GPU dense pass has one feed-forward width per model. Fixed in the planner (`ModelDescription.CpuOnlyReasonFor`), the same mechanism the Gemma 4 parallel MoE uses; the golden is CPU, so this does not change the verified path.
3. **`ArgumentOutOfRangeException` in `PagedKvCache.WriteKv`** after fix 2: the decode path appended the layer's narrow K/V width, and the writer requires the full row. Fixed by zeroing the K/V scratch and appending `KvDim` when `LayerKvHeads` is set.

## Steps

- [x] 1. Read `openelm.cpp` and the RoPE group (2026-11-28).
- [x] 2. Scout (remote) of `mradermacher/OpenELM-270M-GGUF`; revision and Q8_0 size recorded.
- [x] 3. Q8_0 download (289 MB), SHA-256 verified; metadata and tensors read (see above).
- [x] 4. Engine: per-layer FFN width, per-layer KV heads, fused-split fix, zeroed full-width append, batched prefill off (see Design and Bugs).
- [x] 5. Descriptor `OpenElmArchitecture`; bypass runs and produces coherent text (France: "the city of Paris, and the …").
- [x] 6. Golden from llama-server 36d818e16 (CPU, `-c 1024`, greedy, teacher-forced): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens). `admit-arch --golden`: `openelm: PASS (Exact)`, Harwick 32/32, France 16/16, stepwise-vs-prefill max |diff| 0. Golden: `tests/OpenTail.Stingray.Tests.ForwardPass/Goldens/openelm.golden.json`.
- [x] 7. Mutants on the named test (`GoldenParityTests.OpenElm_Q8_GoldenMatchesTheRecordedReference`, heavy, real weights). Each one must fail:
  - M1: model-level KV count in the fused split (the bug in fix 2): **Diverged**, 0/32 and 0/16.
  - M2: layer 0's FFN width for every layer: **Diverged**, 1/32 and 0/16.
  - M3: `UsesNeoxRope = false` in the descriptor: **no change** (Exact). An equivalent mutant: the model graph's NeoX switch already sets the flag, so the descriptor flag is redundant. Not a test gap; recorded here.
  - M3′: `IsNeoxRope = false` in the descriptor's semantics (NORM rope): **Diverged**, 2/32 and 9/16.
  - M4: QK RMSNorm skipped for layers with per-layer heads: **Diverged**, 0/32 and 0/16.
  The source is restored after each mutant; `grep MUTANT` finds nothing.
- [x] 8. Tokenizer: `GoldenParityTests.Golden_TokenizerAgreesWithTheOracle` (all 36 rows, 2026-11-28 13:02): 36 total, 0 failed, 2 skipped (falcon-h1 and smollm2 have no oracle-tokenized prompt); the OpenELM row is not skipped, so it ran and passed (both cases' ids match `llama-tokenize`).
- [x] 9. Admission: descriptor `Admitted` (`StatusAnchor` "OpenELM (`openelm`)", `EvidenceDoc` docs/STATUS.md); STATUS row; admitted-set snapshot in `ArchitectureDescriptorContractTests`.
- [x] 10. Core baselines: `ArchitectureFacts.txt` regenerated (one new row, `openelm`) and `ArchitectureLiterals.txt` `ModelGraph.cs` 2 to 3. The 3rd literal is the existing `"openelm"` in the NeoX list (`ModelGraph.cs` line ~839), counted because the family is now registered (the falcon-h1 precedent: registration makes an existing literal count; no new code literal). `ArchitectureCapabilitiesBaselineTests` 14 of 14. Full `Tests.Core` (2026-11-28, 12:50): 1710 total, 0 failed, 63 skipped (checkpoints absent, each skip names its file), exit 0.
- [x] 11. Timed runs (CPU, `stingray` CLI through the planner, three runs each, 128 new tokens, `STINGRAY_RAW_PROMPT=1`): decode 112.5 tokens/s median (111.4, 112.7, 112.5); prefill 73.6 tokens/s median on the 6-token prompt (72.7, 74.3, 73.6). The first attempt did not run: the CLI binary was stale (it still carried the NotAdmitted descriptor), and after rebuilding, the default plan picked the Vulkan dense pass, which failed while uploading the weights (Bug 4 below). Those timings are from the rebuilt CLI with the fix.
- [x] 12. Planner rule (Bug 4): `ModelDescription.CpuOnlyReasonFor` sets the CPU-only reason for a model with per-layer feed-forward widths. Test `PerLayerFeedForwardPlanningTests.OpenElm_PlansCpuOnly_BecauseItsFeedForwardWidthVariesByLayer` (real checkpoint, skipped loudly when absent): passes; mutant P1 (the rule returns null) makes it fail (`Failed: 1`); restored, passes. `ModelDescriptionTests` (8 of 8) and `ExecutionPlannerTests` (29 of 29) pass.

## Open items

- Other OpenELM sizes (450M, 1.1B, 3B) and other quantisations: not verified.
- Contexts above 2048: not verified.

## Log

- 2026-11-28: plan opened. Steps 1 to 5 done.
- 2026-11-28: golden captured and verified Exact; the per-layer KV and fused-split bugs found and fixed (Bugs 1 to 3); mutants M1 to M4 run (M3 was an equivalent mutant, recorded); descriptor admitted; STATUS row and snapshot added.
- 2026-11-28 (class run, partial): the full `GoldenParityTests` class run was stopped at about 12:44 by the loop: free RAM had fallen to 0.5 GB while a large golden (ERNIE 21B class) ran with a 41.8 GB working set. Rows reported before the stop: `afmoe` PASS (NearTie, its recorded verdict), `arcee` PASS (Exact), `bloom` PASS (Exact), `ernie4_5-moe` PASS (Exact). The remaining goldens were not run in the class; the engine changes are gated on per-layer arrays (only OpenELM and Gemma 4 set them, and Gemma 4 already takes the same path through `_layerHeadDim`), so the class run was a belt-and-braces check.
- 2026-11-28 (final checks, 13:02): named test `OpenElm_Q8_GoldenMatchesTheRecordedReference` PASS on the final build (Exact, 32/32 and 16/16, 6.4 s); tokenizer theory 36 rows, 0 failed, OpenELM not skipped; full `Tests.Core` 1710 passed, 0 failed, 63 skipped.
