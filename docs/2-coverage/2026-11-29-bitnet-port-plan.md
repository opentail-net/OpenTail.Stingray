# BitNet (`bitnet`) port plan (2026-11-29)

Status: **NotAdmitted** (CLAUDE.md rule 14). The checkpoint is downloaded and inspected, and the reference graph is read. The engine port is not written yet, and there is no golden.

Reference: llama.cpp 36d818e16 (`examples/llama.cpp/llama.cpp`, git-ignored, present on this machine only). Source files: `src/models/bitnet.cpp` (159 lines), `src/llama-model.cpp` (the RoPE-type switch, `llama_model_rope_type`), `src/llama-graph.cpp` (`build_norm`, `build_lora_mm`), `src/llama-graph.h` (`build_inp_embd`).

## Checkpoint

- Repo `mradermacher/bitnet_b1_58-large-GGUF`, revision `24e25d406a8c`, file `bitnet_b1_58-large.f16.gguf`. 1,458,846,848 bytes (1.36 GiB).
- SHA-256 `859ad94e52428061fae604202c7c1c429e1df8ba59d388ab80005fe94f4896e5` (verified by `stingray pull`, 2026-11-29).
- Local: `H:\_models\bitnet_b1_58-large\bitnet_b1_58-large.f16.gguf`. Chosen over `models\` on C: because C: had 9.2 GiB free; H: had 40 GiB and holds the other `_models` folders that the tests read. Assumption: the blanket download authorisation for `models/_models/` covers this location, since it is the same convention. Recorded here, not raised.
- Licence (scout): MIT. Not raised further (owner rule).
- Scout, remote, 2026-11-29, budget 40 GiB: architecture `bitnet`. The sibling quants (Q8_0 to Q2_K) are refused only because `bitnet` is not in the registry. The f16 file is the checkpoint of record.
- Metadata (`list-metadata`): `general.architecture` bitnet; `block_count` 24; `embedding_length` 1536; `feed_forward_length` 4096; `attention.head_count` 16 and `head_count_kv` 16 (multi-head, no GQA); `attention.layer_norm_rms_epsilon` 1e-5; `rope.freq_base` 10000; `rope.scaling.type` linear with factor 1; `context_length` 2048; `vocab_size` 32002; `tokenizer.ggml.model` llama (SentencePiece), `pre` default; `bos` 1, `eos` 2, `add_bos` true, `add_eos` false. No `rope.dimension_count` key.
- Tensors (`list-tensors`, 266): weights F16; norms F32. `token_embd.weight` [1536, 32002]; `output_norm.weight` [1536]; no `output.weight` (the head is tied to `token_embd`). Per block: `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output` (all [1536, 1536]), `attn_sub_norm` [1536], `ffn_norm`, `ffn_gate` and `ffn_up` ([1536, 4096]), `ffn_down` ([4096, 1536]), `ffn_sub_norm` [4096]. No bias tensors. No `.scale` tensors: the reference's `scale` slots are `TENSOR_NOT_REQUIRED`, and none exist in this file.
- The reference graph does no ternary or weight quantisation, so this float file is run as float arithmetic. The port is float arithmetic on F16 weights.

## Contracts this must satisfy (reference 36d818e16)

Each row is one step of `llama_model_bitnet::graph` in `src/models/bitnet.cpp`, or a fact the graph depends on.

| # | Step | Reference | What the port must do |
|---|---|---|---|
| 1 | Embedding | `build_inp_embd(model.tok_embd)`, `tok_scale` defaults to 1.0 (`llama-graph.h` 1313) | rows of `token_embd`, no scaling |
| 2 | Attention input norm | `build_norm(..., attn_norm, LLM_NORM_RMS)`, eps from `layer_norm_rms_epsilon` | RMSNorm: x / sqrt(mean(x²) + eps) times the weight; no bias, no offset |
| 3 | QKV | `build_qkv` with separate `attn_q`, `attn_k`, `attn_v`; `n_head_kv` 16 so `n_embd_gqa` = 1536 | three [1536, 1536] projections, no bias |
| 4 | RoPE | `llama_model_rope_type`: BITNET is in the case group that returns `LLAMA_ROPE_TYPE_NEOX` (`llama-model.cpp` line 4039) | NEOX (rotate-half) on Q and K: pairs (i, i+48) with n_rot 96; freq_base 10000; freq scale 1 (factor 1). `n_rot` defaults to `n_embd_head_k` = 96 (line 1724) |
| 5 | Attention | `build_attn(..., 1.0f/sqrtf(n_embd_head), il)`; no softcap, no ALiBi | causal softmax(QKᵀ / sqrt(96)) V; no sliding window (`n_swa` stays 0 for this arch); no logit cap |
| 6 | **Attention sub-norm** | `build_norm(cur, attn_sub_norm, LLM_NORM_RMS)` on the attention output, **before** `wo` | RMSNorm of width 1536 on the context, then `attn_output` |
| 7 | Output projection and residual | `build_lora_mm(wo, cur, wo_s)` (no `wo_s`, no bias); `ffn_inp = cur + inpSA` | `attn_output` with no bias; residual add |
| 8 | FFN input norm | `build_norm(ffn_inp, ffn_norm, LLM_NORM_RMS)` | RMSNorm, width 1536 |
| 9 | Gated FFN | `build_ffn(..., ffn_up, ffn_gate, LLM_FFN_SILU, LLM_FFN_PAR)`, no biases, no `down` in this call | `act = silu(gate(x)) * up(x)`, width 4096 |
| 10 | **FFN sub-norm** | `build_norm(cur, ffn_sub_norm, LLM_NORM_RMS)` on `act`, **before** `down` | RMSNorm of width 4096 on the gated product, then `ffn_down` |
| 11 | Down and residual | `build_lora_mm(ffn_down, ...)`; `l_out = cur + ffn_inp` | `ffn_down` with no bias; residual add |
| 12 | Final norm and head | `build_norm(cur, output_norm, LLM_NORM_RMS, -1)`; `build_lora_mm(model.tok_embd, cur)` | RMSNorm, then logits = `token_embd` · x (tied; no bias) |
| 13 | KV cache | standard multi-head cache; keys stored after RoPE | per-layer K (post-RoPE) and V cache |

Items 6 and 10 are the only non-standard operations. The engine's existing `_postAttnNorm` and `_postFfwNorm` (`src/OpenTail.Stingray.Engine/ForwardPass.cs`, about line 400) apply after `wo` and `down` on the sub-layer output, so they cannot express the sub-norms, which sit inside the sub-layer. For this reason the port is a standalone forward pass, not a flag on the shared dense path.

## Engine design

- **Descriptor** `BitNetArchitecture` (`Id` `bitnet`, `Status` NotAdmitted, `RefusalReason` set, `EvidenceDoc` this plan). `CreateForwardPass` points at the new pass. Registered in `BuiltInArchitectures.cs`. The facts baseline (`ArchitectureFacts.txt`) is regenerated.
- **Forward pass** `BitNetForwardPass : IForwardPass` (`src/OpenTail.Stingray.Engine/BitNetForwardPass.cs`). Token-at-a-time. `Prefill` loops `Forward`. Required members: `Forward`, `Prefill`, `TruncateTo`, `VocabSize`, `MaxSeqLen`, `ResetCache`. The KV cache is a float array per layer, grown with the sequence.
- **Kernels**: first version uses the existing CPU matrix-vector path for F16 weights and the existing RMSNorm and RoPE primitives where they fit. No new kernels until the golden passes.
- **Backends**: CPU only. `SupportedBackends` is set to the CPU backend, and `BackendLimitation` says the sub-norms exist only in this CPU pass.

## Mutants (each must change the verdict)

- M1: skip item 6 (no attention sub-norm).
- M2: skip item 10 (no FFN sub-norm).
- M3: NORM (interleaved) RoPE instead of NEOX (item 4).
- M4: attention scale 1 instead of 1/sqrt(96) (item 5).

## Steps

- [x] 1. Read `bitnet.cpp`, the RoPE-type switch, `build_norm`, `build_lora_mm` and `build_inp_embd` (2026-11-29). Contracts above.
- [x] 2. Scout, remote (2026-11-29): architecture `bitnet`, MIT, quant set listed, no weights downloaded for the scout.
- [x] 3. Download of the f16 file to `H:\_models\bitnet_b1_58-large` (1.36 GiB), SHA-256 verified.
- [x] 4. Metadata and tensors read (above). No `.scale` tensors; tied head.
- [x] 5. Descriptor (NotAdmitted, CPU only) registered (`Architectures/BitNetArchitecture.cs`, `BuiltInArchitectures.cs`). Done 2026-11-29: `UsesNeoxRope = true` (the resolver sets NEOX from it, and the GGUF has no `rope.is_neox` override). `ArchitectureFacts.txt` regenerated with `STINGRAY_UPDATE_BASELINE=1` for the ratchet class: one new row, `bitnet|NotAdmitted|Dense|Cpu|...|neox=True`. `"bitnet"` removed from the by-name NEOX table in `ModelGraph.cs` (now descriptor-owned), so `ArchitectureLiterals.txt` is unchanged from HEAD.
- [x] 6. `BitNetForwardPass` implementing contracts 1 to 13 (`Architectures/BitNetForwardPass.cs`, standalone CPU pass, float KV cache, token at a time). Done 2026-11-29: Release build of the CLI with 0 warnings and 0 errors. Not yet verified: the golden (step 8) and the synthetic test (step 7).
- [x] 7. Fast synthetic test (`Tests.ForwardPass.Fast/BitNetSyntheticTests.cs`, 5 tests, 2026-11-29): a two-layer GGUF with random weights and random norm weights (F32, and F16 matrices as in the checkpoint), compared at every position with an independent float64 oracle written from the reference contract; also Prefill, TruncateTo, and the cache bound. The synthetic GGUF has no tokenizer, so it tests the forward pass only. 5 of 5 pass, 0.2 s. Heavy-free: runs on any machine.
- [x] 8. Golden (done 2026-11-29): llama-server 36d818e16 (build 12727, CPU, `-t 4 -c 1024`) on the f16 file, the Harwick passage (32 tokens) and "The capital of France is" (16 tokens), teacher-forced; `Goldens/bitnet.golden.json`; `admit-arch --golden`: **PASS (Exact)**, harwick-history 32/32, france-capital 16/16, stepwise-vs-prefill max |diff| 0. The first verdict (Diverged at the first position) was the verifier running the dense pass; see the log. Fixed by the descriptor hook `CreateGoldenPass`.
- [x] 9. Mutants M1 to M4 on the golden, each must change the verdict (done 2026-11-29; each mutant was applied to a copy of the pass, the CLI rebuilt, and `admit-arch --golden` run; the pass was restored from the saved copy after each one). Verdicts against the committed PASS (Exact, 32/32 and 16/16): M1 no attention sub-norm: Diverged, harwick 2/32, france 3/16. M2 no FFN sub-norm: Diverged, harwick 0/32, france 0/16. M3 NORM (interleaved) RoPE instead of NEOX: Diverged, harwick 3/32, france NearTie 10/16. M4 attention scale 1: Diverged, harwick 27/32, france NearTie 8/16. All four change the verdict, so the golden detects each contract element. Afterwards the CLI was rebuilt from the committed source and the golden re-run (see the log).
- [ ] 10. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` row for `bitnet` passes.
- [x] 11. Timed CPU runs (done 2026-11-29; `scratchpad/bitnet-timing.ps1`, the final binary, one warm-up then three timed runs each, 32 greedy tokens, the harwick passage of 174 prompt tokens, raw prompt, CPU). Ours (`stingray`, default threads = the physical count, 8): prefill median 21.90 t/s (21.60, 21.90, 22.10); decode median 20.10 t/s (19.90, 20.10, 20.10). llama-server 36d818e16 (`-t 8`, `cache_prompt` false): prefill median 375.53 t/s (375.53, 343.45, 382.11); decode median 27.91 t/s (26.83, 27.93, 27.91). So prefill is about 17 times slower and decode about 1.4 times slower. Cause of the prefill gap: the pass feeds the prompt one token at a time through the dequantising F16 mat-vec, with no batched GEMM; that is the step 13 work. Threads: 8 physical cores on the Ryzen 7 5700G on both sides.
- [x] 12. Admission (done 2026-11-29). Descriptor Admitted (`StatusAnchor` `BitNet b1.58 (`bitnet`)`, `CreateForwardPass`; the refusal reason removed); STATUS row with the verified figures and the perf gap stated; the takeaways row moved out; `ArchitectureFacts.txt` regenerated (the only change is the bitnet status). Checks: Core ArchitectureCapabilitiesBaselineTests 14 of 14, ArchitectureDocsContractTests 4 of 4, StatusMatrixCitationTests 2 of 2, DocumentationLinkTests 3 of 3; Cli ProductSurfaceContractTests 10 of 10, CatalogGuardTests 14 of 14, PullCommandListingTests 10 of 10. The admitted CLI loads and runs the model with `STINGRAY_DIAGNOSTIC_ALLOW_UNSUPPORTED_ARCH` unset (short check: prefill 6 tokens, decode 8 tokens). Not changed: the README and the model catalogues (a follow-up, not a test gate).
- [ ] 13. Performance and DRY passes (CLAUDE.md rule 7) before the port counts as finished. Perf round 1 and the DRY check (13b) are done; the remaining prefill and decode gaps are open.
  - 13a. Performance, round 1 (done 2026-11-29). Batched prefill: a packed F32 copy of each projection (exact from F16) through the packed GEMM for multi-token calls; the F16 mat-vec stays for single-token decode. An F32 copy for decode as well was measured first and rejected: decode fell from 19.50 to 11.95 t/s, because decode reads every weight once per token and F32 reads twice the bytes. Alternating A/B in one session, four runs each (base = the committed build; new = the hybrid): prefill 21.50 to 114.75 t/s (base runs 21.3 to 21.9; new 112.6 to 117.9); decode 19.60 to 19.30 t/s (base 19.5 to 19.6; new 18.8 to 19.4). Same-session reference (bitnet-timing.ps1, llama-server 36d818e16 with -t 8): prefill 114.20 t/s (runs 112.7 to 115.2) against 373.48 t/s (372.81 to 379.44); decode 18.90 t/s (18.80 to 18.90) against 27.96 t/s (27.96 to 27.99). Golden still Exact (32/32, 16/16); synthetic oracle 5 of 5. Memory: about 2.8 GB more for the packed copies. Open: the prefill gap (3.3 times) and the decode gap (1.5 times). Next: the DRY pass.
  - 13b. DRY check (done 2026-11-29). Within the BitNet pipeline nothing is duplicated: one NEOX rope, one SiLU, one set of GGUF loaders, and the test file keeps its own float64 oracle by design. Across the engine the NEOX rope is implemented in eight places with different signatures (BitNet, DeepSeek32, DeepSeek4, DSparkDraft, GemmaEmbedding, ModernBert, ForwardPass.Decode, GptOss). Consolidating them into one primitive touches those families and needs their goldens, so it is a separate item for docs/4-performance, not a BitNet change.
  - 13c. Rejected experiments (2026-11-29; reverted, not kept; rule 7).
    - F32 weights for decode as well as prefill: decode fell from 19.50 to 11.95 t/s (decode reads every weight once per token; F32 reads twice the bytes).
    - A fused F16 decode kernel with the half-to-float conversion in AVX2 integer and float operations (the conversion is exact for every bit pattern: checked against the scalar HalfConv for all 65,536 patterns, and the kernel against a float64 reference; the golden stayed Exact). Alternating runs, four each: decode 18.85 to 15.45 t/s, about 18 percent slower; prefill unchanged, as expected. Reverted, and the two files deleted.
    - The hardware F16C intrinsic: there is no F16C class in the .NET 10 reference assembly (checked in Microsoft.NETCore.App.Ref/10.0.15), so the conversion cannot use it through the public API.
    - Noise calibration: an alternating A/B of the identical binary against itself gave decode 19.30 and 18.85 t/s, so run-to-run decode noise is about 2 percent. The decode differences recorded above (the hybrid's 1.5 percent; the timing runs' 18.90 and 19.60) are inside that noise. Prefill differences are far outside it.

## Open questions

- The checkpoint of record is the f16 file. The quantised siblings are not planned.
- The reference's behaviour on this file is float arithmetic; the golden will show whether our float path agrees. If it does not, check the reference before changing code (rule 8).

- 2026-11-29 (iteration 14): the fused F16 decode kernel was reverted (decode 18.85 to 15.45 t/s, slower), the pass and the synthetic test were restored from HEAD, and the CLI was rebuilt from HEAD. The first attempt used an F16C class that is not in .NET 10; the second used AVX2 integer conversion (step 13c).
- 2026-11-29 (iteration 11): perf round 1 (hybrid, step 13a) verified: synthetic 5 of 5, golden Exact, same-session timing against llama-server (prefill 114.20 vs 373.48 t/s; decode 18.90 vs 27.96 t/s). The decode computation is the committed one; the 1.5 to 4 percent difference between alternating runs is recorded, not explained further.
- 2026-11-29 (iteration 6): the final CLI, rebuilt with --no-incremental from the committed source after touching the pass file, gives PASS (Exact): harwick-history 32/32, france-capital 16/16, stepwise-vs-prefill max |diff| 0. The binary used for the timed runs (step 11) is this one.
- 2026-11-29 (iteration 6, build note): restoring the pass after a mutant with Copy-Item kept the file's old timestamp, so the incremental build of the restored source kept the last mutant's binary (the M4 result was reproduced by the 'rebuild'). The mutant verdicts stand: each mutant was written fresh and rebuilt. The final binary is rebuilt with --no-incremental after touching the file, and the golden is re-run on it (see the next log line).
- 2026-11-29 (iteration 7): steps 11 and 12 done. Admitted: the descriptor, the STATUS row, the takeaways row moved out, the facts baseline regenerated. Step 13 (perf and DRY) stays open: prefill is 17 times slower than llama-server and decode 1.4 times; the admission rests on the golden, and the perf gap is stated in the STATUS row.
- 2026-11-29 (iteration 6): mutants M1 to M4 run (step 9); all change the verdict from Exact. The first attempt stopped at M1 on a PowerShell array-flattening bug in the script (no build happened, the pass was restored, it matches HEAD); fixed and re-run. The CLI binary is rebuilt from the committed source and the golden is re-run to confirm the final binary.
- 2026-11-29 (iteration 4): golden verdict PASS (Exact) with the BitNet pass in the harness (`Goldens/bitnet.golden.json`, 32/32 and 16/16). Steps 7 and 8 ticked. Next: the tokenizer row and the heavy golden class (step 10), the mutants M1 to M4 (step 9, script in the scratchpad), then timed runs (step 11).
- 2026-11-29 (iteration 3, golden): the golden was captured against llama-server 36d818e16 (`Goldens/bitnet.golden.json`, two cases: harwick-history 32 tokens, france-capital 16 tokens; both teacher-forced; the reference text is coherent, e.g. " Paris. It is the largest city in the country"). The first `admit-arch --golden` verdict was **Diverged** at the first generated position in both cases. Two findings before the fix: (a) the verifier's `GoldenForwardPassSource` built the generic dense `ForwardPass` for every family except RWKV, so the golden did not run `BitNetForwardPass` at all (the CLI does); (b) the synthetic test (`BitNetSyntheticTests`, 5 tests: every position, F16 storage, Prefill, truncation, cache bound) agrees with an independent float64 oracle, so the pass matches the contract. The fix is an optional `CreateGoldenPass` hook on the descriptor, used by `GoldenForwardPassSource` when set; BitNet sets it to its own pass. The verdict is re-run after that change (see the next entry).
- Harness gap, not fixed here: because of (a), no family with its own forward-pass class (for example Glm5Next, DeepSeek alpha, the hybrid families) has had its golden checked against that class. Each would need a `CreateGoldenPass` of its own before its golden means anything.
## Log

- 2026-11-29: plan opened. Steps 1 to 4 done. Checkpoint in `H:\_models\bitnet_b1_58-large`.
- 2026-11-29 (iteration 3): steps 5 and 6 written and built. Two compile fixes on the way: pointer fields are not allowed in records (CS8908), so `Mat` and `Layer` are plain structs; the loader helpers were renamed so they do not share a name with `Mat`. The full Core suite is running in the background; the golden follows.
