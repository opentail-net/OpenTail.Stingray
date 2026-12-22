# Completed items split from 2026-11-29-bitnet-port-plan.md (2026-12-22)

Finished items moved word for word out of [../2-coverage/2026-11-29-bitnet-port-plan.md](../2-coverage/2026-11-29-bitnet-port-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## Steps

- [x] 1. Read `bitnet.cpp`, the RoPE-type switch, `build_norm`, `build_lora_mm` and `build_inp_embd` (2026-11-29). Contracts above.

- [x] 2. Scout, remote (2026-11-29): architecture `bitnet`, MIT, quant set listed, no weights downloaded for the scout.

- [x] 3. Download of the f16 file to `H:\_models\bitnet_b1_58-large` (1.36 GiB), SHA-256 verified.

- [x] 4. Metadata and tensors read (above). No `.scale` tensors; tied head.

- [x] 5. Descriptor (NotAdmitted, CPU only) registered (`Architectures/BitNetArchitecture.cs`, `BuiltInArchitectures.cs`). Done 2026-11-29: `UsesNeoxRope = true` (the resolver sets NEOX from it, and the GGUF has no `rope.is_neox` override). `ArchitectureFacts.txt` regenerated with `STINGRAY_UPDATE_BASELINE=1` for the ratchet class: one new row, `bitnet|NotAdmitted|Dense|Cpu|...|neox=True`. `"bitnet"` removed from the by-name NEOX table in `ModelGraph.cs` (now descriptor-owned), so `ArchitectureLiterals.txt` is unchanged from HEAD.

- [x] 6. `BitNetForwardPass` implementing contracts 1 to 13 (`Architectures/BitNetForwardPass.cs`, standalone CPU pass, float KV cache, token at a time). Done 2026-11-29: Release build of the CLI with 0 warnings and 0 errors. Not yet verified: the golden (step 8) and the synthetic test (step 7).

- [x] 7. Fast synthetic test (`Tests.ForwardPass.Fast/BitNetSyntheticTests.cs`, 5 tests, 2026-11-29): a two-layer GGUF with random weights and random norm weights (F32, and F16 matrices as in the checkpoint), compared at every position with an independent float64 oracle written from the reference contract; also Prefill, TruncateTo, and the cache bound. The synthetic GGUF has no tokenizer, so it tests the forward pass only. 5 of 5 pass, 0.2 s. Heavy-free: runs on any machine.

- [x] 8. Golden (done 2026-11-29): llama-server 36d818e16 (build 12727, CPU, `-t 4 -c 1024`) on the f16 file, the Harwick passage (32 tokens) and "The capital of France is" (16 tokens), teacher-forced; `Goldens/bitnet.golden.json`; `admit-arch --golden`: **PASS (Exact)**, harwick-history 32/32, france-capital 16/16, stepwise-vs-prefill max |diff| 0. The first verdict (Diverged at the first position) was the verifier running the dense pass; see the log. Fixed by the descriptor hook `CreateGoldenPass`.

- [x] 9. Mutants M1 to M4 on the golden, each must change the verdict (done 2026-11-29; each mutant was applied to a copy of the pass, the CLI rebuilt, and `admit-arch --golden` run; the pass was restored from the saved copy after each one). Verdicts against the committed PASS (Exact, 32/32 and 16/16): M1 no attention sub-norm: Diverged, harwick 2/32, france 3/16. M2 no FFN sub-norm: Diverged, harwick 0/32, france 0/16. M3 NORM (interleaved) RoPE instead of NEOX: Diverged, harwick 3/32, france NearTie 10/16. M4 attention scale 1: Diverged, harwick 27/32, france NearTie 8/16. All four change the verdict, so the golden detects each contract element. Afterwards the CLI was rebuilt from the committed source and the golden re-run (see the log).

- [x] 10. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` row for `bitnet` passes. Done 2026-11-29 (iteration 32): both oracle cases equal the llama-tokenize ids (`harwick-history` 174 tokens, `france-capital` 6 tokens), against `H:\_models\bitnet_b1_58-large\bitnet_b1_58-large.f16.gguf`. Checked by a scratch test that runs only the bitnet golden: the heavy `GoldenParityTests` theory loads every golden's checkpoint, so the whole class is not run here. The scratch test was deleted after the run.

- [x] 11. Timed CPU runs (done 2026-11-29; `scratchpad/bitnet-timing.ps1`, the final binary, one warm-up then three timed runs each, 32 greedy tokens, the harwick passage of 174 prompt tokens, raw prompt, CPU). Ours (`stingray`, default threads = the physical count, 8): prefill median 21.90 t/s (21.60, 21.90, 22.10); decode median 20.10 t/s (19.90, 20.10, 20.10). llama-server 36d818e16 (`-t 8`, `cache_prompt` false): prefill median 375.53 t/s (375.53, 343.45, 382.11); decode median 27.91 t/s (26.83, 27.93, 27.91). So prefill is about 17 times slower and decode about 1.4 times slower. Cause of the prefill gap: the pass feeds the prompt one token at a time through the dequantising F16 mat-vec, with no batched GEMM; that is the step 13 work. Threads: 8 physical cores on the Ryzen 7 5700G on both sides.

- [x] 12. Admission (done 2026-11-29). Descriptor Admitted (`StatusAnchor` `BitNet b1.58 (`bitnet`)`, `CreateForwardPass`; the refusal reason removed); STATUS row with the verified figures and the perf gap stated; the takeaways row moved out; `ArchitectureFacts.txt` regenerated (the only change is the bitnet status). Checks: Core ArchitectureCapabilitiesBaselineTests 14 of 14, ArchitectureDocsContractTests 4 of 4, StatusMatrixCitationTests 2 of 2, DocumentationLinkTests 3 of 3; Cli ProductSurfaceContractTests 10 of 10, CatalogGuardTests 14 of 14, PullCommandListingTests 10 of 10. The admitted CLI loads and runs the model with `STINGRAY_DIAGNOSTIC_ALLOW_UNSUPPORTED_ARCH` unset (short check: prefill 6 tokens, decode 8 tokens). Not changed: the README and the model catalogues (a follow-up, not a test gate).
