# BLOOM (`bloom`) port plan (2026-11-28)

Status: **Admitted 2026-11-28** for CPU text generation on the fp16 560M checkpoint below (descriptor and STATUS row agree). The header was stale (NotAdmitted) until 2026-11-29; the golden, mutant and timed-run boxes are the evidence.
Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/bloom.cpp` (149 lines).

## Checkpoint

- `afrideva/bloom-560m-GGUF` at revision `fe8ad7e97957783ea24f6960f73e28e709aa6e96`, file `bloom-560m.fp16.gguf` (1.53 GiB, SHA-256 `e282171526b4...` verified).
- Local copy: `E:\_models\bloom-560m-f16\bloom-560m.fp16.gguf`.
- Scout (remote, no download): architecture `bloom`, no admission status.

## Contracts this must satisfy (from `bloom.cpp`)

- Embedding: `inpL = build_inp_embd(tok_embd)`, then `build_norm(LLM_NORM, token_embd_norm weight + bias)` (eps `layer_norm_epsilon`). No RoPE anywhere.
- Each layer: `attn_norm` (LayerNorm with bias); fused `attn_qkv` (weight `[n_embd, n_embd + 2*n_embd_gqa]`, bias) split by `build_qkv` into Q, K, V; attention with KQ scale `1/sqrt(head_dim)` and ALiBi slope per head (`f_max_alibi_bias = 8`, hard-coded in the reference); `attn_output` with bias; residual add; `ffn_norm` (LayerNorm with bias); `ffn_up` (bias) then GELU (`LLM_FFN_GELU`, sequential) then `ffn_down` (bias); residual add.
- Output: `output_norm` (LayerNorm with bias), then `output.weight` (separate tensor in this checkpoint).
- Metadata in the checkpoint: 24 blocks, embedding 1024, 16 heads (16 KV heads: no GQA), FFN 4096, context 1024, vocab 250880, tokenizer `gpt2` (BPE), no `tokenizer.ggml.pre` key, no ALiBi key (the bias is the reference's constant).

## Reuse and new pieces

- ALiBi: `ForwardPass.Attention.cs` (`ModelHyperparams.AlibiSlope`), already used by Jais. The descriptor sets `AlibiMaxBias = 8`.
- LayerNorm with bias: `FastNorm` -> `SimdKernels.LayerNorm` (chosen from the norm-bias tensors).
- Non-gated GELU FFN with biases: `FfnActivation.GeluApprox` (tanh, `ggml_gelu`).
- Fused QKV split: the generic split used by gpt2 and Jais.
- New: `ModelHyperparams.EmbeddingLayerNorm` (set by the descriptor only). Loads `token_embd_norm` and applies the LayerNorm at the three embedding writers: `EmbedTokenInto` (tokens), the prefill precomputed-rows branch, and `ForwardEmbedding` (precomputed rows). An explicit flag, not the tensor name, because LFM2 stores its output norm under `token_embd_norm`.

## Steps

- [x] 1. Read `bloom.cpp` (2026-11-28).
- [x] 2. Scout and fp16 download, SHA-256 verified (2026-11-28).
- [x] 3. Metadata and tensors: `list-metadata`, `list-tensors` (2026-11-28; the contracts above are from these).
- [x] 4. Engine: `EmbeddingLayerNorm` hyperparameter, `token_embd_norm` load, LayerNorm at the three embedding writers.
- [x] 5. Descriptor `BloomArchitecture` (NotAdmitted; `AlibiMaxBias = 8`, `NoRopeLayerStep = 1`, `EmbeddingLayerNorm`, `GeluApprox`), registered; takeaways row.
- [x] 6. Goldens (llama-server 36d818e16, done 2026-11-28: `Goldens/bloom.golden.json`, `admit-arch --golden` PASS (Exact), 32/32 and 16/16; stepwise-vs-prefill max |diff| 0; named test `GoldenParityTests.Bloom_F16_GoldenMatchesTheRecordedReference` PASS (Exact), 9.4 s): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens), merged; `admit-arch --golden`.
- [x] 7. Mutants on the golden (done 2026-11-28): no embedding norm, Diverged 0/32 and 0/16; ALiBi max bias 4, Diverged 16/32 (long) and NearTie 15/16 (short); non-gated GELU removed in prefill and decode, Diverged 0/32 and 0/16. A fourth attempt, SiLU for GELU through `FfnActivation`, was NOT caught and was invalid: the non-gated FFN ignores `FfnActivation` (it is selected by `UsesReluSquared`, else the tanh GELU, `ForwardPass.Moe.cs` and `ForwardPass.PrefillCore.cs`). The descriptor line that set it was removed; the tanh GELU is the default for this path by construction and the Exact golden confirms it.
- [x] 8. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` (heavy, all golden rows): 32 rows, 0 failed, 2 skipped (falcon-h1 and smollm2 have no checkpoint on this machine); the BLOOM rows pass. The default pre-tokenizer applies (no `pre` key in the GGUF).
- [x] 9. Facts and literal baselines: `ArchitectureFacts.txt` gained one row (`bloom|NotAdmitted|Dense|...`, regenerated with `STINGRAY_UPDATE_BASELINE=1`); `ArchitectureCapabilitiesBaselineTests` 14 of 14, `ArchitectureDescriptorContractTests`, `ArchitectureDocsContractTests` and `DocumentationLinkTests` all pass. The takeaways row for `bloom` is in `docs/2-coverage/2026-10-02-tensorsharp-takeaways-plan.md`.
- [x] 10. Admission (2026-11-28): both cases Exact, descriptor Admitted, STATUS row, timed CLI runs (three each, medians): decode 31.4 t/s (29.9 to 31.9); prefill 30.2 t/s on the 32-token prompt (27.6 to 41.0) and 64.4 t/s on the Harwick passage (53.8 to 66.7). Taken through `stingray run` after the descriptor was promoted; `run` refuses NotAdmitted architectures by design (exit 127 before the promotion, the same gate Jamba hit).

## Open questions

- Whether the default BPE pre-tokenizer matches `llama-tokenize` on the golden prompts (step 8).

## Log

- 2026-11-28: plan opened. Steps 1 to 5 done (see the commit that adds this file).
- 2026-11-28: golden captured from llama-server 36d818e16 (CPU build) on the fp16 checkpoint: `france-capital` 16 of 16 and `harwick-history` 32 of 32, both Exact; stepwise-vs-prefill max |diff| 0. Decode 33 to 35 t/s in the golden runs (not a benchmark; step 10 takes timed runs).
- 2026-11-28: mutants as in step 7. Verdicts from `admit-arch --golden` on the same golden file; the named test runs the same comparison.
- 2026-11-28: the non-gated FFN GELU is hard-wired (tanh), not selected by `FfnActivation`; recorded above, and the descriptor no longer sets the activation.
- Status: NotAdmitted. Admission (step 10) waits for timed CLI runs (median of three, with the batched prefill) and the STATUS row; those are the next steps.
