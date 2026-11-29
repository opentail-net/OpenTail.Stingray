# MPT (`mpt`) port plan (2026-11-28)

Status: **NotAdmitted** (CLAUDE.md rule 14) until a llama.cpp 36d818e16 golden passes on the checkpoint below.
Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/mpt.cpp` (168 lines); the QKV clamp is in `src/llama-graph.cpp` `build_qkv` (lines about 2055 to 2107).

## Checkpoint

- `QuantFactory/mpt-7b-GGUF` at revision `589ff8bab542b894bd5e107345506e77e5eeeb0b`, file `mpt-7b.Q8_0.gguf` (7.07 GB), local copy `E:\_models\mpt-7b-q8` (pull in progress 2026-11-28; SHA-256 to be recorded when verified).
- Scout (remote): architecture `mpt`, no admission status.
- Q8_0 is chosen so the reference reads the same weights exactly (no K-quant NearTie risk).

## Contracts this must satisfy (from `mpt.cpp` and `build_qkv`)

- Embedding: `tok_embd`; a learned `pos_embd` is added when the GGUF has one (MPT-7B uses ALiBi and has none; the engine's generic GPT-2 position add covers the other case).
- Per layer: `attn_norm` LayerNorm (bias optional). Fused `attn_qkv` weight (bias optional). **Clamp**: when `attention.clamp_kqv > 0`, the whole fused QKV output is clamped to `[-c, c]` after the bias add (`build_qkv`, `reshape` path), then split into Q, K, V. Optional `attn_q_norm` / `attn_k_norm` (LayerNorm) on Q and K, absent in MPT-7B. Attention with scale `1/sqrt(head_dim)` and ALiBi (`attention.max_alibi_bias`, 0 when absent). No RoPE. `attn_output` (bias optional), residual add.
- FFN: `ffn_norm` LayerNorm (bias optional); `ffn_up` (bias optional); GELU (`LLM_FFN_GELU`, tanh, sequential, non-gated); `ffn_down` (bias optional); residual add. `ffn_act` (AWQ scale) is optional and absent.
- Output: `output_norm` LayerNorm (bias optional); `output.weight` or tied `token_embd.weight` when absent.
- Head layout: 32 heads, no GQA (checked from the metadata at step 3).

## Reuse and new pieces

- ALiBi: `ForwardPass.Attention.cs` (`AlibiSlope`), as in BLOOM and Jais.
- Non-gated tanh-GELU FFN: the default non-gated path (`GeluInPlace`), as in BLOOM.
- Fused QKV split: the generic split.
- LayerNorm without a bias: `UsesLayerNorm` (the arch-string flag in `ModelGraph`); the descriptor sets it, because a weight-only norm tensor looks like RMSNorm to tensor-presence detection.
- New: QKV clamp (`attention.clamp_kqv`): applied after each of the Q, K and V projections (with bias) on every CPU path that projects QKV (decode, prefill, batched I/O). Clamping each projection's output is the same as clamping the fused tensor, element for element.

## Steps

- [x] 1. Read `mpt.cpp` and the QKV clamp in `llama-graph.cpp` (2026-11-28).
- [x] 2. Scout (remote) of `QuantFactory/mpt-7b-GGUF`; revision and Q8_0 size recorded.
- [x] 3. Q8_0 download (7.07 GB), SHA-256 verified (`3d80e1de560c...`, 2026-11-28; ALiBi 8, no clamp key, no biases, output tied, pre-tokenizer `olmo`); `list-metadata` (clamp key, ALiBi key, head counts) and `list-tensors` (bias presence, output tensor).
- [x] 4a. Engine, the refusal guard (done 2026-11-28, and the admitted scope depends on it): `ModelGraph` reads `attention.clamp_kqv` for `mpt` only into `AttentionClampKqv`, and `ForwardPass` throws `NotSupportedException` when it is positive. The tested checkpoint has no clamp key, so the clamp does not apply to it.
  - Follow-up, not in the admitted scope (2026-11-29): 4b, the clamp itself. `ModelHyperparams` clamp value (read from the GGUF key, applied only when positive); clamp after the QKV projections on every CPU path. MPT files that set `attention.clamp_kqv` are refused until 4b exists. The descriptor's `UsesLayerNorm` is already in place.
- [x] 5. Descriptor `MptArchitecture` (done 2026-11-28, Admitted after step 9; was NotAdmitted, `AlibiMaxBias` from the GGUF, `NoRopeLayerStep = 1`, `UsesLayerNorm`), registered; takeaways row; facts baseline regenerated.
- [x] 6. Golden (done 2026-11-28; `Goldens/mpt.golden.json`, `admit-arch --golden` PASS (Exact) 32/32 and 16/16, stepwise-vs-prefill 0; named test passes): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.
- [x] 7. Mutants on the golden (done 2026-11-28): LayerNorm replaced by RMSNorm, Diverged 0/32 and 0/16; ALiBi bias 4, Diverged 6/32 and NearTie 15/16. The clamp mutant does not apply until step 4b is done.
- [x] 8. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` (heavy, all golden rows): 33 rows, 0 failed, 2 skipped (no checkpoint on this machine); the MPT rows pass.
- [x] 9. Admission (2026-11-28) for the checkpoint as it stands: both cases Exact; descriptor Admitted; STATUS row; timed CLI runs with raw prompts (three each, medians): decode 5.4 t/s (64 tokens), prefill 34.4 t/s on the 151-token passage, 17.5 t/s on the 5-token prompt. The refusal guard stands in for the clamp: a file that sets the key is refused until step 4b.

## Open questions

- Whether `attention.clamp_kqv` and `attention.max_alibi_bias` are present in this GGUF (step 3 answers it; the reference reads both optionally).
- Whether the clamp key is read generically or only for the architectures that the reference reads it for (`mpt`, `dbrx`); the engine must not clamp models that do not clamp in the reference.

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done.
- 2026-11-28: download verified (SHA-256 `3d80e1de560c...`). Metadata: 32 blocks, 4096 embedding, 32 heads (no GQA), FFN 16384, context 2048, vocab 50432, `mpt.attention.max_alibi_bias` 8, `layer_norm_epsilon` 1e-5, no `attention.clamp_kqv`, tokenizer `gpt2` with pre `olmo`. Tensors: 0 bias tensors, weight-only norms, no `output.weight` (tied to `token_embd`).
- 2026-11-28: golden from llama-server 36d818e16 (CPU build) on the Q8_0 file: `admit-arch --golden` PASS (Exact), `harwick-history` 32/32 and `france-capital` 16/16; stepwise-vs-prefill max |diff| 0. The bypass forward pass runs cleanly.
- 2026-11-28: mutants as in step 7. The RMSNorm mutant and the ALiBi-bias-4 mutant both change the verdict.
- 2026-11-28: a first timing run decoded 32 tokens, not 64: the CLI's ChatML fallback wrapper was applied (MPT has no chat template) and the output ran into `<|im_end|>` text. The timings above are raw prompts (`STINGRAY_RAW_PROMPT=1`), matching the golden. The CLI's own warning names that variable.
- 2026-11-28: the clamp (step 4b) is not implemented. The reference clamps the fused QKV in `build_qkv` (`llama-graph.cpp`, when `f_clamp_kqv > 0`) in three architectures: `mpt`, `dbrx` and `olmo`. The engine refuses an MPT file that sets the key. OLMo (admitted) does NOT read the key here and does not clamp: a finding for OLMo, not checked, since no local OLMo checkpoint sets or lacks the key. Open: check OLMo's converter and the key on its checkpoint, then decide between clamping OLMo and refusing it.
- Status: Admitted (STATUS row written). Step 4b (the clamp) is the next MPT item; it touches the QKV projections at the decode, batched-I/O and embedding-batch sites.
- 2026-11-28: the refusal is in the MPT descriptor (`ApplyModelSemantics` throws for a positive `AttentionClampKqv`), not in the forward pass: `ModelGraph` reads `attention.clamp_kqv` generically, so no quoted architecture id is added outside `Engine/Architectures`. The first version (`arch == "mpt"` in `ModelGraph`) grew `ArchitectureLiterals.txt` by one; that is removed. Registration still grows the literal count for the pre-tokenizer's quoted `mpt` entries (`PreTokenizerPatterns.cs` 37 to 39); the baseline is regenerated with this reason.
- 2026-11-28: the refusal is covered by `MptClampRefusalTests` (Core, 2 tests). The test calls the descriptor's semantics directly with a baseline that sets the clamp (must throw) and one that does not (must accept, set the LayerNorm flag and no RoPE). Mutant: refusal removed, 1 of 2 fail; restored, 2 of 2 pass. No local MPT file sets the key, so the refusal has no file-level test.
- 2026-11-28, unrelated open item: `SimdKernelsQ8KSTests.MatVec4In_BitwiseMatchesSingleMatVec` failed once in the Fast suite (Q5_K, rows=5 cols=512 r=0 slot=3: ref 289.16373, got 289.24243) and passed in five reruns (three class runs, one full suite). Root cause (found 2026-11-28): `SimdKernels.Q5KDecodeQ8KActivations` is a process-wide static flag. `SimdKernelsQ5KQ8KTests` sets it to true and false, and the Q5_K matvec kernels read it on every call, so a test that compares the batched call with its reference could run the two on different paths when the test classes overlapped. Fix: the eight Fast test classes that touch Q5_K kernels now share `[Collection("Q5KFlag")]`, so they run one at a time. Verified by three full Fast-suite runs after the change (see the commit); not reproduced deterministically before the change, so the proof is the mechanism plus the clean reruns.
