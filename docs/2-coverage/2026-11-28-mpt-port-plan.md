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
- [ ] 3. Q8_0 download (7.07 GB), SHA-256 verified; `list-metadata` (clamp key, ALiBi key, head counts) and `list-tensors` (bias presence, output tensor).
- [ ] 4. Engine: `ModelHyperparams` clamp value (read from the GGUF key, applied only when positive); clamp after the QKV projections on every CPU path; the descriptor sets `UsesLayerNorm`.
- [ ] 5. Descriptor `MptArchitecture` (NotAdmitted, `AlibiMaxBias` from the GGUF, `NoRopeLayerStep = 1`, `UsesLayerNorm`), registered; takeaways row; facts baseline regenerated.
- [ ] 6. Golden (llama-server 36d818e16): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.
- [ ] 7. Mutants on the golden, each must change the verdict: clamp removed; LayerNorm replaced by RMSNorm; ALiBi bias changed.
- [ ] 8. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` on the golden prompts.
- [ ] 9. Admission only if both cases are Exact: descriptor Admitted, STATUS row, timed CLI runs (median of three).

## Open questions

- Whether `attention.clamp_kqv` and `attention.max_alibi_bias` are present in this GGUF (step 3 answers it; the reference reads both optionally).
- Whether the clamp key is read generically or only for the architectures that the reference reads it for (`mpt`, `dbrx`); the engine must not clamp models that do not clamp in the reference.

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done; step 3 (download) in progress.
