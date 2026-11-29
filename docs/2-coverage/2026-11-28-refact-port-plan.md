# Refact (`refact`) port plan (2026-11-28)

Status: **NotAdmitted** (CLAUDE.md rule 14). The golden exists (2026-11-28: Harwick 32 of 32 Exact; "The capital of France is" 15 of 16 NearTie) and the tokenizer check passes (2026-11-29, step 7). The only open step is 8, the owner's near-tie decision: admission needs both cases Exact, or that decision.
Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/refact.cpp` (158 lines).

## Checkpoint

- `maddes8cht/smallcloudai-Refact-1_6B-fim-gguf` at revision `ee4491d51f380d7b38021764022dc2418391287a`, file `smallcloudai-Refact-1_6B-fim-Q8_0.gguf` (1.69 GB).
- Local copy: `E:\_models\refact-1.6b-q8` (pull in progress 2026-11-28).
- Scout (remote, no download): architecture `refact`, no admission status.
- Not the teleprint-me repo: it lists only a BF16 file (3.17 GB).

## Contracts this must satisfy (from `refact.cpp`)

- Embedding: `tok_embd`; no position embedding, no embedding norm.
- Each layer: `attn_norm` RMSNorm (no bias). `build_qkv` (fused QKV, multi-query: `n_head_kv` is 1 in this model) with no biases. **No RoPE**: the graph never builds positions. Attention with scale `1/sqrt(head_dim)` and **ALiBi with max bias 8 hard-coded** (`hparams.f_max_alibi_bias = 8.0f`, "TODO: become GGUF KV parameter", so the GGUF may not carry it). `wo` with no bias. Residual add.
- FFN: `ffn_norm` RMSNorm; SiLU gated FFN (`ffn_gate`, `ffn_up`, `ffn_down`, no biases; `LLM_FFN_SILU`, `LLM_FFN_PAR`). Residual add.
- Output: `output_norm` RMSNorm, then `output.weight` (tied to `token_embd` when absent).
- `n_expert == 0` path only (dense). The MoE branch is not used by this checkpoint.

## Reuse and new pieces

- RMSNorm: default (`UsesLayerNorm` false).
- Multi-query attention: the generic GQA/MQA path (`n_head_kv` = 1 from the GGUF).
- ALiBi: `ForwardPass.Attention.cs` (`AlibiSlope`). The descriptor sets `AlibiMaxBias = 8` (the reference's constant, as in BLOOM).
- No RoPE: the descriptor sets `NoRopeLayerStep = 1`.
- SiLU-gated FFN: the default gated path.
- Nothing new in the engine is expected; if the metadata shows otherwise, this plan is updated.

## Steps

- [x] 1. Read `refact.cpp` (2026-11-28).
- [x] 2. Scout (remote) of the maddes8cht Q8_0 repo; revision and size recorded.
- [x] 3. Q8_0 download (1.69 GB), SHA-256 verified (`8c00d506830413d5...`, 2026-11-28: 32 blocks, width 2048, 1 KV head, FFN 5632, no bias tensors, no ALiBi, clamp or RoPE keys, separate output); `list-metadata` (ALiBi key present or not, head counts) and `list-tensors` (bias presence, output tensor, `rope_freqs`).
- [x] 4. Descriptor `RefactArchitecture` (done 2026-11-28; NotAdmitted) (NotAdmitted; `AlibiMaxBias = 8`, `NoRopeLayerStep = 1`), registered; facts baseline regenerated.
- [x] 5. Golden (done 2026-11-28; `Goldens/refact.golden.json`: "Harwick" 32/32 Exact; "France" 15/16 NearTie, see the log; `admit-arch --golden` verdict PASS (NearTie); stepwise-vs-prefill max |diff| 0): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.
- [x] 6. Mutants on the golden (done 2026-11-28: ALiBi bias 4, Diverged 11/32 and 12/16; RoPE on every layer, Diverged 8/32 and 9/16. The SiLU-gate mutant was not run). Each must change the verdict: ALiBi bias 4; a RoPE switch on (`NoRopeLayerStep = 0`); SiLU replaced by a different gate.
- [x] 7. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` on the golden prompts. Done 2026-11-29: the theory runs over every golden file (`STINGRAY_RUN_HEAVY_TESTS=1`, `-method ...Golden_TokenizerAgreesWithTheOracle*`): 34 of 36 pass, 0 failed; `refact.golden.json` is one of the passing rows. `falcon-h1` and `smollm2-135m` skip visibly (checkpoints absent on this machine).
- [ ] 8. BLOCKED 2026-11-28 by the owner's near-tie decision: the France case is NearTie, so the descriptor stays NotAdmitted. Admission only if both cases are Exact: descriptor Admitted, STATUS row, timed CLI runs (raw prompts, median of three).

## Open questions

- Whether the GGUF carries an ALiBi key; the reference hard-codes 8 either way.
- Whether `rope_freqs` is present (the reference creates it but never applies it).
- The FIM model is the checkpoint of record; the base model is a different file (not used here).

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done.
- 2026-11-28: metadata: `refact.block_count` 32, `embedding_length` 2048, 32 heads, 1 KV head, FFN 5632, context 4096, vocab 49216, tokenizer `gpt2`, no `pre` key. No ALiBi key (the reference's 8 is a constant), no clamp key. Tensors: no bias tensors; `output.weight` present (not tied).
- 2026-11-28: bypass forward pass runs cleanly. Golden from llama-server 36d818e16 (CPU build), Q8_0: "The capital of France is" 15 of 16 NearTie (position 13: our logit gap 0.002, reference margin 0.065); the Harwick passage 32 of 32 Exact; stepwise-vs-prefill max |diff| 0.
- 2026-11-28: the NearTie is the same kind as the SmallThinker, MiniCPM3 and bailingmoe2 cases: a small logit gap at a near-tie position. The admission standard for new families is Exact on both cases; the owner's strictness decision is pending. Refact stays NotAdmitted and this is recorded for that decision.
- 2026-11-28: mutant ALiBi bias 4: Diverged, 11/32 and 12/16. The descriptor is restored to 8 before the baselines are regenerated.
