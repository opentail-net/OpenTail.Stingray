# Seed-OSS-36B port plan (`seed_oss`, 2026-11-30)

**Status: NOT ADMITTED.** The descriptor is registered as NotAdmitted (CLAUDE.md rule 14) until a real-checkpoint golden, mutants and timed runs exist.

**Goal.** Run `seed_oss` (Seed-OSS-36B-Instruct, a dense 36B, 64 layers) on the CPU path, with a llama.cpp 36d818e16 golden on the same file, and admit it only if the golden passes.

**Checkpoint.** `unsloth/Seed-OSS-36B-Instruct-GGUF` at revision `6403aa019fffb2d698433e3aed271d8962e28a58`, file `Seed-OSS-36B-Instruct-IQ4_XS.gguf` (19,523,439,776 bytes; sha256 `6fa506f81ec020dd1de6e9a94585539cd7c5dd6928fb1379c35449805d12d688`, verified by `stingray pull` on 2026-11-30). Location `H:\_models\seed-oss-36b\`. Apache-2.0 (licence noted, not raised).

## Contracts this must satisfy (reference: llama.cpp 36d818e16)

Source files read: `src/models/seed-oss.cpp` (complete, 140 lines), `src/llama-model.cpp` (the rope switch, the arch dispatch), `src/llama-arch.cpp` (the name `seed_oss`).

| Member | Reference behaviour | How OpenTail meets it |
|---|---|---|
| Tensors per layer | `attn_norm`; QKV with optional biases (`create_tensor_qkv`); `attn_out`; **`attn_post_norm`**; `ffn_gate`, `ffn_up`, `ffn_down` | Dense pass loads QKV biases when present (`_hasAttnBias`). `attn_post_norm` is loaded as the FFN pre-norm through `PostAttnNormIsFfnNorm = true`, the same mechanism as glm4moe (`Glm4moe` descriptor). |
| Block order | `h = x + Attn(RMSNorm(x))`; `ffn_inp = h`; `y = FFN(RMSNorm_post(ffn_inp))`; `out = y + ffn_inp` | The llama order with the norm in the FFN slot. Verified by the golden, not by reading alone. |
| RoPE | `LLM_ARCH_SEED_OSS` is in the NEOX group of the rope switch (llama-model.cpp, the case list ending in `return LLAMA_ROPE_TYPE_NEOX`) | `UsesNeoxRope = true`. |
| RoPE base | `seed_oss.rope.freq_base` = 10,000,000; no scaling key in the header | Read from the header by the dense pass; no scaling in the checkpoint. |
| Attention scale | `kq_scale = f_attention_scale` if set, else `1/sqrt(head_dim)` | Dense pass default (header has no attention scale key). |
| Head dimension | `key_length` = 128, `value_length` = 128; 80 query heads and 8 KV heads, so the query width (10240) differs from `embedding_length` (5120) | `ModelGraph.HeadDim` is the Q/K width from `attention.key_length` (src/OpenTail.Stingray.Core/ModelGraph.cs), so the decoupled width is read from the header. The golden checks it. |
| RMS norm epsilon | `layer_norm_rms_epsilon` = 1e-6 | Read from the header. |
| Output head | `output.weight` optional; if absent the token embedding is reused (`TENSOR_DUPLICATED`) | This checkpoint has its own `output.weight` (Q6_K, [5120, 155136]), so the head is untied. Verified by `stingray list-tensors` on the downloaded file, 2026-11-30. |
| Chat template | `llama-chat.cpp` has a `seed_oss` template | Not needed for the golden (raw prompt, teacher forced). Chat protocol is a later decision. |

Checkpoint tensors (verified with `stingray list-tensors`, 2026-11-30): `blk.N.attn_q.weight` IQ4_XS [5120, 10240]; `blk.N.post_attention_norm.weight` F32 [5120] (64 layers); 192 QKV bias tensors (64 layers times q, k, v); `output.weight` Q6_K; `token_embd.weight` Q4_K.

## Steps

- [x] 1. Reference read (seed-oss.cpp complete, rope switch, arch name). 2026-11-30.
- [x] 2. Checkpoint downloaded and SHA-256 verified (`stingray pull`, pinned revision). 2026-11-30.
- [x] 3. Descriptor `SeedOssArchitecture` (NotAdmitted, NEOX, post-attention norm as FFN norm), manifest line in `BuiltInArchitectures.cs`. Done 2026-11-30. The NEOX table in `ModelGraph.cs` listed `seed_oss` since the initial release (for families with no descriptor); it is removed, because the descriptor now declares NEOX (same behaviour, one place).
- [x] 4. Build; registry and contract tests; the architecture baseline regenerated (`STINGRAY_UPDATE_BASELINE=1`). Done 2026-11-30: the facts baseline gains one line (`seed_oss|NotAdmitted|Dense|...|neox=True|...`), and nothing else changes. `ArchitectureDescriptorContractTests` 11 of 11, `ArchitectureRegistryTests` 31 of 31, `ArchitectureCapabilitiesBaselineTests` 14 of 14 (including the literal guard, which passed once `seed_oss` left the NEOX table), `DocumentationLinkTests` 3 of 3.
- [x] 5. Synthetic test (fast): a small GGUF with biased QKV, decoupled head dimension, NEOX RoPE and the post-attention norm; decode and prefill agree; the logits are non-zero (no vacuous pass). Done 2026-11-29: `SeedOssSyntheticTests` 1 of 1 pass (0.31 s, `OpenTail.Stingray.Tests.ForwardPass.Fast`).
- [x] 6. Golden: `llama-server` 36d818e16 (`build-cpu-evalcb`, `-t 8`) on the same file, teacher-forced short cases, through `capture-golden`; record the reference revision in the golden. Done 2026-11-29: `Goldens/seed_oss.golden.json`, two teacher-forced cases: `france-capital` (5 prompt tokens, 16 generated) and `long-normans` (45 prompt tokens, 24 generated). Reference: llama.cpp 36d818e16, build 12727, CPU, `-ngl 0 -c 512 -t 8`, greedy. The reference's KV cache was llama-server's default f16 (from its help text, `--cache-type-k` default f16); ours is F32. That difference is a hypothesis for the small logit gap, not verified. Checkpoint revision 6403aa019fffb2d698433e3aed271d8962e28a58, sha256 6fa506f8...
- [x] 7. Verdict: `admit-arch -m <gguf> --golden <json>` (Exact or NearTie with margins; never "near-tie" without evidence). Done 2026-11-29: `seed_oss: PASS (NearTie)`. `france-capital` Exact 16/16 (12 confident, need 8). `long-normans` NearTie 23/24 (12 confident); the one flip is at position 1, expected 1163 got 13947, reference top-two margin 0.005, our gap 0.037. Teacher-forced, so the other 23 positions still match. Decode vs prefill: argmax agrees, max |diff| 0. The NearTie is accepted (docs/reference/numerics-investigation-method.md: one flip at a margin this small shows sensitivity, not harm); the named test runs without `requireExact`, as for falcon-h1. Named test `GoldenParityTests.SeedOss_IQ4XS_GoldenMatchesTheRecordedReference`: Total 1, 0 failed, 0 skipped, 49.45 s with real weights (`STINGRAY_RUN_HEAVY_TESTS=1`, `-method`). `GoldenParityRunnerTests` (Fast) 20 of 20 pass.
- Incident (2026-11-29): the first verdict failed ("Hyperparameter guard failed: PostAttnNormIsFfnNorm: expected true, resolved false"; 0 of 16 matched). Cause: `stingray.exe` was built at 11:18, before the descriptor (commit 11f180b9, 14:12), so `seed_oss` was not registered and got no semantics. Not a port defect. Fix: rebuilt the CLI, reran the verdict. Rule for the next runs: rebuild the CLI after any descriptor change before `admit-arch`.
- [ ] 8. Timed CPU runs (CLI, warm weights, the same prompt as the golden, llama-server for comparison; the thread count recorded).
- [ ] 9. Mutants on the golden (each must change the verdict): no post-attention norm (or the norm applied before the residual), NORM instead of NEOX RoPE, no QKV bias, the attention scale changed.
- [ ] 10. Only after 6 to 9 pass: STATUS row and the admission flip (owner decision recorded; the loop may flip it when all evidence exists).

## Expected cost (to measure, not assumed)

Decode reads the 19.5 GB of weights per token, so a few tokens per second at most on this 48 GB host (memory-bound). The golden is teacher-forced over short prompts, so it is a few prefills plus a few decode steps.

## Open questions

- Chat protocol and tool calls: not in the golden; decide later.
- Admission: the descriptor stays NotAdmitted until steps 6 to 9 pass.
