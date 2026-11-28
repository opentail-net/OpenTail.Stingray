# Nanbeige (`nanbeige`) port plan (2026-11-28)

Status: **NotAdmitted** (CLAUDE.md rule 14) until a llama.cpp 36d818e16 golden passes on the checkpoint below.
Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/nanbeige.cpp` (175 lines).

## Checkpoint

- `Tdamre/Nanbeige4.2-3B-GGUF` at revision `128d8e87d69f9c1a30c37e40530c69deda96475d`, file `Nanbeige4.2-3B-Q8_0.gguf` (4.43 GB), apache-2.0 (scout).
- Local copy: `models/_models/nanbeige42-3b-q8` (C: drive, git-ignored; E: has about 5 GB free, too little for 4.4 GB). Pull in progress 2026-11-28.
- Scout (remote, no download): architecture `nanbeige`, no admission status.
- Q8_0 chosen so the reference reads the same weights exactly (no K-quant near-tie risk).

## Contracts this must satisfy (from `nanbeige.cpp`)

- Embedding `tok_embd`; no position embedding; no embedding norm.
- Looping: `n_loops = nanbeige.num_loops` (default 1). When greater than 1, the physical layers are run `n_loops` times with shared weights, each slot with its own KV index, and an RMSNorm (`loop_norm`) after each loop unless `skip_loop_final_norm`. **Not implemented in this engine.** A checkpoint with `num_loops > 1` is out of reach until looping is added.
- Each layer: `attn_norm` RMSNorm (no bias); `build_qkv` (fused QKV, GQA); RoPE on Q and K with the `rope_freqs` factors (`build_rope`); attention with scale `1/sqrt(head_dim)`; `wo`; residual.
- FFN: `ffn_norm` RMSNorm; SiLU gated FFN (`ffn_gate`, `ffn_up`, `ffn_down`, parallel: `LLM_FFN_PAR`); residual.
- Output: `output_norm` RMSNorm; `output.weight` (tied to `token_embd` when absent).

## Reuse and new pieces

- RMSNorm, GQA, RoPE with `rope_freqs` (already in several admitted architectures), and the SiLU-gated FFN are all generic.
- New only if the checkpoint loops: the layer loop and `loop_norm` (not in the engine).

## Steps

- [x] 1. Read `nanbeige.cpp` (2026-11-28).
- [x] 2. Scout (remote) of `Tdamre/Nanbeige4.2-3B-GGUF`; revision and Q8_0 size recorded.
- [x] 3. Q8_0 download (4.43 GB, C: drive), SHA-256 verified (`32b60cd0fb3d...`, 2026-11-28). Metadata: `block_count` 44, `nanbeige.loop_count` 2, no `num_loops`; 48 heads, 8 KV heads, `key_length` 128, embedding 3072, FFN 10752, RoPE dimension 128, freq base 7e7, vocab 166144, tokenizer `llama` with pre `default`. Tensors: **22 block sets only** (blk.0 to blk.21, 201 tensors), no bias tensors, no `rope_freqs`, output separate. The file stores 22 physical blocks that run twice.
- [ ] 4. Descriptor `NanbeigeArchitecture` (NotAdmitted), registered; facts baseline regenerated. Only if `num_loops` is 1 or absent; otherwise the plan records the looping blocker.
- [ ] 5. Bypass forward pass, then the golden (llama-server 36d818e16): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.
- [ ] 6. Mutants on the golden, each must change the verdict: RoPE off; SiLU replaced by a different gate.
- [ ] 7. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` on the golden prompts.
- [ ] 8. Admission only if both cases are Exact: descriptor Admitted, STATUS row, timed CLI runs (raw prompts, median of three).

## Open questions and blocker

- **Blocker (2026-11-28):** the checkpoint is a looped model: 22 physical blocks, `nanbeige.loop_count` 2, `block_count` 44. The pinned reference (36d818e16) reads `nanbeige.num_loops` (absent here), expects 44 blocks, and fails to load the file: `llama-server` reports `check_tensor_dims: tensor 'blk.22.attn_norm.weight' not found`. So the pinned oracle gives no golden. The bypass in OpenTail fails the same way (`Missing tensor: blk.22.attn_norm.weight`).
- Options for the owner (not acted on): (a) build the `nanbeige42` llama.cpp fork that the GGUF was made for, as the independent reference, at a recorded revision; (b) implement layer looping (22 blocks run twice, with the reference's loop norm, `skip_loop_final_norm` absent) in OpenTail, verified against that fork. Neither is done here.
- The tokenizer's pre-type is `default` (the reference's `llama` vocabulary); not checked, since no golden exists.

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done.
- 2026-11-28: the first reading was wrong: I wrote that the reference runs 44 layers once. The full load shows it refuses the file. The reference needs `num_loops` (named in `llama-arch.cpp`); this converter wrote `loop_count`. The pinned `llama-tokenize` reads the vocabulary only, so it does not show the failure; `llama-server` does.
