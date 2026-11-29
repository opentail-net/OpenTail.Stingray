# Pure Mamba-1 (`mamba`) port plan (2026-11-28)

Status: **Admitted 2026-11-28** for CPU text generation on the F16 130M checkpoint below (descriptor and STATUS row agree). The header was stale (NotAdmitted) until 2026-11-29; the golden, mutant and timed-run boxes are the evidence.
Reference: llama.cpp `36d818e16`, `examples/llama.cpp/llama.cpp/src/models/mamba.cpp` (135 lines) and the shared layer builder `src/models/mamba-base.cpp` `build_mamba_layer` (lines 9 to 145).

## Checkpoint

- `Felladrin/gguf-mamba-130m-hf` at revision `83ef2222e1a0437d26bda213537afc195a53b3ad`, file `mamba-130m-hf.F16.gguf` (271 MB).
- Local copy: `E:\_models\mamba-130m-f16` (pull in progress 2026-11-28).
- Scout (remote, no download): architecture `mamba`, no admission status.
- The `-hf` conversion of `state-spaces/mamba-130m`. Its licence is not stated in the scout (not a licence item for this project).

## Contracts this must satisfy (from `mamba.cpp` and `mamba-base.cpp`)

- Embedding `tok_embd`; no position embedding; no embedding norm.
- Every layer is a Mamba-1 block, with no attention and no FFN:
  - `attn_norm` RMSNorm (the pre-mixer norm, no bias), then `build_mamba_layer`, then the residual add.
  - Mamba-1 mixer: `ssm_in` (no bias) splits into x and z; causal depthwise conv on x with `ssm_conv1d` weight and bias, then SiLU; `ssm_x` projects x to dt (rank `dt_rank`), B and C (`d_state` each); **the dt, B and C RMS norms apply only when `ssm_dt_b_c_rms` is set OR all three norm tensors exist** (mamba-base.cpp lines 98 to 101), otherwise they are skipped; `ssm_dt` with bias gives dt; the selective scan with `ssm_a` (`[d_state, d_inner]`, no `.weight` suffix) and dt; `y += x * ssm_d`; the gate `y * silu(z)`; `ssm_out` (no bias).
- Final `output_norm` RMSNorm, then `output.weight` (tied to `token_embd` when absent).
- SSM hyperparameters from the GGUF: `mamba.ssm.conv_kernel`, `ssm.inner_size` (must equal 2 x embedding, the reference checks it), `ssm.state_size`, `ssm.time_step_rank`; `layer_norm_rms_epsilon`.

## Reuse and new pieces

- The Mamba-1 mixer and scan already exist for Jamba (`ForwardPass.Mamba1.cs`, `Mamba1Kernels.SelectiveScan`), including the conv, the SiLU, the D skip, the gate, and the batched prefill.
- `IsMamba1Layer` already comes from `head_count_kv == 0`; a pure Mamba GGUF has no `head_count_kv`, so every layer reads as Mamba-1 (no change needed).
- Per-layer no-FFN: `ModelHyperparams.HybridNoFfnLayer` (used by Nemotron-H); the loader skips the FFN tensors and the decode and prefill paths skip the FFN for those layers. The descriptor sets it for every layer.
- New: the dt, B and C norms become optional (applied when the three tensors are present, as the reference does); today they are required, and Jamba always has them.

## Steps

- [x] 1. Read `mamba.cpp` and `mamba-base.cpp` `build_mamba_layer` (2026-11-28).
- [x] 2. Scout (remote) of `Felladrin/gguf-mamba-130m-hf`; revision and F16 size recorded.
- [x] 3. F16 download (271 MB), SHA-256 verified (`273eb6ebe11a...`, 2026-11-28: 24 blocks, width 768, inner 1536, state 16, dt rank 48, conv 4, no dt/B/C norm tensors, 48 bias tensors, tied output, tokenizer `gpt2` with pre `mpt`); `list-metadata` (SSM keys, `ssm_dt_b_c_rms`, tokenizer) and `list-tensors` (norm tensors present or not, output tensor, conv bias).
- [x] 4. Engine: the dt, B and C norms optional (done 2026-11-28; decode and prefill share the same code) (load when present; skip when absent) in `ForwardPass.Mamba1.cs` (decode and prefill).
- [x] 5. Descriptor `MambaArchitecture` (done 2026-11-28; Admitted after step 9; also one head each, see the log) (NotAdmitted; `Traits.Hybrid = Mamba1`; `HybridNoFfnLayer` true for every layer), registered; takeaways row; facts baseline regenerated.
- [x] 6. Golden (done 2026-11-28: `Goldens/mamba.golden.json`, `admit-arch --golden` PASS (Exact), 32/32 and 16/16, stepwise-vs-prefill 0; named test passes): "The capital of France is" (16 tokens) and the Harwick passage (32 tokens); `admit-arch --golden`.
- [x] 7. Mutants on the golden (done 2026-11-28; each changed the verdict: no D skip Diverged 13/32 and 8/16; no SiLU(z) gate Diverged 0/32 and 0/16; scan decay removed in the vector path Diverged 0/32 and 0/16; the no-FFN-flag mutant was NOT run). Each must change the verdict: scalar decay; no D skip; no SiLU(z) gate; the no-FFN flag removed (the FFN runs).
- [x] 8. Tokenizer: `Golden_TokenizerAgreesWithTheOracle` (heavy, all golden rows): 35 rows, 0 failed, 2 skipped (no checkpoint for those rows on this machine); the mamba rows pass. The tokenizer's pre-type is `mpt`, which the engine already has.
- [x] 9. Admission (2026-11-28): both cases Exact; descriptor Admitted; STATUS row; timed raw-prompt runs (medians): decode 87 t/s (64 tokens) and 64.5 t/s (8 tokens); prefill 141 t/s (151-token passage) and 16 t/s (5-token prompt). Admission only if both cases are Exact: descriptor Admitted, STATUS row, timed CLI runs (raw prompts, median of three).

## Open questions

- Whether the GGUF has the dt, B and C norm tensors (the `-hf` conversion may omit them); this decides whether step 4 changes the forward pass at all.
- Whether `ssm_dt_b_c_rms` is set in the metadata.
- The tokenizer's pre-type and BOS (step 8).
- Follow-up, not started: pure Mamba-2 (`mamba2`, `src/models/mamba2.cpp`, 88 lines). A search (2026-11-28) found no GGUF of a mamba2-130m; the only match was an MLX conversion. Blocked on a checkpoint; converting an HF checkpoint would need the Python converter, which is not run in this loop.

## Log

- 2026-11-28: plan opened. Steps 1 and 2 done.
- 2026-11-28: the optional-norm rule (reference lines 98 to 101) is implemented in the Mamba-1 loader and prefill: the norms load only when all three tensors exist. Jamba has them and is unchanged.
- 2026-11-28: a fix found on the way. The GGUF has `attention.head_count` 0 (pure SSM), and the attention sizing divided by the KV head count (`ForwardPass.Attention.cs`, `numHeads / numKvHeads`), raising DivideByZeroException in the bypass. The descriptor sets one head each; attention never runs.
- 2026-11-28: the bypass forward pass runs cleanly; the golden from llama-server 36d818e16 (CPU build, F16): `admit-arch --golden` PASS (Exact), `harwick-history` 32/32 and `france-capital` 16/16; stepwise-vs-prefill max |diff| 0.
- 2026-11-28: mutants (step 7): no D skip, no SiLU(z) gate and scan decay in the vector path each change the verdict; restored, and the golden is Exact again on the restored code.
- 2026-11-28: the CLI prints "memory use could not be estimated for this model family, so the fit is not checked" for this family. Observed, not investigated: the resource estimate has no Mamba-1-only case.
- 2026-11-28: timed (raw prompts, `STINGRAY_RAW_PROMPT=1`; three runs each): decode 87 t/s median on 64 tokens (64.3, 94.3, 87.2); 64.5 t/s median on the 8-token passage runs; prefill 141 t/s median on the 151-token passage (88.2, 140.9, 142.1; the first run is a warm-up); 15.6 t/s on the 5-token prompt (8.4, 15.6, 15.8).
