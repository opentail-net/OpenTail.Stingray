# Jamba (Mamba-1 hybrid): port plan

Status: **Admitted 2026-11-28** for CPU text generation on the F16 3B checkpoint (descriptor and STATUS row agree). The header was stale ("implementation not started") until 2026-11-29; the boxes are the evidence. Wave plan: a new item (after 22, bailingmoe3).

## Goal and checkpoint

- Checkpoint: `ai21labs/AI21-Jamba-Reasoning-3B-GGUF` @ `462e08a43c3c32f6b8b85f79ff0796e484d7b65a` (Apache-2.0, arch `jamba`). Files: `jamba-reasoning-3b-F16.gguf` (6.40 GB), `jamba-reasoning-3b-Q4_K_M.gguf` (1.93 GB). No Q8_0 in the repo; the F16 file is the first golden target (exact evidence without K-quant numerics).
- Downloading to `E:\_models\jamba3b-f16` (SHA-256 check by `pull`).
- Oracle: llama.cpp at `36d818e16` (`examples/llama.cpp/llama.cpp/build-cpu-evalcb`).
- Done when: a short and a long teacher-forced F16 golden are both Exact, mutation checks fail, descriptor Admitted with a STATUS row. Until then NotAdmitted (CLAUDE.md rule 14).

## Contracts this must satisfy (llama.cpp 36d818e16)

- **Layer kinds:** `hparams.is_recr_impl[i] = (n_head_kv(i) == 0)` (`src/models/jamba.cpp`, load). Recurrent layers run Mamba-1; the others run attention.
- **Per layer** (`jamba.cpp` graph): `cur = attn_norm(inpL)` (RMS); then Mamba-1 (recurrent) or attention; `ffn_inp = inpL + cur`; `cur = ffn_norm(ffn_inp)` (RMS); FFN; `l_out = ffn_inp + cur`.
- **Attention layers:** `build_qkv` (standard GQA, no bias known), **no RoPE** ("No RoPE :)" in the source), no QK norm, `kq_scale = 1/sqrt(head_dim)`, `wo` (no bias).
- **FFN:** if `ffn_gate_inp` exists, MoE: `build_moe_ffn` with **softmax** gating (`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`), `norm_w = false`, `expert_weights_scale` from the GGUF. Otherwise dense SiLU (`gate`, `up`, `down`).
- **Mamba-1 layer** (`src/models/mamba-base.cpp` `build_mamba_layer`, lines 9–140), with d_inner = `ssm.inner_size`, d_state = `ssm.state_size`, dt_rank = `ssm.time_step_rank`, d_conv = `ssm.conv_kernel`:
  1. `xz = ssm_in · x` (`[2*d_inner]`); `x` = first d_inner, `z` = second.
  2. Causal depthwise conv on `x` over `d_conv` (state `d_conv-1`), **plus a bias** (`ssm_conv1d.bias`), then **SiLU**.
  3. `x_db = ssm_x · x` (`[dt_rank + 2*d_state]`): `dt` = first dt_rank, `B` = next d_state, `C` = last d_state.
  4. **RMS norms** (Jamba only, `ssm_dt_norm`, `ssm_b_norm`, `ssm_c_norm`): `dt = RMS(dt)`, `B = RMS(B)`, `C = RMS(C)`.
  5. `dt = ssm_dt · dt + ssm_dt.bias` (`[d_inner]`).
  6. **Selective scan** (`ggml_ssm_scan`, CPU branch for per-element decay, `ggml/src/ggml-cpu/ops.cpp` ~line 10303): per channel `i` (head_dim 1, n_head = d_inner) and state element `k`: `dtp = softplus(dt_i)`; `dA = exp(dtp * A[i, k])` (`ssm_a` is `[d_state, d_inner]`); `s[i,k] = dA * s[i,k] + (x_i * dtp) * B[k]`; `y_i = sum_k s[i,k] * C[k]`.
  7. `y = y + x * ssm_d` (`ssm_d` `[d_inner]`, D skip on the post-conv `x`).
  8. Gate: `y = silu(z) * y` (`ggml_swiglu_split(z, y)`), then `ssm_out · y` (`[d_inner -> n_embd]`).
  - State per layer: conv `(d_conv-1) x d_inner`; ssm `d_state x d_inner`, updated in place.
- **Output:** `output_norm` (RMS), `output` (lm head). No logit scale.
- **Shapes (from `jamba.cpp` load, to confirm in step 3):** `ssm_in` `{n_embd, 2*d_inner}`; `ssm_conv1d` `{d_conv, d_inner}` (+ bias `{d_inner}`); `ssm_x` `{d_inner, dt_rank + 2*d_state}`; `ssm_dt_norm` `{dt_rank}`; `ssm_b_norm` / `ssm_c_norm` `{d_state}`; `ssm_dt` `{dt_rank, d_inner}` (+ bias `{d_inner}`); `ssm_a` `{d_state, d_inner}`; `ssm_d` `{d_inner}`; `ssm_out` `{d_inner, n_embd}`.

## Reuse map

| Need | Existing | Status |
|---|---|---|
| Causal depthwise conv + state | `GdnKernels.CausalDepthwiseConv1dDecode` (tap k=0 oldest; no bias; no activation) | reuse; add the bias and SiLU as separate steps. The Ling conv taps needed a transpose from the GGUF `[kernel, 1, channels]` layout (taps fastest); check the Jamba `ssm_conv1d` layout (`{d_conv, d_inner}`) at load |
| RMS norm | `FastNorm` / `SimdKernels.RmsNorm` | reuse |
| Mamba-2 mixer pattern (per-layer state, init, reset, decode hook, prefill exclusion) | `ForwardPass.Mamba2.cs`, `ForwardPass.Kda.cs` | pattern to mirror (a new partial file) |
| Selective scan | Mamba-2 scan inside `Mamba2Mix` (per-head scalar decay) | **not reusable**: Mamba-1 has a per-(channel, state) decay `A[i,k]` and no per-head scalar. Write `Mamba1Kernels.Scan` |
| MoE softmax, dense SiLU FFN, attention GQA | `ForwardPass.Moe.cs`, dense FFN, `Decode` attention | reuse; attention needs no RoPE (`NoRopeLayerStep` exists; confirm its semantics) |
| Hybrid per-layer dispatch and zero-KV append | Mamba-2 and KDA hooks in `ForwardPass.Decode.cs` | reuse |

## Steps

- [x] **1. Read llama.cpp** (`jamba.cpp`, `mamba-base.cpp` `build_mamba_layer`, ggml scan Mamba-1 branch). Done 2026-11-28.
- [x] **2. Download the F16 checkpoint** to `E:\_models\jamba3b-f16` (in progress 2026-11-28; 5.96 GiB).
- [x] **3. Metadata and tensors.** `list-metadata` and `list-tensors`: layer pattern (`head_count_kv` per layer), `ssm.*` keys, expert counts and the expert period, tensor shapes of `ssm_conv1d`, `ssm_a`, `ssm_x`, `ssm_dt`, `ssm_dt.bias`, bias presence on attention, RoPE dims. Confirm each "to verify" item before coding.
- [x] **4. `Mamba1Kernels` (CPU)** (done 2026-11-28: `Mamba1Kernels.SelectiveScan` and `Softplus`; `Mamba1ScanTests` 4 of 4; scalar-decay mutant fails 3 of 4). Original step text: the conv-with-bias-and-SiLU step is a small helper; the scan (per channel, per state element, the equations above) with a naive double-precision reference test over several shapes (`d_inner`, `d_state`, tokens), varying `A` and `dt`. Mutation: scalar decay (`A[i,0]` for all k) must fail; a missing softplus must fail.
- [x] **5. Mamba-1 mixer** (`ForwardPass.Mamba1.cs`): ssm_in split, conv (bias, SiLU), ssm_x split, dt/B/C RMS norms, ssm_dt with bias, the scan, D skip, SiLU(z) gate, ssm_out. Per-layer conv and ssm state; reset; decode hook; batched prefill excluded (token by token).
- [x] **6. Attention without RoPE** for the attention layers (`NoRopeLayerStep` or an explicit flag; check the decode path's use of `NoRopeLayerStep`). Test: the attention layers' RoPE is off.
- [x] **7. Engine wiring:** per-layer kind from `head_count_kv` (zero means Mamba-1), zero-KV append on Mamba layers, `HasRecurrentState` includes Mamba-1 (no partial rewind, token-by-token prefill), MoE softmax with `norm_w` false.
- [x] **8. Descriptor** `JambaArchitecture` (Admitted 2026-11-28, `Id` `jamba`), registered; facts and literal baselines regenerated with the reason recorded.
- [x] **9. Goldens (F16, llama-server 36d818e16):** short prompt `The capital of France is` (16 tokens) and the 158-token Harwick passage (32 tokens). `admit-arch --golden` on the merged file.
- [x] **10. Mutation checks on the golden:** scalar decay in the scan, no D skip, no SiLU(z) gate, RoPE on attention. Each must change the verdict.
- [x] **11. Admission** only if both cases are Exact (else NotAdmitted, recorded under the owner's near-tie decision): STATUS row, descriptor Admitted, snapshot, timed CLI runs (3 runs, median).

## Open questions (resolved 2026-11-28; answers in the log)

- Whether `ssm_conv1d.bias` and attention biases are present, and the exact `ssm_conv1d` layout (`{d_conv, d_inner}` in llama; confirm the GGUF dims order).
- The `head_count_kv` array and whether it marks the Mamba layers as 0.
- The MoE layer rule (`ffn_gate_inp` presence) and the expert count/used.
- Whether `ssm_a` is stored as `-exp(...)` already (llama uses `A` directly in `exp(dt*A)`; the GGUF converter's sign convention decides the sign of the decay).

## Log

- 2026-11-28: scout `ai21labs/AI21-Jamba-Reasoning-3B-GGUF` (arch `jamba`, Apache-2.0): F16 6.40 GB, Q4_K_M 1.93 GB, no Q8_0. Engine has no Mamba-1 path (`grep` for `build_mamba_layer`, `ssm_x`, `selective_scan` found nothing in `src`); the Mamba-2 scan is a per-head scalar decay.
- 2026-11-28: F16 download verified (SHA-256 `c01db90a9f68...`, 6.40 GB). `list-metadata`: `block_count` 28, `ssm.inner_size` 5120, `ssm.state_size` 16, `ssm.time_step_rank` 160, `ssm.conv_kernel` 4, `head_count` 20, `vocab_size` 65536, `layer_norm_rms_epsilon` 1e-6; `tokenizer.ggml.model` llama (SentencePiece). The prompt ids equal `llama-tokenize`'s, BOS first.
- 2026-11-28: open questions answered from the GGUF and the golden. `ssm_conv1d.bias` is present on the 26 Mamba blocks (`[5120]`); the attention blocks have no bias tensors; `head_count_kv` is 0 on the Mamba blocks and non-zero (one KV head, `attn_k` `[2560, 128]`) on blocks 7 and 21; no block has `ffn_gate_inp`, so the FFN is dense and `IsMoE` is false. `ssm_a` is used directly in `exp(dt*A)`: the Exact golden confirms it, the converter was not read.
- 2026-11-28: the first bypass run (`admit-arch`) threw `DivideByZeroException`: the KV head count came from the Mamba-2 array only, which is 0 here. Fixed by taking the maximum over the layer array for Mamba-1 models. The next run failed on `blk.0.ffn_gate_inp.weight`, fixed by the dense override.
- 2026-11-28: golden (llama.cpp 36d818e16 CPU, teacher-forced), `admit-arch --golden`: PASS (Exact). `france-capital` 16 of 16, `harwick-history` 32 of 32. Mutants, one at a time, each restored and rebuilt: scalar decay gives NearTie (harwick 29 of 32); no D skip gives Diverged (harwick 23 of 32, france 13 of 16); no SiLU(z) gate gives Diverged (0 of 32, 0 of 16); RoPE on attention gives Diverged on harwick (21 of 32), france still 16 of 16. So only the long prompt catches the RoPE mutant.
- 2026-11-28: `stingray run` failed where the bypass had passed. The loader set `IsHybridSsm` from the `ssm.*` probe, so the planner chose `CpuHybridGdn` and `CreateDense` threw "Unsupported forward pass kind 'CpuHybridGdn'". Fixed in `Core/ModelGraph.cs` (Mamba-1 is excluded from `IsHybridSsm`, as Mamba-2 and ShortConv are) and in `Engine/Architectures/CommonForwardPassFactory.cs` (Mamba-1 layers go to the dense pass). Lesson: `admit-arch` and the golden test bypass the planner, so `run` needs its own check.
- 2026-11-28: timed CLI runs after the planner fix (`stingray -m <F16> -p "The capital of France is" -n 64 --temp 0 -g 0`, three runs): decode 6.0, 6.1, 5.8 t/s (median 6.0); prefill 5.5, 5.7, 5.5 t/s for 45 tokens, token by token. Batched Mamba-1 prefill is not written; it is the next perf item if Jamba is worked on.
- 2026-11-28: admitted. STATUS row added; `docs/WHAT-YOU-CAN-DO.md` and `docs/00-current-work.md` no longer list Jamba as unsupported or not planned. Pushes are held under the owner's push-hold decision; this work is committed locally only.
- 2026-11-28, performance pass 1 (CLAUDE.md rule 7). Batched Mamba-1 prefill: `Mamba1Prefill` in `ForwardPass.Mamba1.cs`, called from the batched trunk in `ForwardPass.PrefillCore.cs`; the projections are batched over the chunk, the conv, dt/B/C norms and gate run per token in order, and the scan takes the chunk (it walks tokens itself). The decode step is the same function with one token, so the duplicated body is gone. Golden Exact 16/16 and 32/32; stepwise-vs-prefill max |diff| 0.
- Timed (CPU, 45-token prompt, three interleaved pairs, batched vs `STINGRAY_RECURRENT_BATCHED_PREFILL=0`): batched prefill 6.9, 6.9, 6.8 t/s; per-token 5.3, 5.5, 5.4 t/s. Median 6.9 against 5.4, about 1.28x. Decode after the DRY change: 5.9, 5.9, 6.0 t/s (before: 6.0 median), within noise.
- Profile (`STINGRAY_PROFILE_PREFILL=1`, batched, 45 tokens): FFN batched GEMM 3047 ms (49%); Mamba-1 mixer 3073 ms (50%), timed under the recurrent-mixer slot the Mamba-2 path uses (the report's "Attention" label). Estimate from parameter counts: the mixer's GEMMs are about 96 GFLOP, roughly 1.9 s at the ~52 GFLOPS the FFN GEMMs reach. The remaining ~1.2 s is scalar work; the scan's `exp` is the largest part, about 96M calls for this prompt (45 tokens x 5120 channels x 16 states x 26 layers).
- Open perf items, not started: (a) the scan's `exp`: vectorise, or use a faster exp, and keep the change only if the golden stays Exact and the timing improves (measure with medians); (b) the batched F16 GEMM throughput (~52 GFLOPS here) is an engine-wide item, not Mamba-specific; (c) a timed 158-token prompt is not yet measured.
- 2026-11-28, performance pass 2: the scan's decay `exp` vectorised. `Mamba1Kernels.SelectiveScan` runs eight state elements per vector when the state length is a multiple of 8 (`ScanRowVector`, using `SimdKernels.ExpApprox256`, relative error about 1.5e-7 against libm `expf`); other lengths keep the scalar loop. The lane sum is in a different order, so the last bits can differ from the scalar path.
- Checks: golden Exact 32/32 and 16/16, stepwise-vs-prefill max |diff| 0. `Mamba1ScanTests` 4 of 4 with the vector path. Mutant (decay removed from the vector path): 2 of 4 fail (state 8 and 16); the scalar case (state 4) still passes; restored 4 of 4.
- Timed (CPU, three interleaved pairs, baseline binary from before the change): 45-token prompt, prefill 7.1, 7.0, 7.1 base against 7.1, 7.6, 7.6 vector; decode 6.0, 6.0, 6.0 base against 6.2, 6.3, 6.2 vector (+3%, 8-token and 64-token runs). 197-token prompt (the CLI's count for the passage text), `-n 8`: prefill 7.9, 7.8, 7.9 base against 8.6, 8.5, 8.6 vector (+9%).
- The vector gain is about 9% prefill on the long prompt. The scan's `exp` was a small part of the trunk, so the remaining mixer cost is mostly the batched GEMMs (see the perf-pass 1 profile).
