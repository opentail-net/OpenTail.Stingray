# Prefill numerics investigation, 2026-10-02

> Completed items moved to [../done/2026-10-02-prefill-numerics-investigation-completed-items-2026-10.md](../done/2026-10-02-prefill-numerics-investigation-completed-items-2026-10.md) on 2026-10-31. This file keeps only the open items; a finished item that still has an open child stays here with it.

## Checklist

**Question:** are the fast (chunked/batched) prompt-processing paths less accurate than the
per-token path, enough to justify slower defaults?

**Outcome:** no. The per-token path is reproducible, not more precise. Decisions taken:
- [ADR-0002](../reference/adr-0002-hybrid-gdn-mtp-chunked-prefill.md): chunked prefill allowed
  for hybrid-GDN models with an MTP head.
- [ADR-0003](../reference/adr-0003-cpu-int8-prefill-default.md): int8 prefill is the CPU default
  for dense models.

**Method** (reusable): [numerics-investigation-method.md](../reference/numerics-investigation-method.md).
**Code to reproduce:** [patches/2026-10-02-prefill-numerics](../4-performance/patches/2026-10-02-prefill-numerics/README.md).

Model for the experiments: Ornith-1.0-9B Q4_K_M (`qwen35` hybrid-GDN, same trunk as the
Qwen3.6/3.8-27B MTP checkpoints, no MTP head). The work was reviewed step by step with an
outside reviewer (ChatGPT); its main contributions are marked "(reviewer)".

## Starting point

`HybridGdnForwardPass.Prefill` excluded models with an MTP head from the chunked prefill path. The
code comment said the chunked recurrence "is not bit-exact", and that this flipped a knife-edge
token in `MtpDecoder_GreedyParity_LlamaCpp`, so MTP models "stay on the byte-exact per-token
scan". Cost: Qwen3.8-27B prefill ran at its decode rate (2.1 t/s, 0.07x of llama.cpp).
Separately, int8 prefill had been off by default since 2026-10-01 (`7791e3c9`) for the same kind
of "exact parity" reason.

## Steps

### 1. Evidence gathering (code and history)
- The gate cites one test. That test's checkpoint (`Qwen3.6-27B-MTP-Q4_K_M.gguf`) is not on this
  machine, so the flip was never re-verified after the gate went in, and no logit margin was ever
  recorded.
- The test already disagrees with llama.cpp **at the first generated token on the per-token path**
  (`<|im_end|>` vs `\n`). It realigns at `<think>` and compares 60 bytes.
- The gate's comment was stale: the chunked path also batches projections (and, from `a61f53ab`,
  the dense FFN), not only the recurrence. On Qwen3.6-35B the logit gap was unchanged with the
  recurrence swapped back to sequential (`e0558a87`).
- Vulkan and CUDA batched prefill never had the MTP exclusion.

### 2. llama.cpp's own recurrence (reviewer)
b10306 (vendored, `tools/llama.cpp/VERSION`) runs the fused CPU GDN op sequentially over tokens
within each head. So our per-token recurrence is the closer match to llama.cpp's *recurrence*,
but "exact" only ever meant "same as our own decode".

### 3. Attribution matrix design
- Temporary switches inside `PrefillChunked` toggle each change independently: recurrence (R),
  projections (P), FFN (F), all on (E = production).
- Reference A = per-token decode path, with logits captured at **every** prompt position
  (teacher-forced).
- **Sanity config S** (everything per-token inside the chunked path) must equal A bit for bit:
  it did, every prompt.
- Metrics per position: top-1/top-2 margin m, δ = max|Δ logit|, the certificate m > 2δ
  (reviewer: provably no flip), and a tight version m > |Δtop| + max|Δrest| (reviewer).
  Also argmax flip, cosine, KL and top-5 overlap.

### 4. First result: short prompts
On 13-24-token prompts, P and F are bit-identical to A: below 64 tokens the batched path uses
the same int8 kernel as decode, and the packed F32 GEMM starts at 64. So the recurrence alone
explains short-prompt drift, and it was large for a "reorder": δ up to 2.5, cosine 0.9958.

### 5. Higher-precision recurrence reference D
Added `XDblRec`: the GDN recurrence in FP64 (state in FP64), everything else as A.
- Finding: **A itself is as far from D as R is** (e.g. δ 1.10 vs 0.58, 0.75 vs 1.04, 1.30 vs 3.37).
- At a knife-edge position (short1, pos 7) the chunked path agreed with D and the per-token path
  didn't.

Reviewer: D is a "higher-precision recurrence reference", not truth; keep teacher-forced
comparison for diagnosis and generated behaviour for impact.

### 6. Full matrix, prompt as the statistical unit (reviewer)
41 prompts: 30 short chat prompts, 8 x 500 tokens and 3 x 1200 tokens of repo text. Bootstrap
CIs over prompts, not positions.

| Measure | Result |
|---|---|
| R vs A distance to D, median log-ratio of KL | **0.00 [-0.04, +0.06]**; R closer on 20/41 prompts |
| Top-token flip rate vs D | A 1.61%, R 1.44% |
| Flips at certified positions (m > 2δ) | **0** across 8,197 positions x 8 comparisons |
| Vulnerable positions (m <= 2δ) | ~28% (2δ), ~16% (tight) |
| A/R disagreements tie-broken by D | short R 5 / A 3, med R 37 / A 35, long R 31 / A 54 (3 prompts, correlated) |
| Flip rate vs A, med / long | chunked recurrence 1.82 / 2.42%, batched projections 2.25 / 2.64%, batched FFN 1.72 / 2.53%; A vs D itself 1.92 / 2.03% |

Every reordering produces the same class of drift. The only tilt toward A is on the 3 long
prompts, while the KL ratio on those same prompts is neutral (1.01x).

### 7. GDN probe: born in the recurrence, or amplified downstream? (reviewer)
At each GDN layer, inside the D run, also ran the FP32 sequential and FP32 chunked recurrences
**on identical inputs and state**:
- Local output error vs FP64: sequential 2-4e-7, chunked 1.3-3e-7, chunked vs sequential 2-4e-7.
  Final state: chunked also closer to FP64, e.g. 4.3e-7 vs 5.7e-7 at 500 tokens.
- End-to-end hidden divergence grows from ~1e-4 (layer 0) to 3-5e-2 (layer 31), at the same
  rate for sequential-vs-FP64 and chunked-vs-FP64.

So the drift is downstream amplification of FP32-epsilon differences. The chunked recurrence
is not the source, and is marginally more accurate.

### 8. Prefill -> decode continuity (reviewer)
Prefill N tokens with each path, then 16 teacher-forced single-token decode steps. Chunked-vs-
per-token δ at the last prompt position -> first decode step: 0.40 -> 1.02 (24 tokens),
0.49 -> 0.77 (19), 0.60 -> 0.42 (500), 0.81 -> 0.86 (1200). Per-token-vs-D at the same steps:
0.40 -> 1.10, 0.38 -> 0.73, 0.44 -> 0.41, 0.80 -> 0.93. No discontinuity at the handover. In the
24-token prompt the first decode step is the `<think>` boundary token, and **both** FP32 paths
flip against D there: the receipt's knife-edge is model-intrinsic FP32 noise.

### 9. The two KL outliers and the row check
Two isolated positions dominated the KL tails:
- long40 pos 541: KL 13.8; only batched-projection configs.
- long38 pos 751: every perturbation moved away from A.

To tell "GEMM bug" from "unstable point", each projection at row 541 (and control row 300) was
compared with an **FP64 dot of the dequantized weights and the actual FP32 activations**:

| Row | Batched GEMM (F32 activations) | Per-token decode matvec (int8 Q8_KS activations) |
|---|---|---|
| 541 | mean 9.2e-7, worst 1.5e-6 | mean 1.2e-2, worst 8.3e-2 |
| 300 | mean 9.2e-7, worst 1.3e-6 | mean 1.1e-2, worst 6.0e-2 |

The per-token "exact" path is the noisiest component measured, about 10^4 above the GEMM and the
recurrences, because the decode matvec quantizes activations (as llama.cpp's does). Position 541
is an unstable point where that int8 noise tips the prediction. This also means D (FP64
recurrence on top of int8 projections) was never full truth; E looked "farther from D" because
D inherits A's projection noise.

### 10. int8 default interaction
With int8 prefill on, the hybrid chunked path is **bit-identical** to int8 off (Q4_K): its
batched dispatch matches its per-token path for these weights. No repeated-token collapse (the
2026-08-07 failure, guarded in `ForwardPass` only), so the matrix numbers stand. RWKV is not
verified (no checkpoint).

### 11. ggml cross-check on identical rows (reviewer's request; done 2026-10-02)
The vendored b10306 ggml was called directly (`ggml-base.dll`, `ggml-cpu-haswell.dll`:
`ggml_get_type_traits_cpu` quantizer and `vec_dot`) on real SmolLM2-1.7B Q4_K/Q6_K rows, with
real layer-0 activations and synthetic outlier-heavy ones (amax/rms 25-90). Everything was
compared against an FP64 dot of the dequantized weights.

| | ggml Q8_K (1 scale/256) | Stingray decode Q8_KS (1 scale/32) |
|---|---|---|
| Activation quantization error | 2.1-3.5% | 0.8-1.3% |
| Q4_K projection error | 0.6-4.5% | 0.3-1.6% |
| Q6_K projection error | 2.1-13% | identical to ggml, bit for bit |
| Kernel error beyond quantization | 0 | 0 |

So the ~1e-2 per-projection error seen in step 9 is normal int8 activation noise. llama.cpp's own
is about 2.5x larger on the same rows. Our batched Q4_K prefill (repacked Q4_Kx8 GEMM) uses ggml's
Q8_K format. `Q1_0`/`Q2_0` dequantization is bit-identical to ggml's `to_float` on 786k random
values. Harness: `harness/ggmlx` in the reproduction kit.

## Conclusions

1. "Reproducible" is not "more accurate". The per-token path is a deterministic control, not
   ground truth. Retired term: "exact". Names now: StrictSequential (A), ChunkedRecurrence (R),
   Optimized (E), DoubleGdnReference (D).
2. Numerical reference, defined per operation only: an FP64 dot over the dequantized stored
   weights and the supplied FP32 activations.
3. No systematic disadvantage, no certified flips, no pathological layer, no handover jump.
   Those were the predefined "really bad turn" criteria, and none was met.

## Open / follow-up
- [ ] 27B MTP validation: see [reference/adr-0002-hybrid-gdn-mtp-chunked-prefill.md](../reference/adr-0002-hybrid-gdn-mtp-chunked-prefill.md) (open follow-ups; owner of the MTP thread).
- [ ] Re-baseline `MtpDecoder_GreedyParity_LlamaCpp`: see ADR-0002 (open follow-ups).

### Follow-ups from the MoE audit (moved from docs/00-current-work.md, 2026-10-30)

- [ ] *(narrowed 2026-11-03: Q8_KS is finer than ggml's Q8_K by design, so aligning would make Stingray's activations coarser; the 0.69% gap to llama.cpp PPL is not explained by the activation quantiser alone, the per-weight-type dot comparison is still open.)* Our int8 prefill is not llama.cpp's: SmolLM2 F32 matches llama.cpp PPL to 0.03%, int8 is
      0.69% off, although llama.cpp also uses int8 activations. Check our Q8_KS (8 scales/256) vs
      ggml Q8_K (1 scale/256) per weight type; align where it differs
- [x] MoE: small prompts (N <= 32) through the folded decode-style dispatch (bit-identical to
      decode, fewer tiny GEMMs); measure. **Closed 2026-12-01 by measurement, no code change** (see the result bullet below).
  - **Scope read 2026-12-01 (reading only, no code change):** the batched MoE prefill is gated by `MoeBatchedPrefillSupported` (`ForwardPass.Moe.cs` line 648) and runs `MoeFfnBatched` (`ForwardPass.Moe.cs` line 764), called from `ForwardPass.PrefillCore.cs` line 561 (and from the batch-verify method at line 1215). Decode runs `MoeFfn` (`ForwardPass.Moe.cs` line 84), which calls `MoeFfnFolded` (line 297) for one token: its gate and up results for all active experts sit contiguously (scratch at `ForwardPass.cs` line 255). No code routes N <= 32 prompts through `MoeFfnFolded`. `MoeFfnFolded` is one-token, so routing a prompt through it means a loop over tokens, not one fused dispatch; a fused version across tokens would be a new routine. **Before any change, measure:** `MoeFfnBatched` against the per-token `MoeFfnFolded` route for N = 2, 8 and 32 on a small MoE checkpoint (OLMoE-1B-7B-0924-Instruct-Q4_K_M is the candidate; its location is to be confirmed), three interleaved runs per arm, equal output within each arm, CPU, and nothing heavy running alongside. If the folded route is not faster at any N, record that and close the item without a code change.
  - **Result 2026-12-01 (OLMoE-1B-7B-0924-Instruct-Q4_K_M from `F:`, CPU `-g 0`, `-n 16 --temp 0 --single-turn`, raw prompt through `--chat-template "{{ messages[0]['content'] }}"`, three interleaved runs per arm with the arm order flipped each round; "batched" is the default, "per-token" is `STINGRAY_MOE_BATCHED_PREFILL=0`):** prefill median, batched against per-token. N = 2: **21.0** (20.9, 21.6, 21.0) against **22.0** (20.3, 22.1, 22.0), no difference beyond the spread. N = 8: **53.8** (53.4, 53.9, 53.8) against **35.9** (34.8, 35.9, 36.2), about 1.5 times. N = 32: **104.9** (104.6, 105.3, 104.9) against **42.2** (42.2, 42.2, 40.2), about 2.5 times.
    - **Output:** the answer text is identical in all three runs of each arm and across the two arms at every N (the stats line is removed before comparing; the body md5 is the same in all 6 runs per N).
    - **What the per-token arm changes:** `STINGRAY_MOE_BATCHED_PREFILL=0` takes the whole prompt through the sequential trunk (attention included), and that trunk's MoE FFN is `MoeFfn`, which takes `MoeFfnFolded` for each token (`MoeFoldedDecodeEnabled` is true by default, and all three expert dtypes are folded-eligible: gate and up Q4_K, down Q6_K). So this is the folded decode-style route for every token. The comparison therefore measures the whole route, not the folded FFN alone.
    - **Conclusion:** the folded per-token route is not faster at any N tested, and is slower at N = 8 and 32, so the item closes with no code change. The current default (batched) stays.
    - **Decode after the batched prefill, rechecked at 64 generated tokens (N = 32, same protocol, three interleaved runs per arm):** the gap seen at 16 tokens (35.9 to 38.7 tok/s against 39.5 to 41.2 tok/s) shrinks to about 2%: batched 41.2, 41.9 and 42.1 tok/s (median 41.9) against per-token 42.2, 42.8 and 42.9 (median 42.8). The ranges just fail to overlap. The 6% gap at 16 tokens did not hold up, so this is recorded as a small, unexplained difference and is not pursued. The 64-token answers are identical in all six runs.
    - **Not checked:** whether the machine was quiet during the runs; the free RAM was 39 GiB before the run.

## Shared quantised kernels and RoPE rotations against their definitions (2026-12-01, no checkpoint)

These pin the shared CPU kernels to the definitions in the local ggml checkout (`examples/audio.cpp/external/ggml`), in double precision, on random inputs. They are formula checks: they say nothing about real-checkpoint numerics.

- **`SimdKernels.DotQ2K`** (float-input Q2_K dot, AVX2 on this host): `DotQ2KReferenceTests`, 3 of 3 pass against `dequantize_row_q2_K`. Mutation checks (swapped scale nibble, flipped minimum sign): 3 failures each. Not covered: the scalar fallback (private; runs only without FMA). The Q8_K variant was already pinned by `SimdKernelsQ2KQ3KGgmlFormulaTests`.
- **`SimdKernels.DotQ6K`** (float-input Q6_K dot): `DotQ6KReferenceTests`, 3 of 3 pass against `dequantize_row_q6_K`, with the activation rounding bounded by one Q8_K step (amax/127 per block). Mutation check (the offset-correction shift changed from 5 to 4): 3 failures. The Q8_K-activation variant runs inside this kernel and is checked here only to the rounding bound.
- **`SimdKernels.DotQ3K`** (float-input Q3_K dot; this kernel does not quantise the activations, so the tolerance is float summation only): `DotQ3KReferenceTests`, 3 of 3 pass against `dequantize_row_q3_K`, including the aux-word unpacking of the 6-bit scales. Mutation check (one bit of the scale mask changed): 3 failures. The Q8_K variants are pinned by `SimdKernelsQ2KQ3KGgmlFormulaTests`.
- **`SimdKernels.DotQ4K`** (float-input Q4_K dot, the most common quantisation in the model files and the "trusted" reference of the seam tests; exact float activations): `DotQ4KReferenceTests`, 3 of 3 pass against `dequantize_row_q4_K` with `get_scale_min_k4`. Mutation check (the minimum read from the super-block scale instead of dmin): 3 failures. This host takes the FMA path; the AVX-512 and scalar variants are not covered by this test.
- **`SimdKernels.DotQ8_0`** (float-input Q8_0 dot; exact float activations; other default-run tests use it as an oracle, so this checks the oracle itself): `DotQ8_0ReferenceTests`, 3 of 3 pass against `dequantize_row_q8_0` (value = qs[j] * d, 34-byte blocks). Mutation check (the scale read halved on the FMA body's line only; the scalar fallback is a separate line and was not mutated): 3 failures. This host takes the FMA path; the scalar fallback is not covered.
- **`SimdKernels.DotQ5K`** (float-input Q5_K dot; exact float activations): `DotQ5KReferenceTests`, 3 of 3 pass against `dequantize_row_q5_K` with `get_scale_min_k4` and the shifting high-bit mask. Mutation check (the minimum read from the super-block scale instead of dmin, inside the FMA body): 3 failures. The AVX-512 and scalar variants are not covered by this test.
- **`SimdKernels.BuildYarnRopeRow`** (the YaRN table used by the DeepSeek-2 GPU MLA path): `SimdYarnRopeTests`, 5 of 5 pass against `rope_yarn`, `rope_yarn_ramp` and `ggml_rope_yarn_corr_dims`. Mutation checks (magnitude correction dropped; ramp indexed by dimension): 4 and 3 failures. Not covered: DeepSeek-V3.2's own copy of the formula (`DeepSeek32ForwardPass.ApplyYarnRope`).

- **Cached RoPE rotations** (`ApplyRoPECached`, `ApplyRoPECachedNeox`, `ApplyRoPECachedPartial`, `ApplyRoPECachedNeoxPartial`): `RopeCachedReferenceTests`, 8 of 8 pass against a double-precision rotation that uses the same float table, with the pairing each kernel documents (consecutive pairs, half-split pairs, and partial rotation with the tail left unchanged, checked exactly). The full forms run their AVX loop and scalar tail (head sizes 64 and 36); the partial forms are scalar. Before this, no default-run test called any of the four. Mutation checks (one change per kernel: the sign mask of the consecutive AVX path, the NEOX AVX sine term, the partial pair count, the NEOX-partial sine term): 2 failures each, the two cases of that kernel. The table construction is not under test.
- **Not covered, and why:** `DeepSeek32ForwardPass.ApplyYarnRope` is a private instance method that reads five fields the constructor sets; the constructor takes a `GgufModel`, and no test builds the class. Reaching it needs a product refactor to a static helper. Deferred: DeepSeek-V3.2 is in `00-current-work.md`'s list of checkpoints that do not fit or do not exist. Trigger: the family returns to scope.

What this does not settle: the DeepSeek-2 Vulkan prefill cosine of 0.979 (`DeepSeek2GpuParityTests`). The CPU Q2_K decode matches its definition, so the gap is elsewhere in the Vulkan path or in the checkpoint's numerics.

- **`Dequantize.ToFloat32` for Q8_1** (src/OpenTail.Stingray.Cpu/Dequantize.cs): `DequantizeQ8_1ReferenceTests`, 3 of 3 pass, checking every element of 1 and 3 blocks against the `block_q8_1` struct (36 bytes: d at 0, s at 2, quants at 4..35; value qs * d). ggml's `dequantize_row_q8_1` is declared but commented out in `ggml-quants.h` and has no implementation in this checkout, so the struct is the reference. The struct comment defines s as d * sum(qs), a dot-product helper, so a second test checks that the output does not depend on s. Mutation checks: the quant read moved onto s (3 failures), and the scale made to depend on s (3 failures). The one existing check (`DequantizeMxfp4Tests.ToFloat32_DecodesQ8_1AndIq4Nl`) looked at one element.

- **`Dequantize.ToFloat32` for Float16** (`TensorPrimitives.ConvertToSingle`): `DequantizeFloat16ReferenceTests`, 2 of 2 pass, checking all 65536 bit patterns (counts 65536 and 65533, the second leaving a scalar tail) against a binary16 decoder written from the layout, not the `Half` type; infinities and NaN by class, finite values bit for bit, so the sign of zero counts. Before this, the only default-run test naming Float16 was the matrix-vector check. Mutation checks: the last source element dropped, and one output element negated: 2 failures each.

- **`Dequantize.ToFloat32` for TQ2_0 and TQ1_0** (ternary, 2.06 and 1.69 bits per weight): `DequantizeTernaryReferenceTests`, 4 of 4 pass against `dequantize_row_tq2_0` and `dequantize_row_tq1_0`, transcribed loop for loop with the same output order (the TQ1_0 multiply-and-shift digit extraction included, with uint8 wraparound). Mutation checks: the TQ2_0 shift changed (2 failures), and the TQ1_0 digit shift changed from 8 to 7 (2 failures). Before this, each dtype had one default-run file naming it.

- **`Dequantize.ToFloat32` for IQ1_S** (1.56 bits per weight): `DequantizeIq1SReferenceTests`, 3 of 3 pass. The decode is checked against `dequantize_row_iq1_s` (50-byte blocks; delta ±0.125 by the qh sign bit; scale 2k+1 from qh bits 12..14; 3-bit high index fields). The grid it indexes is ggml's `iq1s_grid` (2048 uint64 values in `ggml-common.h`). A test must not read `examples/`, which other machines lack, so the grid is pinned by the recorded SHA-256 of its values, little-endian, computed from the local header: `07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a`. The revision of that checkout is not recorded in this repo. Mutation checks: the delta sign bit (2 failures), the scale's +1 (2 failures), and one grid entry changed (the hash test fails; the decode cases do not reach that entry on this data, so the hash is what catches it).

- **`Dequantize.ToFloat32` for IQ1_M** (1.75 bits per weight): `DequantizeIq1MReferenceTests`, 2 of 2 pass against `dequantize_row_iq1_m` (56-byte blocks; the fp16 super-scale is assembled from the top nibbles of the four scale words). The grid is the same `iq1s_grid` pinned by the hash above. The test builds each block from a chosen valid fp16 d, because random scale bits can give NaN or infinity. Mutation checks: the delta selector bit (2 failures), and the packed-scale mask on the nibble for d (2 failures).

- **`Dequantize.ToFloat32` for Q5_0 and Q5_1** (common in real checkpoints): `DequantizeQ5ReferenceTests`, 4 of 4 pass against `dequantize_row_q5_0` and `dequantize_row_q5_1`, transcribed loop for loop (22- and 24-byte blocks; the fifth bit taken from qh at j and j+12; Q5_1 adds m). Mutation checks: the Q5_0 high-bit selector moved by one bit (2 failures), and m dropped from the Q5_1 high half (2 failures).

- **`Dequantize.ToFloat32` for IQ4_NL** (4.5 bits per weight): `DequantizeIq4NlReferenceTests`, 2 of 2 pass against `dequantize_row_iq4_nl`, with ggml's 16-entry `kvalues_iq4nl` written as literals from `ggml-common.h`, not read from `IqCodebooks`. Mutation checks: the low-nibble lookup masked to three bits (2 failures), and the high-nibble lookup masked the same way (2 failures).

- **`Dequantize.ToFloat32` for BFloat16**: `DequantizeBf16ReferenceTests`, 1 of 1 passes, checking all 65536 bit patterns, bit for bit, against `ggml_compute_bf16_to_fp32` (the 16 bits moved to the upper half of a 32-bit word). Mutation checks: the byte order swapped, and the shift changed to 15 (1 failure each).

- **`Dequantize.ToFloat32` for Q2_K**: `DequantizeQ2KReferenceTests`, 2 of 2 pass against the same `dequantize_row_q2_K` transcription that `DotQ2KReferenceTests` uses for the dot kernel. The Dequantize path is the one that loads Q2_K weights, and that earlier test does not reach it. Mutation checks: the minimum read from the low nibble (2 failures), and the first sub-block's minimum sign flipped (2 failures).

**Next candidates (2026-12-01, not started):** every dtype that had a single default-run file naming it (IQ1_M, IQ1_S, TQ1_0, TQ2_0, Q8_1, Float16) now has a definition check. The thinnest remaining, by the count of default-run files that name them: `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `NVFP4`, `PQ2_0`, `PTQ1_0` (two each; Q5_0 and Q5_1 are checked now, see above). Naming is still not a definition check, so each needs its own look at the ggml reference. Naming is not a definition check. Each needs its own look at ggml-quants.c before a test is written; the post-2025 types already have hand-built ggml checks in `DequantizeCurrentTypesTests`.
