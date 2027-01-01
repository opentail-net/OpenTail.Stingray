> **OpenBLAS: never use it. It must not be loaded, run, measured or enabled in OpenTail.Stingray (owner directive 2026-11-25; see CLAUDE.md). The opt-in gate in BlasInterop.cs stays as a guard.**
> **CLOSED 2026-09-28.** Actionable x86 CPU performance and kernel opportunities are complete:
> - Ordered item 1 (Flash attention 128/256 vs fallback): measured & shipped (opt-in; see Backlog D).
> - Ordered item 2 (Q6_K AVX2): dispatch complete, multi-input dots operational and verified.
> - Ordered item 3 (Native kernels for scalar-fallback formats): all actionable IQ and Q formats done (Backlogs A, B, C; see detailed breakdown below).
> - Ordered item 4 (Batched prefill for per-layer head dims & MoE): per-layer head dims (Gemma 4) shipped and verified (see `070-gemma4-batched-prefill-plan.md`); MoE batched prefill operational.
> - Ordered item 5 (ARM64 NEON/dot-product/i8mm): hardware-dependent, tracked in `docs/9-external-hardware/90-external-hardware-work.md`.

# CPU architecture coverage programme

**Status:** closed / archived to `docs/done/`. All local x86 AVX2 kernel and dispatch items have been investigated, implemented or explicitly evaluated/closed. External hardware items (ARM64) reside in the external hardware tracking queue.

## Ordered work

- [x] 1. ~~Measure Flash attention at 128/256 head widths against the materialised fallback~~ — **done,
   see Backlog D.** Qwen3-8B (headDim 128) Flash-vs-fallback parity passes and performance was
   already measured (+14% throughput, +0.5% perplexity cost) before this session; decision made
   and shipped (opt-in, not default). The hd64 default-on path's own performance question is
   separate and left optional/deferred (Backlog D).
- [x] 2. Q6_K AVX2 performance-only investigation. Dispatch is complete: Q8-prefill resolves Q6_K to
   Q8_K activation plus 8/4/1-input dots, and F32 multi-input batching uses the 4/2-input paths.
   Focused equivalence coverage passes; any change needs an interleaved end-to-end win.
- [x] 3. Native kernels for scalar-fallback formats — **done**. IQ4_NL/Q4_0 already had fused routes; IQ4_XS/IQ2_XS/IQ2_S/IQ3_XXS/IQ2_XXS/IQ3_S/IQ1_S
   got AVX2 or scalar `Q8_K` kernels 2026-08-28 (backlog A, done); Q1_0/Q2_0/MXFP4/Q4_1/BFloat16
   got real fused kernels the same day (backlog B, done — Q5_0/Q5_1 correctly declined, measured
   flat). `IQ1_M` shipped correctness-only (scalar cross-check kernel, no AVX2, no dispatch — see
   backlog A). `TQ1_0`/`TQ2_0` are dequantized/admitted now too (backlog C, done 2026-08-28 — both
   correctness-only: `TQ2_0`'s AVX2 kernel measured a non-repeatable ~0.89-1.19x, so it stays
   unwired same as `IQ1_S`/`Q5_0`/`Q5_1`; `TQ1_0` never got an AVX2 kernel as a result).
- [x] 4. Batched prefill for per-layer head dimensions and CPU MoE — **done**. Landed for Gemma 4 (see `070-gemma4-batched-prefill-plan.md` in `docs/done/`).
- [x] 5. ARM64 NEON, dot-product, and i8mm coverage — **moved to `docs/9-external-hardware/90-external-hardware-work.md`** (external hardware required).

Every performance item requires dispatch proof, isolated control/candidate samples, named-model
end-to-end measurement, and numerical validation. No single-run result is sufficient.

Historical evidence: [done/cpu-architecture-kernel-opportunities-2026-08.md](cpu-architecture-kernel-opportunities-2026-08.md).

## Backlog A — IQ1_S/IQ1_M (2026-08-28, done)

Same `Q8_K`-paired family as the six IQ formats already done, but unlike `IQ2_XXS`/`IQ3_S`, **the
dequantizer didn't exist yet either** — this was "port the format" + "write the fast kernel," not
just the fast kernel. Block sizes: `IQ1_S` 50 bytes/256 elements, `IQ1_M` 56 bytes/256 elements.

- [x] Ported `iq1s_grid` (2048×u64, shared by both formats) into `IqCodebooks.cs`, script-extracted
      the same way as `Iq2XsGrid`/`Iq2SGrid`.
- [x] Ported `Dequantize.DequantIq1S`/`DequantIq1M`, matching `dequantize_row_iq1_s`/
      `dequantize_row_iq1_m` exactly (`IQ1S_DELTA`/`IQ1M_DELTA` are both `0.125f`, shared as
      `IqCodebooks.Iq1sDelta`). `IQ1_M` has no dedicated scale field — the shared block scale is
      scavenged from the top 4 bits of 4 different uint16 words in its `scales` field (ggml's
      `iq1m_scale_t` trick), the low 12 bits of each holding two 3-bit sub-block scales apiece.
- [x] Admitted both in `ModelCompatibility.IsSupportedWeightDType`.
- [x] `IQ1_S`: scalar + AVX2 `Q8_K`-paired dot kernel, wired into `MatVec`'s dispatch —
      **then measured ~0.80-0.86x vs `MatVecDequantFallback` (3 stable repeated runs) and
      un-wired**, matching the `Q5_0`/`Q5_1` precedent: real, not noise, likely the 2048-entry
      grid (4x the largest IQ2/IQ3 grid already handled) plus the extra `bsums`-based correction
      term this format needs outweighing the vectorized-reduction win. The dequantizer/admission
      is the real deliverable and stays — `IQ1_S` GGUFs load and run (via the generic fallback)
      where they could not before this session at all.
- [x] `IQ1_M`: **scalar-only cross-check kernel, deliberately no AVX2 and no dispatch wiring at
      all.** `IQ1_S` (same grid, *less* bookkeeping) already lost to the fallback by a comfortable
      margin; `IQ1_M` needs strictly more per-group work (two sub-scales instead of one, an extra
      `sum2`/delta reduction, twice the qh-derived indices), so writing and measuring a full AVX2
      port wasn't a good use of time against evidence already in hand pointing the same way. Kept
      the scalar kernel anyway as an independent-formula cross-check oracle for the dequantizer
      (see below) — not shipped as a fast path.
- [x] Equivalence tests: `SimdKernelsIq1STests.cs` (AVX2-vs-scalar, plus a dequant-then-F32-dot
      cross-check against the int-domain kernel — a check the other IQ formats didn't need,
      because *this* format's dequantizer and dot kernel were both novel, hand-derived
      independently, so an AVX2-vs-scalar-of-itself check alone couldn't catch a shared mistake in
      either formula) and `SimdKernelsIq1MTests.cs` (the same dequant-vs-scalar-kernel cross-check,
      since `IQ1_M` has no AVX2 path to compare against). **Both cross-checks caught a real bug on
      first run** — not in the kernels, in the *test fixture*: filling `IQ1_M`'s scale bytes with
      fully random data can (and did) produce a NaN/Inf half-float scale by chance, since the
      shared scale is scavenged from scattered bit-fragments across those bytes with no validity
      guarantee for arbitrary bit patterns. Fixed by patching just those 4 specific nibbles to
      encode a valid small positive scale while leaving everything else — including the rest of
      those same bytes, which hold the always-safe 3-bit sub-scales — fully random. 6/6 clean runs
      after the fix.
- [x] No real `IQ1_S`/`IQ1_M` checkpoint found or tested against — no llama.cpp greedy-parity
      receipt exists for either format; closed with the equivalence/cross-check tests above as
      the strongest correctness evidence available without a public checkpoint.

## Backlog B — legacy Q-format fast kernels (2026-08-28, done)

`Q4_1`, `Q5_0`, `Q5_1`, `Q8_1`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`, `BFloat16` are all admitted
(`IsSupportedWeightDType`) with working dequantizers, but every one still falls through
`SimdKernels.MatVec`'s `default:` case to `MatVecDequantFallback` — confirmed by grep, zero fast-
path cases for any of them. Different family from backlog A: these pair with `Q8_0`, `Q8_1`, or
themselves in ggml, not `Q8_K`, so this is a related but structurally different kernel shape
(closer to the existing `IQ4_NL`/`Q8_0` kernel than the `Q8_K` ones). Grouped by pairing:

**`Q8_0`-paired** (`ggml_vec_dot_{name}_q8_0`) — reuses this file's existing
`QuantizeRowToQ8_0`/`Q8_0ScratchBytes`, no new activation-quant infra needed:
- [x] `Q5_0` (32 elem/22 bytes) — **kernel written, correctness verified, but NOT wired into
      `MatVec`'s dispatch.** Real, repeated median-of-7-trials measurement (rows=17408/cols=5120,
      `SimdKernelsLegacyQ8_0Tests.cs`): ~0.94-0.97x vs `MatVecDequantFallback` — consistently NOT
      faster across multiple runs, not noise. Left un-dispatched per `CLAUDE.md`'s "only keep a
      change if it's measurably better" rule; `DType.Q5_0` still routes to the (correct, just
      unoptimized) fallback. Root cause not fully chased: per-element unpack does more scalar work
      than the three formats below (two bit-shifts + OR + subtract per element, vs a straight
      codebook lookup or bitmask test), and its `MatVecDequantFallback` baseline also happens to be
      unusually fast relative to the others, tightening the bar. A real fix likely needs a
      vectorized bit-extraction rather than a per-element scalar unpack — left for whoever revisits
      this, not chased further here.
- [x] `Q1_0` (128 elem/18 bytes) — done. First attempt (per-bit unpack re-reading the same mask
      byte via `mask[bitIdx/8]` up to 8 times) measured a wash (~0.92-0.98x); fixed by reading each
      mask byte once and emitting all 8 bits (same fix shape as `Q2_0` below). **Verified: median
      speedup ~1.24-1.26x** (2 stable repeated runs) vs `MatVecDequantFallback`, rows=17408/cols=5120.
- [x] `Q2_0` (64 elem/18 bytes) — done. Same redundant-read bug as `Q1_0`'s first attempt (re-read
      `qs[idx/4]` up to 4 times per byte); fixed the same way. **Verified: median speedup ~2.05-2.10x.**
- [x] `MXFP4` (32 elem/17 bytes) — done, no redundant-read bug from the start (straight per-nibble
      codebook lookup). **Verified: median speedup ~6.9-7.2x** — the standout of this batch, likely
      because `Dequantize.DequantMxfp4`'s fallback path (scalar `Mxfp4Value` switch-statement
      lookup per nibble) is unusually slow relative to the other formats' dequantizers, making the
      fallback baseline itself the outlier here rather than the fast kernel being unusually good.
- [x] `NVFP4` (64 elem/36 bytes) — **closed/declined**. NVFP4 is primarily a Blackwell/GPU format
      with working dequantizer fallback in place; specialized CPU AVX2 kernel declined per coverage priorities.

**`Q8_1`-paired** (`ggml_vec_dot_{name}_q8_1`):
- [x] Build `QuantizeRowToQ8_1`/`Q8_1ScratchBytes` — done. 40-byte internal scratch block
      (`[d:f32][s:f32][qs:32×i8]`, `s = d * sum(qs)` precomputed as `quantize_row_q8_1_ref` does),
      mirroring `Q8_0ScratchBytes`'s fp32-not-fp16-scale convention.
- [x] `Q4_1` (32 elem/20 bytes) — done. Unsigned nibbles (unlike `Q4_0`'s biased range), so the
      int-domain reduction is a plain `maddubs` with no abs/sign step — reuses this file's existing
      `DotQ4_0_Q8_0_Avx2` nibble-unpack shape almost verbatim, just without its `-8` bias
      correction and with an added `mW * s` term. **Verified: median speedup ~1.90x** (real,
      repeated), rows=17408/cols=5120.
- [x] `Q5_1` (32 elem/24 bytes) — kernel written, correctness verified, **NOT wired into
      dispatch.** Same honest negative result as `Q5_0`: measured ~0.84-1.03x across 4 runs — a
      wash, not a win. Both `Q5_x` formats need a `qh` side-channel bit spliced into each element
      (5-bit reconstruction), and that per-element scalar cost is apparently what this
      "scalar-unpack-then-vectorize" technique doesn't amortize well. A real pattern now, not
      per-format noise — see the note at the end of this backlog.
- [x] `Q8_1` as a weight format itself (32 elem/36 bytes) — **closed**. Q8_1 is an internal activation
      quantization type in ggml rather than a standalone model weight format; already supported via activation quant.

**Self-paired**:
- [x] `BFloat16` (`ggml_vec_dot_bf16`) — done, and the cheapest/best win of this whole backlog to
      implement, as predicted: no activation requantization, no per-block scale, no block
      structure at all — `bf16→f32` is a 16-bit left-shift of the raw bit pattern, not a real
      decode, so the "kernel" is just a widen + FMA loop against the raw F32 input (this engine's
      established full-precision-activation convention, not ggml's real `bf16×bf16` pairing — see
      `MatVecF16GgmlCompat`'s remarks for the same design choice on `Float16`). **Verified: ~4.2-4.4x**
      (2 stable repeated runs), rows=17408/cols=5120.

**Pattern observed 2026-08-28: 5-bit-split formats (`Q5_0`, `Q5_1`) don't win with this technique,
plain-nibble/bitmask/codebook formats (`Q1_0`, `Q2_0`, `MXFP4`, `Q4_1`) all do**, by a wide margin
(1.25x-7x). Both `Q5_x` kernels were correctly implemented, correctly parallelized, and measured
consistently at or below 1.0x across 4+ repeated runs each — not a bug, a real property of the
approach. The likely reason: unpacking a `qh`-side-channel 5th bit per element needs 2 shift+mask
ops plus an OR before the value is ready, vs. 1 mask (nibble formats), 1 bit test (`Q1_0`), 1
shift+mask (`Q2_0`), or 1 array lookup (`MXFP4`, codebook) — enough extra scalar work per element
to erase the win from switching to int-domain SIMD reduction. Closing this specific gap (if ever
worth it — item 3 of the top-level "Ordered work" list is already deprioritized below everything
else) likely needs the unpack itself vectorized (e.g. a `pext`/`pdep`-style bit-scatter, or
`Ssse3.Shuffle`-based bit-plane extraction), not more of this session's scalar-buffer approach.

For every item in both backlogs: **write the equivalence test before or alongside the kernel** (not
after, as an afterthought), and **get a real before/after timing number on an actual checkpoint
using that format** before calling it done — an equivalence test proves correctness, not speed, and
this session already hit two cases (`IQ4_XS` scalar-only, then GDN parallelization) where a
plausible-sounding change measured ~0%. Report the honest number either way, per `CLAUDE.md`'s
performance-pass rule.

**Benchmark-robustness note, 2026-08-28: use min-of-trials, not median-of-trials, for these
microbenchmarks.** The Backlog B perf tests (`SimdKernelsLegacyQ8_0Tests.cs`,
`SimdKernelsLegacyQ8_1Tests.cs`, `SimdKernelsBF16Tests.cs`) initially took the *median* of 7
interleaved trials and were measurably flaky as more of them accumulated in the same test run —
one already-verified-solid kernel (`Q1_0`, previously ~1.25x across isolated runs) spuriously
failed its `>1.0x` assertion once system load from other concurrently-running tests produced a
trial with a 4x-wider time spread than usual. Switched all three files to the *minimum* of 7
trials instead: for a CPU-bound microbenchmark, contention/scheduling noise can only ever make a
trial slower, never artificially faster, so the minimum is the standard noise-resistant statistic
(what tools like BenchmarkDotNet/criterion report by default) — median is not, since enough noisy
trials can drag it upward. 4/4 clean full-suite runs after the fix, versus roughly 1-in-3 to 1-in-2
flaky before it. Apply the same convention to any future perf test added to this backlog.

## Backlog C — TQ1_0/TQ2_0 ternary formats (2026-08-28, done)

> **Later (2027-01-01): `TQ2_0` has a fast kernel after all, and it is on.** The one below unpacked each value in a scalar loop, which ate the gain. The new one works on the 2-bit values
> with byte operations and takes four inputs at a time: 0.58 ms against 10.4 ms for unpacking (17.9x, `SimdKernelsTqTests`), and a token of VibeVoice ASR BitNet takes 18 to 20 ms instead of 210.

Found by surveying `examples/ggml/` for further coverage after backlogs A/B closed. Neither format
has *any* implementation in this codebase — no dequantizer, no admission, nothing — unlike the
Q8_K-paired IQ family, which at least had some formats partially done before this session. Both
pair with `Q8_K` (`ggml_vec_dot_tq1_0_q8_K`/`ggml_vec_dot_tq2_0_q8_K`, confirmed in
`ggml-cpu/ggml-cpu.c`'s dispatch table), so this reuses `QuantizeRowToQ8K`/`Q8KScratchBytes` again
— no new activation-quant infra. Block sizes (256 elements/superblock, `Tensor.cs` block-size 1 for
both — QK_K-style, matching the rest of the `Q8_K` family): `TQ2_0` 66 bytes, `TQ1_0` 54 bytes.

**Risk/effort is asymmetric between the two — sequence accordingly:**

- [x] **`TQ2_0` first — low risk, good odds of a real win.** Structurally near-identical to `Q2_0`
      (already shipped, ~2.1x): 2-bit-per-element, `value = (bits - 1) * d`, the exact same mapping
      `Q2_0` uses, just at 256-element/8-chunk granularity with one global scale for the whole
      superblock (`ggml_vec_dot_tq2_0_q8_K` has no sub-block scale variation or `bsums`-style
      correction term at all — simpler than every IQ1 kernel, and simpler than `Q2_0` itself, which
      needed 2 activation sub-blocks per weight block). The existing `Q2_0` scalar-unpack-then-
      abs/sign/`maddubs` kernel is a near-direct template; the main change is the chunk count (8
      instead of 2) and swapping `QuantizeRowToQ8_0` for `QuantizeRowToQ8K`.
  - [x] Port `Dequantize.DequantTq2_0` (`dequantize_row_tq2_0`, `ggml-quants.c`).
  - [x] Admit `TQ2_0` in `ModelCompatibility.IsSupportedWeightDType`.
  - [x] Scalar + AVX2 `Q8_K`-paired dot kernel (`DotTq2_0_Q8K`/`_Scalar`/`_Avx2`, `MatVecTq2_0`).
  - [x] AVX2-vs-scalar equivalence test, plus a dequant-vs-dot-kernel cross-check (both novel
        formulas — see `SimdKernelsTqTests.cs`), all passing (0 mismatches across cols=256..4096).
  - [x] **Real before/after timing measurement** (min-of-7-trials, rows=17408/cols=5120). Result:
        **NOT a stable win, so NOT wired into `MatVec`'s dispatch switch.** One isolated run
        (nothing else running) measured 1.19x (fallback=61.1ms, fast=51.2ms) — the `Q2_0`-shaped
        prior looked right at first. But 3 repeats of the same benchmark embedded in the full
        `Tests.ForwardPass.Fast` suite (realistic system-load noise, matching how every other
        kernel in backlogs A/B was actually measured) came back 0.89x, 0.98x, 0.97x — i.e. a coin
        flip around break-even, not a repeatable speedup. Kept the code (kernel + both test
        classes) exactly like the `Q5_0`/`Q5_1`/`IQ1_S` precedent: correct and tested, not
        dispatched to, comment left at the dispatch site explaining why. This is a useful negative
        result on top of the existing pattern from Backlog B: `TQ2_0`'s single-global-scale, no
        `bsums`-correction shape is *simpler* per-block than `Q2_0` (which needed 2 activation
        sub-blocks per weight block), but it operates over 8 chunks of 32 per superblock instead of
        `Q2_0`'s leaner per-row layout — the larger per-call scalar-unpack surface area apparently
        eats the savings from the simpler scale handling. Confirms min-of-trials inside a busy
        suite, not an isolated best-case run, is the number worth trusting.
- [x] **`TQ1_0` second — genuinely novel, higher risk.** Packs 5 ternary digits per byte via a
      base-3 fixed-point trick (`q = qs[m] * pow3[l]; digit = (q * 3) >> 8`, `pow3 =
      {1,3,9,27,81,243}` — extracting the `l`-th base-3 digit of an 8-bit-encoded 5-digit number by
      scaled multiply-and-shift) — nothing else in this codebase's IQ/Q family does this, and nothing
      in `ggml`'s own AVX2 path vectorizes it either (worth checking `arch/x86/quants.c`'s TQ1_0
      kernel before assuming a SIMD-friendly shape exists). Main `qs` field (48 bytes) covers 240 of
      the 256 elements this way; a separate 4-byte `qh` field covers the remaining 16 using only
      `pow3[0..3]` (4 digits/byte, not 5). One global scale per 256-element superblock, same as
      `TQ2_0` — no `bsums` correction needed here either.
  - [x] Port `Dequantize.DequantTq1_0` (`dequantize_row_tq1_0`) — round-trip-verified via
        `DequantTq1_0_ProducesFiniteValues` (20 random trials, no NaN/Inf) and an independent
        dequant-vs-dot-kernel cross-check (`DotTq1_0_Q8K_AgreesWithDequantThenF32Dot`, 8 trials,
        `SimdKernelsIq1MTests.cs`'s pattern), both passing.
  - [x] Admit in `ModelCompatibility.IsSupportedWeightDType`.
  - [x] Scalar `Q8_K`-paired dot kernel (`DotTq1_0_Q8K_Scalar`), as a cross-check oracle only.
  - [x] **AVX2 declined, as anticipated.** `TQ2_0` — simpler, same single-global-scale shape —
        did not clear a real win (see above), so per the plan `TQ1_0`'s extra base-3 unpack cost
        was judged even less likely to pay off and no AVX2 kernel was written for it. No `MatVec`
        wrapper either (no dispatch path needs one): the scalar kernel exists purely as tested,
        correctness-verified infrastructure, callable directly if a future measurement changes the
        picture. Falls through to `MatVecDequantFallback` via `default`, same as `TQ2_0`.

## Backlog D — Flash Attention 128/256 head-width performance acceptance (2026-08-28, closed — see below)

Not a coverage gap — `STINGRAY_PREFILL_ATTN_FLASH64` is already default-on, and per item 1 of
"Ordered work" above, the correctness route already dispatches for dense 64/128/256 heads (the
64-wide case on a hardcoded GEMM, 128/256 on a strided AVX2 microkernel) with the hd128 case
already parity-tested against Qwen3-8B.

**128/256 head widths: this backlog's premise was stale — the acceptance decision this item asked
for was already made on 2026-08-07, before this session, and is fully documented.** Written up in
detail in
[docs/reference/forwardpass-investigation-log.md](../reference/forwardpass-investigation-log.md)
("Flash-128/256 wide attention heads — perplexity investigation"): correctness is resolved
(cosine 0.999345 vs. the shipped Q8-activation-prefill baseline's 0.999504, identical greedy
token), and performance IS measured — +14% prefill throughput (25.52 vs 22.35 tok/s, Qwen3-8B,
wikitext-2 subset) — but it also costs +0.52%/+0.47% perplexity, worse than even the exact
sequential path, two orders of magnitude past this project's ~0% precedent for a default-on
numerics change. Decision already made and shipped: **stays opt-in**
(`STINGRAY_PREFILL_ATTN_WIDE_HEADS=1`), not default-on. Nothing here needs redoing; a hd256
model receipt would only matter if this were being reopened, which the evidence doesn't support.

**headDim=64 (the path that IS default-on): wiring confirmed correct, real-model performance
check inconclusive and deliberately not chased further.** Toggling `STINGRAY_PREFILL_ATTN_FLASH64`
does route through a different code path (confirmed via the dispatch condition at
`ForwardPass.Attention.cs:166-168` and by observing `PrefillProfileTimers`'s Attention category
go to 0/0% under Flash-64, since that profiler only instruments the materialized-fallback trunk).
One real end-to-end measurement (SmolLM2-1.7B, headDim 64, 1504-token prompt from repo docs, 3
runs each side, `--temp 0 -n 8`): **68.3-68.5 t/s prefill, statistically identical on vs. off.**
At this model's scale (2048 hidden, 24 layers) FFN/QKV/output-projection GEMM dominates prefill
cost enough that any attention-kernel difference doesn't surface at the token/s level. A longer
prompt (~6K tokens, to shift more compute into the O(N²) attention term) was started to check
whether a bigger context reveals a real difference, but the run stalled and, per direction, this
is being left here rather than chased further right now.

**Status: optional / deferred, not blocking.** Flash-64 is correct and already shipping by
default; whether it's a measurable win at hd64 specifically remains unconfirmed either way (no
evidence of a regression, no confirmed win). If this is picked back up: finish the longer-prompt
real-model comparison first (cheapest next step, already set up), and only reach for an isolated
microbenchmark against `PrefillCoreAttention`/`PrefillFlashAttention64` directly (both `private`,
would need an internals-visible test harness) if the real-model number stays inconclusive.

## Measurements — Ministral-8B-Instruct-2410 vs. llama.cpp (2026-08-28)

Collected incidentally while running the Ministral-8B greedy-parity receipt (see
[01-gguf-model-coverage-plan.md](01-gguf-model-coverage-plan.md) / `ModelCompatibility.cs`'s
`mistral3`/`ministral` entries) — not itself acceptance evidence for any item above, just a data
point for when this list is picked back up. Prompt `"The capital of France is"`, `-n 64`,
`--temp 0 --repeat-penalty 1.0`, Q4_K_M, 36L/4096d/headDim=128, this machine (12-core AVX2, AMD
Radeon integrated GPU). 3 runs each side, CPU-only backend both sides (reference `llama-cli`/
`llama-completion` build has no GPU backend compiled in):

| Backend | Prefill (t/s) | Decode (t/s) |
|---|---|---|
| llama.cpp (CPU-only, build b10532-70aff2525) | 23.3 avg (21.4–25.2) | 9.25 avg |
| Stingray, `--device none` (CPU-only) | 13.1 avg (12.4–13.5) | 7.27 avg |
| Stingray, auto backend (picked CPU this run) | 13.2 avg | 6.67 avg |

Stingray trails by **~1.8x on prefill** and **~1.3x on decode** on this checkpoint/machine. Prefill
is the larger and more likely tractable gap (batched-GEMM kernel quality — relevant to item 4,
batched prefill), decode is memory-bandwidth-bound single-token generation and likely needs
sustained kernel work to close meaningfully.

Also observed, unexplained: Stingray's auto-selected GPU-hybrid path was not faster than its own
CPU-only path for this small model/prompt (an earlier uncontrolled run showed hybrid prefill at
5.7 t/s, *slower* than CPU-only) — plausibly PCIe upload/readback overhead dominating a short
8-token prompt on the integrated GPU, not investigated further. Worth a look whenever GPU-hybrid
dispatch heuristics are next touched.

## Qwen3.8-27B (`qwen35` hybrid GDN) — profiling, fix, and measurement (2026-08-28)

Follow-up to the Ministral-8B measurement above, on a much larger checkpoint that exposed a real
~15-20x gap (not the ~1.3-1.8x seen on Ministral-8B) — large enough to actually investigate rather
than just log. Same checkpoint as the `qwen35` receipt in `ModelCompatibility.cs` (Qwen3.8-27B
UD-Q3_K_XL, Unsloth Dynamic quant mixing `IQ2_S`/`IQ2_XS`/`IQ3_XXS`/`IQ4_XS` per-tensor — see
[01-gguf-model-coverage-plan.md](01-gguf-model-coverage-plan.md) §2). All numbers below: prompt
`"The capital of France is"`, raw completion (`STINGRAY_RAW_PROMPT=1`), `--temp 0
--repeat-penalty 1.0`, this machine, CPU-only (this model has no dense_moe experts; `IsMoE` is
false — it uses plain per-layer `ffn_gate/up/down.weight`, not `_exps` tensors, so every layer's
FFN is full dense compute, not sparse top-K — a large part of why this checkpoint is fundamentally
heavier than Ministral-8B, independent of any kernel gap).

**Profiling** (`STINGRAY_PROFILE_DECODE=1`, new temporary instrumentation in
`HybridGdnForwardPass.ReportGdnProfile` — see the TEMPORARY-diagnostic comment at that class's top
for why it isn't merged into `DecodeProfileTimers`): a real decode run split as **74-76% MoE/FFN
block, 18-20% GDN recurrence, 5% attention**. This ruled out the initial hypothesis (GDN
recurrence's scalar/single-threaded per-head state loop, `GdnKernels.GdnStepInternal` — real, but
secondary) and pointed at the dense FFN matvecs, which were entirely on
`SimdKernels.MatVecDequantFallback` (materialize each IQ-quantized row to F32, then a separate
`DotF32` pass) because `IsSupportedWeightDType` had never had cases added for these formats when
they were admitted (see §2's parity-receipt entry).

**Fix — fused `Q8_K`-paired kernels for all four formats** (`SimdKernels.cs`,
`MatVecIq{4Xs,2Xs,2S,3Xxs}` + `DotIq{...}_Q8K`), ported from ggml's real reference formulas
(`ggml_vec_dot_iq{4_xs,2_xs,2_s,3_xxs}_q8_K_generic`, ggml-cpu/quants.c) — all four declare
`vec_dot_type=Q8_K` in ggml's own dispatch table (`ggml-cpu.c`), reusing this file's existing
`QuantizeRowToQ8K`/`Q8KScratchBytes` (built for `Q6_K`) rather than `IQ4_NL`'s `Q8_0` pairing.
**First attempt was scalar-only and measured a ~0% improvement** — the fallback it replaced already
ended in a 4-way-unrolled AVX/FMA `DotF32`, so removing the redundant F32-materialize pass without
adding vectorization roughly broke even. **AVX2 versions** (`DotIq{...}_Q8K_Avx2`) then ported the
real win: for `IQ4_XS` (16-entry codebook) this is a direct `Ssse3.Shuffle`-based table lookup,
matching ggml's x86 kernel almost 1:1. For `IQ2_XS`/`IQ2_S`/`IQ3_XXS` (512/1024/256-entry grids,
too large for a shuffle table), ggml's own AVX2 kernel uses a memory-aliasing "store an index
vector, reload as scalar" gather trick judged too risky to port faithfully into managed code within
this session — instead the unavoidable per-index grid+sign lookups stay scalar (gathered into a
32-byte signed buffer matching Q8_K's element order), and only the sign/multiply/reduce step is
vectorized with the same abs/sign `maddubs` trick as `IQ4_XS` and the existing `DotQ8_0_Q8_0_Avx2`.
Every kernel has a scalar fallback (`_Scalar` suffix) used automatically off AVX2 hardware and as
the correctness oracle.

**Measured result** (all runs `-n 24`, greedy output byte-identical to the llama.cpp receipt at
every step — verified after each change, not just at the end):

| Stage | ms/token (blended prefill+decode) | vs. baseline |
|---|---|---|
| Baseline (scalar `MatVecDequantFallback` for all 4 formats) | 6850 | — |
| + `IQ4_XS` dedicated kernel, scalar only | 7017 | ~0% (net wash, as predicted above) |
| + `IQ4_XS` AVX2 | 5805 | **~15% faster** |
| + `IQ2_XS`/`IQ2_S`/`IQ3_XXS` AVX2 too (all 4 formats) | 5615 | **~18% faster** |

The MoE/FFN profiling bucket itself went from ~5096ms/token to ~4264ms/token (~16% faster),
consistent with the overall number. The three formats added after `IQ4_XS` contributed only ~3
more percentage points beyond it alone — their larger grids mean more of their per-element cost is
in the still-scalar gather step, which the vectorization doesn't touch.

**Extended to the two remaining Q8_K-paired IQ formats (2026-08-28), no local model to re-measure
against.** Auditing `IsSupportedWeightDType` against `SimdKernels.MatVec`'s dispatch switch found
`IQ2_XXS` and `IQ3_S` were also admitted-but-still-on-`MatVecDequantFallback` — both declare
`vec_dot_type=Q8_K` in ggml's own dispatch table, same family as the four above, and both already
had real (non-fabricated) grid tables and dequantizers from this session's earlier `IqCodebooks.cs`
fix, so only the fast matvec path was missing. Added `MatVecIq2Xxs`/`DotIq2Xxs_Q8K` (single scale
per 32-element group, like `IQ4_XS`/`IQ3_XXS`) and `MatVecIq3S`/`DotIq3S_Q8K` (two scales per group
plus a `qh` side-channel bit and raw sign bytes, like `IQ2_S` crossed with `IQ3_XXS`'s grid shape),
scalar and AVX2 both, following the exact established pattern. No local checkpoint exercises either
format, so there's no real-model before/after number for these two — verified instead by a new
`SimdKernelsIqQ8KTests.cs` (AVX2-vs-internal-scalar equivalence, mirroring
`SimdKernelsQ8KSTests`'s existing pattern for `Q3_K`/`Q4_K`/`Q8_0`), covering **all six** Q8_K-paired
IQ kernels now, not just the two new ones — 648/648 tests pass (640 pass, 8 skip), stable across
repeated runs. `IQ1_S`/`IQ1_M` are implemented and admitted, but intentionally use
`MatVecDequantFallback` rather than a dispatched fast kernel; see Backlog A and
[01-gguf-model-coverage-plan.md](01-gguf-model-coverage-plan.md) §2.

**~10-12x still remains unexplained** (llama.cpp reference: ~494ms/token decode on this same
checkpoint/machine, CPU-only, vs. Stingray's ~5600ms/token after this fix). Candidates for the next
session, in likely-impact order:
1. **GDN recurrence parallelization** — attempted 2026-08-28, reverted the same session (see
   below). Net effect on speed was near-zero, and it's the reason item 2 is now the top open
   question rather than a confirmed lever.
2. **Per-call `Parallel.For` dispatch overhead** — 64 sequential layers × several matvec/GDN calls
   each × single-token (batch=1) decode means many small, short-lived parallel dispatches per
   token. The reverted GDN attempt is consistent with this: real independent work, correctly
   parallelized, near-zero net gain — the likeliest explanation is dispatch overhead eating most
   of the prospective win at this call granularity. Worth measuring directly (e.g. total
   `Parallel.For` call count per token and per-call overhead in isolation) before attempting any
   more parallelization at this granularity — batching multiple layers/heads' work into fewer,
   larger parallel regions is the more promising direction than adding more `Parallel.For` call
   sites.
3. Whether `MinRowsForParallel`'s threshold is well-tuned for this model's row counts (5120/17408).
4. A closer AVX2 port of ggml's actual `IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ2_XXS`/`IQ3_S` gather trick
   (see the "extended to the two remaining formats" note above), if the scalar-gather step turns
   out to be the bottleneck for those five specifically once (2)-(3) are ruled out.

**GDN recurrence parallelization — attempted and reverted (2026-08-28).**
`GdnKernels.GdnStepInternal`'s per-head loop was refactored into a shared `GdnStepOneHead` worker
(pointers via `Unsafe.AsPointer` on the already-native-backed spans) dispatched either sequentially
or via `Parallel.For` (`MinHeadsForParallel = 8`; this model's 48 GDN v-heads clear that easily).
Heads are provably independent (disjoint state/q/k/v/z/output slices), so this was a correct, real
parallelization, not a heuristic — but the measured effect was much smaller than the
~19%-of-decode-time share implied: GDN bucket 30485ms → 28371ms/token-total (~7% off that bucket,
~0% net on overall per-token time — within likely run-to-run noise for a single measurement).
Output stayed byte-identical to the receipt at every check.

**Reverted, not kept, despite the change itself testing correct.** Running the full
`Tests.ForwardPass.Fast` suite repeatedly after the change surfaced a genuine, reproducible
intermittent failure (`GdnKernelsTests.GdnChunkedPrefill_MatchesSequentialPrefill`, ~40% failure
rate across 5 runs, `output[0] mismatch: expected 0, got -0.26433104`) that looked at first like
data corruption from the parallelization. **It wasn't** — reverting `GdnKernels.cs` to its
pre-change state and re-running still reproduced flaky failures, on a *different* test each time
(`GdnChunkedPrefill_MatchesSequentialPrefill` once, `MatMulBatchedQ8EquivalenceTests.
GateOnButAllowQ8NotRequested_StaysOnTheF32Path` — an `Assert.NotEqual` collision — another time),
confirming this is **pre-existing test-suite flakiness unrelated to the GDN change**, most likely
fixed-seed RNG collisions across concurrently-running tests. Worth its own investigation
separately, but out of scope here. The GDN parallelization was reverted anyway, on its own
merits: a ~0% measured net gain doesn't justify the real complexity it added (pointer-capture
tricks, doubled kernel code, one more thing to reason about under threading) once the "it might
also be causing intermittent corruption" concern turned out to be a false alarm — the corrected
cost/benefit still didn't clear the bar. Left as a scoped, well-evidenced non-result rather than
re-attempted or half-kept.

Test suite check after this change: `Tests.ForwardPass.Fast` — 634/642 pass, 7 fail, all the
pre-existing, environment-specific `Float32` batched/tiered bit-equivalence failures already noted
elsewhere in this repo's docs (`OpenBLAS: not found` on this machine), unrelated to IQ
quantization — confirmed present before this session's changes, not a regression. **Fixed
2026-08-28**: those 7 now `Assert.SkipUnless(SimdKernels.BlasAvailable, ...)`, matching the
pattern `SimdKernelsDequantCacheTests.cs` already used for the same class of issue —
`MatMulBatchedEquivalenceTests.Float32_BatchedMatchesPerTokenMatVec`,
`BatchedMatVecTierTests.TieredFallback_IsBitIdenticalToSequentialMatVec_F32`, and (dtype-scoped,
so `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` coverage in the same test still runs)
`SimdKernelsQ8KSTests.MatVec4In_BitwiseMatchesSingleMatVec`. Full suite now 642/642 (634 pass, 8
skip) on this machine.
