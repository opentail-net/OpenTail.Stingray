# Correctness items resolved — December 2026

## 31. External-cache sequential prefill mishandles leading dense layers in MoE models

Commit `93a3e7e0` moved `ForwardCore` onto the shared `ForwardWithCache`
decoder. The generic trunk calls `FfnBlock(layer)`, whose dispatch uses
`IsMoeLayer(layer)` and leaves the leading dense layers on the dense FFN.
`BailingMoe2LeadingDenseSyntheticTests` covers a leading dense layer and
compares the sequential external-cache path with token-by-token decode.
The focused synthetic test passed on 2026-12-28. A real DeepSeek model
comparison was outside this verification.

## 30. IQ4_XS AVX2 kernel vs scalar: CI mismatch on the Linux runner

**Resolution (2026-12-01):** the cause was in the scalar path, not the AVX2 path. `DotIq4Xs_Q8K_Scalar` rounded a float product for every 32-value group, and `DotIq4Xs_Q8K_Avx2` keeps the integer sums exact and rounds once per 256-value superblock. Against an exact double-precision reference, the scalar path was the less accurate one.

**Evidence (2026-12-01):**
- Seed scan at the failing shape (3 rows, 4096 columns, 2000 seeds, `IqAvx2SeedScanProbeTests`, opt-in `STINGRAY_IQ_SCAN=1`). Before the fix: worst |scalar − exact| 4.105e-3, worst |AVX2 − exact| 1.120e-3; the scalar was further from exact on 3667 of 5230 rows. After the fix: worst |scalar − exact| 1.292e-3; the scalar was further from exact on 1900 rows; worst |AVX2 − scalar| fell from 4.395e-3 to 1.465e-3.
- Regression test `IqScalarAccuracyTests.DotIq4Xs_Q8K_Scalar_IsNoLessAccurateThanAvx2_AgainstExact` (200 seeds, default run): passes with the fix (worst scalar 1.5× worst AVX2 bound). Mutation check: restoring the per-group rounding fails it (worst scalar 2.640e-3 against AVX2 1.120e-3). Restored; passes.
- `SimdKernelsIqQ8KTests` (the AVX2-versus-scalar comparisons) 13 total, 0 failed, 1 skipped (the opt-in scan). `ForwardPass.Fast` full default run after the fix: 1311 total, 0 failed, 17 skipped.

**Limits recorded:** the CI criterion (absolute and relative difference both above 1e-3) was not reproduced in 6000 rows, before or after the fix. The CI failure (rel 1.4e-3 on a small output) needs cancellation between large terms, which is rare. The fix removes the extra error that made the scalar path most likely to fail that criterion; the cross-path test is unchanged, and the new regression test compares each path with the exact value. The earlier nondeterministic seed (`string.GetHashCode()`) was already fixed.

**Files:** `src/OpenTail.Stingray.Cpu/SimdKernels.cs` (`DotIq4Xs_Q8K_Scalar`); `tests/OpenTail.Stingray.Tests.ForwardPass.Fast/IqExactReference.cs`, `IqScalarAccuracyTests.cs`, `IqAvx2SeedScanProbeTests.cs`.
