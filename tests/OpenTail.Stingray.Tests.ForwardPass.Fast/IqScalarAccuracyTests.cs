using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Cpu;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The IQ4_XS scalar dot must be no less accurate than the AVX2 dot against an exact double-precision reference. Before the
/// 2026-12-01 fix the scalar path rounded a float product per 32-value group and had about four times the AVX2 error (worst 4.1e-3
/// against 1.1e-3 over 2000 seeds at 3 rows by 4096 columns). The two paths also differ in rounding order, so comparing them to each
/// other alone (SimdKernelsIqQ8KTests) cannot say which one is wrong; this test compares both with the exact value.
/// </summary>
public sealed unsafe class IqScalarAccuracyTests
{
    [Fact]
    public void DotIq4Xs_Q8K_Scalar_IsNoLessAccurateThanAvx2_AgainstExact()
    {
        if (!Avx2.IsSupported || !Fma.IsSupported || !Ssse3.IsSupported)
            Assert.Skip("AVX2 is not available on this machine, so there is no AVX2 path to compare against");

        const int rows = 3, cols = 4096, seeds = 200;
        int scratchBytes = SimdKernels.Q8KScratchBytes(cols);
        double worstAvx = 0, worstScalar = 0;

        for (int seed = 0; seed < seeds; seed++)
        {
            var rng = new Random(seed);
            byte[] weights = IqExactReference.BuildMatrix(rows, cols, rng);
            var input = new float[cols];
            for (int i = 0; i < cols; i++)
                input[i] = (float)(rng.NextDouble() * 2 - 1);
            var scratch = new byte[scratchBytes];

            fixed (byte* wPtr = weights)
            fixed (byte* sPtr = scratch)
            fixed (float* iPtr = input)
            {
                SimdKernels.QuantizeRowToQ8K(iPtr, cols, sPtr);
                int bytesPerRow = (cols / 256) * IqExactReference.BytesPerBlock;
                for (int r = 0; r < rows; r++)
                {
                    byte* rowPtr = wPtr + (long)r * bytesPerRow;
                    double exact = IqExactReference.Exact(rowPtr, sPtr, cols);
                    double avxErr = Math.Abs(SimdKernels.DotIq4Xs_Q8K(rowPtr, sPtr, cols) - exact);
                    double scalarErr = Math.Abs(SimdKernels.DotIq4Xs_Q8K_Scalar(rowPtr, sPtr, cols) - exact);
                    if (avxErr > worstAvx) worstAvx = avxErr;
                    if (scalarErr > worstScalar) worstScalar = scalarErr;
                }
            }
        }

        Assert.True(worstScalar <= 1.5 * worstAvx + 1e-7,
            $"IQ4_XS scalar dot is less accurate than the AVX2 dot against the exact value over {seeds} seeds: worst scalar error {worstScalar:E3}, worst AVX2 error {worstAvx:E3}.");
    }
}
