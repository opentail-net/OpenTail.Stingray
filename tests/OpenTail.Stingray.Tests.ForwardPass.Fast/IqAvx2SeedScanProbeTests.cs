using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Cpu;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Opt-in seed scan (STINGRAY_IQ_SCAN=1, optional STINGRAY_IQ_SEEDS). The IQ4_XS AVX2 and scalar dots are compared on many seeds at the
/// failing shape (3 rows, 4096 columns), with an exact reference in double precision. The test's criterion (absolute and relative
/// difference both above 1e-3) is counted, and each path's error against the exact value is reported, so the path that is wrong,
/// rather than just different, can be named.
/// </summary>
public sealed unsafe class IqAvx2SeedScanProbeTests
{
    [Fact]
    public void ScanSeeds_IQ4XS_AvxAndScalarAgainstExact()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_IQ_SCAN") != "1")
            Assert.Skip("opt-in seed scan: set STINGRAY_IQ_SCAN=1");
        if (!Avx2.IsSupported || !Fma.IsSupported || !Ssse3.IsSupported)
            Assert.Skip("AVX2 is not available on this machine");

        int seeds = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_IQ_SEEDS"), out int s) ? s : 2000;
        const int rows = 3, cols = 4096;
        int criterionHits = 0, scalarWorse = 0, avxWorse = 0;
        double worstAvxErr = 0, worstScalarErr = 0, worstDiffAbs = 0;
        int worstSeed = -1, worstRow = -1;
        var hits = new List<string>();
        int scratchBytes = SimdKernels.Q8KScratchBytes(cols);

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
                    float avx = SimdKernels.DotIq4Xs_Q8K(rowPtr, sPtr, cols); // the AVX2 path on this machine
                    float scalar = SimdKernels.DotIq4Xs_Q8K_Scalar(rowPtr, sPtr, cols);
                    double exact = IqExactReference.Exact(rowPtr, sPtr, cols);

                    double diff = Math.Abs(avx - scalar);
                    double rel = diff / (Math.Abs(scalar) + 1e-6);
                    if (diff > 1e-3 && rel > 1e-3)
                    {
                        criterionHits++;
                        if (hits.Count < 8)
                            hits.Add($"seed {seed} row {r}: avx {avx:R} scalar {scalar:R} exact {exact:R} diff {diff:E3} rel {rel:E3}");
                    }
                    double avxErr = Math.Abs(avx - exact), scalarErr = Math.Abs(scalar - exact);
                    if (avxErr > scalarErr) avxWorse++; else if (scalarErr > avxErr) scalarWorse++;
                    if (avxErr > worstAvxErr) worstAvxErr = avxErr;
                    if (scalarErr > worstScalarErr) worstScalarErr = scalarErr;
                    if (diff > worstDiffAbs) { worstDiffAbs = diff; worstSeed = seed; worstRow = r; }
                }
            }
        }

        Console.WriteLine($"[IqScan] seeds {seeds}, rows {rows}, cols {cols}: criterion hits (abs and rel both over 1e-3) {criterionHits}");
        Console.WriteLine($"[IqScan] vs exact: avx worse on {avxWorse} rows, scalar worse on {scalarWorse} rows; worst |avx-exact| {worstAvxErr:E3}, worst |scalar-exact| {worstScalarErr:E3}");
        Console.WriteLine($"[IqScan] worst |avx-scalar| {worstDiffAbs:E3} at seed {worstSeed} row {worstRow}");
        foreach (var h in hits) Console.WriteLine($"[IqScan] hit: {h}");
    }
}
