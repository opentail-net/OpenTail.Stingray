using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

// The batched Q4_0 product used by the MoE expert runs (SimdKernels.MatMulBatchedQ4_0) must equal, bit for bit, one
// DotQ4_0 per token: the production MatMulBatched path does exactly that for Q4_0. The grid covers the eight-token group,
// the four-token group and the single-token tail, rows below and above the parallel threshold, and the column counts of
// the Nemotron expert matrices (2688 and 1856). Random nibbles and scales; a mismatch is any differing bit pattern.
public sealed unsafe class MatMulBatchedQ4_0BitIdentityTests
{
    [Fact]
    public void BatchedQ4_0_EqualsPerTokenDotQ4_0_BitForBit()
    {
        int[] colsList = [32, 64, 1856, 2688];
        int[] rowsList = [1, 63, 64, 300];
        int[] batchList = [1, 3, 4, 7, 8, 9, 17];
        var rng = new Random(20261130);
        int cases = 0, mismatches = 0;

        foreach (int cols in colsList)
        foreach (int rows in rowsList)
        foreach (int batch in batchList)
        {
            cases++;
            int blocks = cols / 32;
            var weights = new byte[(long)rows * blocks * 18];
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < blocks; b++)
                {
                    int o = (r * blocks + b) * 18;
                    BitConverter.TryWriteBytes(weights.AsSpan(o, 2), (Half)(0.01 + rng.NextDouble() * 0.2));
                    rng.NextBytes(weights.AsSpan(o + 2, 16));
                }
            var input = new float[(long)batch * cols];
            for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);

            var reference = new float[(long)batch * rows];
            var production = new float[(long)batch * rows];
            var batched = new float[(long)batch * rows];
            fixed (byte* wp = weights)
            fixed (float* ip = input)
            {
                for (int t = 0; t < batch; t++)
                    for (int r = 0; r < rows; r++)
                        reference[(long)t * rows + r] = SimdKernels.DotQ4_0(wp + (long)r * blocks * 18, ip + (long)t * cols, cols);
                fixed (float* pp = production)
                    SimdKernels.MatMulBatched(pp, wp, ip, batch, rows, cols, DType.Q4_0);
                fixed (float* bp = batched)
                    SimdKernels.MatMulBatchedQ4_0(bp, wp, ip, batch, rows, cols);
            }

            for (int i = 0; i < reference.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(batched[i]) != BitConverter.SingleToInt32Bits(reference[i])
                    || BitConverter.SingleToInt32Bits(production[i]) != BitConverter.SingleToInt32Bits(reference[i]))
                {
                    mismatches++;
                    if (mismatches <= 3)
                        Assert.Fail($"cols={cols} rows={rows} batch={batch} index={i}: per-token {reference[i]:R}, batched {batched[i]:R}, MatMulBatched {production[i]:R}");
                    break;
                }
            }
        }

        Assert.True(cases == colsList.Length * rowsList.Length * batchList.Length);
        Assert.Equal(0, mismatches);
    }
}
