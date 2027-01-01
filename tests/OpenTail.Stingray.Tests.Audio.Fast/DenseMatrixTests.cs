using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>A step matrix read in part (<see cref="DenseMatrix.Apply(float[], Range)"/>) and over many rows (<see cref="DenseMatrix.ApplyRows"/>).</summary>
public sealed class DenseMatrixTests
{
    private static float[] Values(Random rng, int n, bool bf16 = false)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = (float)(rng.NextDouble() - 0.5);
            if (bf16) x[i] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(x[i]) & 0xFFFF0000);
        }
        return x;
    }

    /// <summary>Some of the outputs are exactly those of the whole, in every precision, below and above the size from which the work is shared out.</summary>
    [Theory]
    [InlineData(DensePrecision.Float32, 96, 64)]
    [InlineData(DensePrecision.Float32, 1200, 768)]
    [InlineData(DensePrecision.NativeBf16, 96, 64)]
    [InlineData(DensePrecision.NativeBf16, 1200, 768)]
    [InlineData(DensePrecision.Q8, 96, 64)]
    [InlineData(DensePrecision.Q8, 1200, 768)]
    public void Apply_ForARangeOfOutputs_IsThatPartOfTheWhole(DensePrecision precision, int outDim, int inDim)
    {
        var rng = new Random(5);
        var matrix = DenseMatrix.Create(Values(rng, outDim * inDim, bf16: true), outDim, inDim, precision);
        Assert.Equal(precision, matrix.Precision);
        float[] x = Values(rng, inDim), whole = matrix.Apply(x);

        foreach (Range part in new[] { Range.All, ..1, 33..(outDim - 7), (outDim - 1).. })
            Assert.Equal(whole[part], matrix.Apply(x, part));
        Assert.Throws<ArgumentOutOfRangeException>(() => matrix.Apply(x, ..(outDim + 1)));
    }

    /// <summary>Q8 weights take another road from 32 rows on. Both stay within the rounding of the weights, and the one for many rows is the closer.</summary>
    [Fact]
    public void ApplyRows_InQ8_IsCloseToFloatsOnBothRoads()
    {
        const int OutDim = 192, InDim = 768;
        var rng = new Random(6);
        float[] weight = Values(rng, OutDim * InDim), x = Values(rng, 33 * InDim);
        var exact = DenseMatrix.Create(weight, OutDim, InDim, DensePrecision.Float32);
        var q8 = DenseMatrix.Create(weight, OutDim, InDim, DensePrecision.Q8);

        double Error(int rows)
        {
            float[] expected = new float[rows * OutDim], actual = new float[rows * OutDim];
            exact.ApplyRows(x, expected, rows);
            q8.ApplyRows(x, actual, rows);
            double off = 0, power = 0;
            for (int i = 0; i < actual.Length; i++) { off += Math.Pow(actual[i] - expected[i], 2); power += Math.Pow(expected[i], 2); }
            return Math.Sqrt(off / power);
        }

        double few = Error(31), many = Error(33);
        Assert.True(few < 0.02, $"31 rows: relative error {few}");
        Assert.True(many < 0.01, $"33 rows: relative error {many}");
        Assert.True(many < few, $"33 rows ({many}) should be closer than 31 ({few})");
    }
}
