using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;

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
    [InlineData(DensePrecision.F16, 1200, 768)]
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

    /// <summary>As a 16-bit float each weight is off by at most one part in 2048 (half of its last bit; the smallest ones by half of the smallest step), and a few or many rows give what single rows give.</summary>
    [Theory]
    [InlineData(5)]
    [InlineData(9)]
    public void F16_RoundsToTheNearest_AndRowsAgreeWithSingleSteps(int rows)
    {
        const int OutDim = 192, InDim = 768;
        var rng = new Random(8);
        float[] weight = Values(rng, OutDim * InDim), x = Values(rng, rows * InDim), together = new float[rows * OutDim];
        var matrix = DenseMatrix.Create(weight, OutDim, InDim, DensePrecision.F16);
        Assert.Equal(DensePrecision.F16, matrix.Precision);

        for (int row = 0; row < OutDim; row += 50)
        {
            float[] stored = matrix.Row(row);
            for (int i = 0; i < InDim; i++) Assert.True(Math.Abs(stored[i] - weight[row * InDim + i]) <= Math.Max(Math.Abs(weight[row * InDim + i]) / 2048, 3e-8f), $"{stored[i]} for {weight[row * InDim + i]}");
        }
        matrix.ApplyRows(x, together, rows);
        for (int r = 0; r < rows; r++)
        {
            float[] alone = matrix.Apply(x[(r * InDim)..((r + 1) * InDim)]);
            for (int o = 0; o < OutDim; o++) Assert.Equal(alone[o], together[r * OutDim + o], tolerance: 2e-5f);
        }
    }

    /// <summary>Q8 weights meet the inputs as floats however many rows there are: each result is that of the matrix's own rows as floats, so nothing but the weights is rounded.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(40)]
    public void ApplyRows_InQ8_RoundsOnlyTheWeights(int rows)
    {
        const int OutDim = 192, InDim = 768;
        var rng = new Random(6);
        float[] x = Values(rng, rows * InDim);
        var q8 = DenseMatrix.Create(Values(rng, OutDim * InDim), OutDim, InDim, DensePrecision.Q8);
        Assert.Equal(DensePrecision.Q8, q8.Precision);
        var floats = DenseMatrix.Create([.. Enumerable.Range(0, OutDim).SelectMany(q8.Row)], OutDim, InDim, DensePrecision.Float32);

        float[] expected = new float[rows * OutDim], actual = new float[rows * OutDim];
        floats.ApplyRows(x, expected, rows);
        q8.ApplyRows(x, actual, rows);
        for (int i = 0; i < actual.Length; i++) Assert.Equal(expected[i], actual[i], tolerance: 2e-5f);
        if (rows == 1) Assert.Equal(actual, q8.Apply(x));
    }

    /// <summary>A matrix that is Q4_K in its file gives what its own rows as floats give, for one row, some outputs, and few and many rows at once.</summary>
    [Fact]
    public void FromStored_InQ4K_AgreesWithItsRowsAsFloats()
    {
        const int OutDim = 130, InDim = 512, BlockBytes = 144;
        var rng = new Random(9);
        var blocks = new byte[OutDim * InDim / 256 * BlockBytes];
        rng.NextBytes(blocks);
        for (int i = 0; i < blocks.Length; i += BlockBytes)
        {
            // The two scales of a block, as halves; everything else may be any bits.
            BitConverter.TryWriteBytes(blocks.AsSpan(i), (Half)(0.0005 + rng.NextDouble() * 0.0005));
            BitConverter.TryWriteBytes(blocks.AsSpan(i + 2), (Half)(0.0005 + rng.NextDouble() * 0.0005));
        }
        var matrix = DenseMatrix.FromStored(blocks, DType.Q4_K, OutDim, InDim);
        Assert.Equal(DensePrecision.Q4K, matrix.Precision);
        var floats = DenseMatrix.Create([.. Enumerable.Range(0, OutDim).SelectMany(matrix.Row)], OutDim, InDim, DensePrecision.Float32);

        float[] one = Values(rng, InDim);
        Assert.Equal(matrix.Apply(one)[7..90], matrix.Apply(one, 7..90));
        foreach (int rows in new[] { 1, 5, 33 })
        {
            float[] x = Values(rng, rows * InDim), expected = new float[rows * OutDim], actual = new float[rows * OutDim];
            floats.ApplyRows(x, expected, rows);
            matrix.ApplyRows(x, actual, rows);
            double off = 0, power = 0;
            for (int i = 0; i < actual.Length; i++) { off += Math.Pow(actual[i] - expected[i], 2); power += Math.Pow(expected[i], 2); }
            Assert.True(Math.Sqrt(off / power) < 0.02, $"{rows} rows: relative error {Math.Sqrt(off / power)}");
        }
        Assert.Throws<ArgumentException>(() => DenseMatrix.FromStored(blocks, DType.Q4_K, OutDim + 1, InDim));
        Assert.Throws<NotSupportedException>(() => DenseMatrix.FromStored(blocks, DType.Q6_K, OutDim, InDim));
    }

    [Fact]
    public void Bf16_AsStored_IsTheMatrixOfItsFloats()
    {
        const int OutDim = 7, InDim = 40;
        var rng = new Random(4);
        float[] values = [.. Values(rng, OutDim * InDim).Select(v => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000))];
        byte[] stored = [.. values.SelectMany(v => BitConverter.GetBytes((ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)))];
        var matrix = DenseMatrix.FromStored(stored, DType.BFloat16, OutDim, InDim);
        var made = DenseMatrix.Create(values, OutDim, InDim, DensePrecision.NativeBf16);
        Assert.Equal(DensePrecision.NativeBf16, matrix.Precision);
        Assert.Equal(DensePrecision.NativeBf16, made.Precision);
        float[] x = Values(rng, 3 * InDim), a = new float[3 * OutDim], b = new float[3 * OutDim];
        matrix.ApplyRows(x, a, 3);
        made.ApplyRows(x, b, 3);
        Assert.Equal(b, a);
        for (int r = 0; r < OutDim; r++) Assert.Equal(values[(r * InDim)..((r + 1) * InDim)], matrix.Row(r));
    }
}
