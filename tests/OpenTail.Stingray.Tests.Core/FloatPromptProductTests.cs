using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Unpacking weights eight at a time, and the float product built on it, against the plain definitions.</summary>
public sealed unsafe class FloatPromptProductTests
{
    [Theory]
    [InlineData(DType.Q8_0)]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q5_K)]
    [InlineData(DType.Q6_K)]
    public void Unpacking_GivesTheSameBitsAsTheDefinition(DType dtype)
    {
        byte[] weights = Weights(dtype, 200 * 256);
        var actual = new float[200 * 256];
        Dequantize.ToFloat32(weights, actual, dtype, actual.Length);
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(Value(dtype, weights, i)), BitConverter.SingleToInt32Bits(actual[i]));
    }

    /// <summary>
    /// From 768 rows on, wide weights are also cut by rows. Every row must be written, whatever the count: until 2026-12-23 one size in seven
    /// (769 and 2560 among them) lost its last rows. The bits are those of the uncut product.
    /// </summary>
    [Theory]
    [InlineData(16, 1024)]
    [InlineData(70, 1300)]   // neither the panels nor the K-blocks come out even
    public void Product_CutByRows_WritesEveryRow(int n, int k)
    {
        const int most = 4000;
        var random = new Random(3);
        var weights = new Half[n * k];
        var input = new float[most * k];
        for (int i = 0; i < weights.Length; i++) weights[i] = (Half)(random.NextSingle() - 0.5f);
        for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - 0.5f;
        float[] whole = new float[most * n], cut = new float[most * n];
        fixed (Half* w = weights)
        fixed (float* x = input, y = whole, z = cut)
        {
            for (int from = 0; from < most; from += 96)
                PackedSgemmF32.GemmQuant(y + from * n, x + from * k, (byte*)w, DType.Float16, Math.Min(96, most - from), n, k);
            foreach (int m in Enumerable.Range(505, 14).Concat(Enumerable.Range(760, 80)).Concat([1151, 1500, 1921, 2560, 3073, most]))
            {
                cut.AsSpan().Fill(float.NaN);
                PackedSgemmF32.GemmQuant(z, x, (byte*)w, DType.Float16, m, n, k);
                Assert.True(whole.AsSpan(0, m * n).SequenceEqual(cut.AsSpan(0, m * n)), $"{m} rows");
                Assert.False(cut.AsSpan(m * n).ContainsAnyExcept(float.NaN), $"{m} rows: written past the end");
            }
        }
    }

    [Theory]
    [InlineData(DType.Q8_0, 24, 70, 512)]
    [InlineData(DType.Q4_K, 31, 64, 768)]
    [InlineData(DType.Q6_K, 7, 17, 256)]
    [InlineData(DType.Q8_0, 25, 9, 288)]
    public void Product_MatchesTheDefinition(DType dtype, int m, int n, int k)
    {
        byte[] weights = Weights(dtype, n * k);
        var random = new Random(3);
        var input = new float[m * k];
        for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - 0.5f;
        var output = new float[m * n];
        fixed (float* o = output, x = input)
        fixed (byte* w = weights)
            PackedSgemmF32.GemmQuant(o, x, w, dtype, m, n, k);

        for (int row = 0; row < m; row++)
            for (int c = 0; c < n; c++)
            {
                double sum = 0, size = 0;
                for (int i = 0; i < k; i++)
                {
                    double term = (double)input[row * k + i] * Value(dtype, weights, c * k + i);
                    sum += term;
                    size += Math.Abs(term);
                }
                Assert.InRange(output[row * n + c], sum - 1e-5 * size - 1e-9, sum + 1e-5 * size + 1e-9);
            }
    }

    /// <summary>Random blocks whose scales are ordinary numbers.</summary>
    private static byte[] Weights(DType dtype, int count)
    {
        int size = DTypeInfo.BytesPerBlock(dtype);
        var weights = new byte[count / DTypeInfo.BlockSize(dtype) * size];
        var random = new Random(11);
        random.NextBytes(weights);
        for (int b = 0; b < weights.Length; b += size)
        {
            int at = dtype == DType.Q6_K ? 208 : 0;
            BitConverter.TryWriteBytes(weights.AsSpan(b + at), (Half)(random.NextSingle() * 0.02f - 0.01f));
            if (dtype is DType.Q4_K or DType.Q5_K) BitConverter.TryWriteBytes(weights.AsSpan(b + 2), (Half)(random.NextSingle() * 0.02f));
        }
        return weights;
    }

    /// <summary>One weight by the ggml layout, one element at a time.</summary>
    private static float Value(DType dtype, byte[] weights, int index)
    {
        int block = DTypeInfo.BlockSize(dtype), i = index % block;
        var x = weights.AsSpan(index / block * DTypeInfo.BytesPerBlock(dtype));
        if (dtype == DType.Q8_0) return (sbyte)x[2 + i] * (float)BitConverter.ToHalf(x);
        if (dtype == DType.Q6_K)
        {
            int part = i % 128, at = i / 128 * 64 + part % 64;
            int low = part < 64 ? x[at] & 15 : x[at] >> 4;
            int high = x[128 + i / 128 * 32 + part % 32] >> (part / 32 * 2) & 3;
            return (float)BitConverter.ToHalf(x[208..]) * (sbyte)x[192 + i / 16] * ((low | high << 4) - 32);
        }
        int sub = i / 32, inPair = i % 32;
        var s = x[4..16];
        int scale = sub < 4 ? s[sub] & 63 : s[sub + 4] & 15 | s[sub - 4] >> 6 << 4;
        int min = sub < 4 ? s[sub + 4] & 63 : s[sub + 4] >> 4 | s[sub] >> 6 << 4;
        int data = dtype == DType.Q4_K ? 16 : 48;
        int q = x[data + i / 64 * 32 + inPair] >> (sub % 2 * 4) & 15;
        if (dtype == DType.Q5_K) q |= (x[16 + inPair] >> sub & 1) << 4;
        return (float)BitConverter.ToHalf(x) * scale * q - (float)BitConverter.ToHalf(x[2..]) * min;
    }
}
