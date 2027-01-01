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

    /// <summary>A layer put together from two tensors in the file's own type, with its bias, against the same weights unpacked beforehand.</summary>
    [Theory]
    [InlineData(DType.Q8_0, 1024)]
    [InlineData(DType.Q4_K, 1280)]
    [InlineData(DType.Q6_K, 256)]
    public void Layer_AsStored_GivesTheBitsOfTheUnpackedOne(DType dtype, int k)
    {
        const int n = 200, first = 130;
        byte[] weights = Weights(dtype, n * k);
        var plain = new float[n * k];
        Dequantize.ToFloat32(weights, plain, dtype, plain.Length);
        var random = new Random(7);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() - 0.5f)];
        float[] bias = Values(n), input = Values(900 * k);
        PackedLinearF32 stored;
        fixed (byte* w = weights)
            stored = PackedLinearF32.Stored(dtype, [((nint)w, first), ((nint)(w + weights.Length / n * first), n - first)], bias, k);
        // The layer has its own copy.
        weights.AsSpan().Clear();
        using var asStored = stored;
        using var asFloats = new PackedLinearF32(plain, bias, n, k);
        Assert.Equal((n, k), (stored.OutDim, stored.InDim));
        foreach (int m in new[] { 1, 7, 100, 520, 900 })
        {
            float[] expected = new float[m * n], actual = new float[m * n + 1];
            actual[^1] = float.NaN;
            asFloats.Forward(input, expected, m);
            asStored.Forward(input, actual, m);
            Assert.True(expected.AsSpan().SequenceEqual(actual.AsSpan(0, m * n)), $"{m} rows");
            Assert.True(float.IsNaN(actual[^1]), $"{m} rows: written past the end");
        }
    }

    /// <summary>Q8_0 weights kept in 8 bits in the order of the kernel, against a float copy of them: also where neither the outputs nor the inputs fill whole panels.</summary>
    [Theory]
    [InlineData(200, 1024)]
    [InlineData(70, 288)]
    [InlineData(5, 32)]
    public void Layer_InQ8_GivesTheBitsOfTheUnpackedOne(int n, int k)
    {
        byte[] weights = Weights(DType.Q8_0, n * k);
        var plain = new float[n * k];
        Dequantize.ToFloat32(weights, plain, DType.Q8_0, plain.Length);
        var random = new Random(8);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() - 0.5f)];
        float[] bias = Values(n), input = Values(100 * k);
        foreach (float[]? shift in new[] { null, bias })
        {
            using var inQ8 = PackedLinearF32.InQ8(weights, shift, n, k);
            using var asFloats = new PackedLinearF32(plain, shift, n, k);
            Assert.Equal((n, k), (inQ8.OutDim, inQ8.InDim));
            foreach (int m in new[] { 1, 5, 22, 100 })
            {
                float[] expected = new float[m * n], actual = new float[m * n + 1];
                actual[^1] = float.NaN;
                asFloats.Forward(input, expected, m);
                inQ8.Forward(input, actual, m);
                Assert.True(expected.AsSpan().SequenceEqual(actual.AsSpan(0, m * n)), $"{m} rows");
                Assert.True(float.IsNaN(actual[^1]), $"{m} rows: written past the end");
            }
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(1000)]
    public void TakeTurns_DoesEachPieceOnce_AndGivesEveryBufferBack(int count)
    {
        var done = new int[count];
        int open = 0, made = 0;
        SimdKernels.TakeTurns(count, () => { Interlocked.Increment(ref open); Interlocked.Increment(ref made); return new int[1]; },
            (i, own) => { own[0]++; Interlocked.Increment(ref done[i]); }, own => { Assert.True(own[0] > 0); Interlocked.Decrement(ref open); });
        Assert.All(done, d => Assert.Equal(1, d));
        Assert.Equal(0, open);
        Assert.InRange(made, Math.Min(count, 1), Math.Min(count, SimdKernels.CpuThreads));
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

    [Theory]
    [InlineData(1, 7)]
    [InlineData(37, 20)]
    public void ALayerPackedStraightFromAFile_IsTheSameLayer(int n, int k)
    {
        var rng = new Random(3);
        float[] Some(int count) => [.. Enumerable.Range(0, count).Select(_ => rng.NextSingle() * 2 - 1)];
        float[] rows = Some(n * k), bias = Some(n), x = Some(3 * k), turned = new float[n * k];
        for (int o = 0; o < n; o++)
            for (int i = 0; i < k; i++) turned[i * n + o] = rows[o * k + i];
        float[] Answer(PackedLinearF32 layer)
        {
            var y = new float[3 * n];
            using (layer) layer.Forward(x, y, 3);
            return y;
        }
        float[] expected = Answer(new PackedLinearF32(rows, bias, n, k));
        Assert.Equal(expected, Answer(PackedLinearF32.From(rows, bias, n, k)));
        Assert.Equal(expected, Answer(PackedLinearF32.From(turned, bias, n, k, turned: true)));
    }
}
