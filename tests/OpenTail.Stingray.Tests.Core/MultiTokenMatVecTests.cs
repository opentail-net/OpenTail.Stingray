using System.Buffers.Binary;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="MultiTokenMatVec.MatVec"/> must match <see cref="SimdKernels.MatVec"/> called once per
/// token, bit for bit, for every blocked dtype. Covers the serial and parallel row paths and odd row counts.
/// </summary>
public unsafe class MultiTokenMatVecTests
{
    public static TheoryData<DType, int, int, int> Cases()
    {
        var data = new TheoryData<DType, int, int, int>();
        foreach (DType dtype in new[] { DType.Q8_0, DType.Q4_K, DType.Q6_K, DType.BFloat16 })
            foreach (int tokens in new[] { 1, 2, 3, 6, 12, 17 })
                foreach ((int rows, int cols) in new[] { (1, 256), (7, 256), (64, 2048), (513, 2048) })
                    data.Add(dtype, tokens, rows, cols);
        // 32+ tokens on few row blocks: the parallel path also splits the tokens (2026-12-11).
        foreach (DType dtype in new[] { DType.Q8_0, DType.Q4_K, DType.Q6_K, DType.BFloat16 })
            foreach (int tokens in new[] { 37, 100 })
                foreach ((int rows, int cols) in new[] { (65, 512), (260, 1024) })
                    data.Add(dtype, tokens, rows, cols);
        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesPerTokenMatVecBitForBit(DType dtype, int tokens, int rows, int cols)
    {
        var rng = new Random(1000 * (int)dtype + 100 * tokens + 31 * rows + cols);
        byte[] weights = BuildWeights(dtype, rows, cols, rng);
        float[] input = new float[tokens * cols];
        for (int i = 0; i < input.Length; i++) input[i] = Uniform(rng, -2f, 2f);

        float[] expected = new float[tokens * rows];
        float[] actual = new float[tokens * rows];
        float[] serial = new float[tokens * rows];
        fixed (byte* w = weights)
        fixed (float* x = input)
        {
            fixed (float* e = expected)
                for (int t = 0; t < tokens; t++)
                    SimdKernels.MatVec(e + (long)t * rows, w, x + (long)t * cols, rows, cols, dtype);
            fixed (float* a = actual)
                MultiTokenMatVec.MatVec(a, w, x, tokens, rows, cols, dtype);
            fixed (float* s = serial)
                MultiTokenMatVec.MatVec(s, w, x, tokens, rows, cols, dtype, parallel: false);
        }

        Assert.True(Array.Exists(expected, v => v != 0f),
            $"{dtype} tokens={tokens} rows={rows} cols={cols}: expected output is all zeros, the comparison would prove nothing");
        for (int t = 0; t < tokens; t++)
            for (int r = 0; r < rows; r++)
            {
                float e = expected[t * rows + r];
                float a = actual[t * rows + r];
                int eb = BitConverter.SingleToInt32Bits(e);
                int ab = BitConverter.SingleToInt32Bits(a);
                Assert.True(eb == ab,
                    $"{dtype} tokens={tokens} rows={rows} cols={cols}: t={t} r={r} per-token MatVec gave {e} (0x{eb:X8}), MultiTokenMatVec gave {a} (0x{ab:X8})");
                Assert.True(eb == BitConverter.SingleToInt32Bits(serial[t * rows + r]),
                    $"{dtype} tokens={tokens} rows={rows} cols={cols}: t={t} r={r} parallel: false gave {serial[t * rows + r]}, expected {e}");
            }
    }

    /// <summary><see cref="MultiTokenMatVec.MatVecQ4KQ8K"/> against <see cref="Q4KQ8KKernels.MatVecQ4K_Q8K"/> per token, bit for bit.</summary>
    [Theory]
    [InlineData(1, 64, 2048)]
    [InlineData(3, 7, 256)]
    [InlineData(9, 513, 2048)]
    [InlineData(17, 64, 2048)]
    public void MatVecQ4KQ8K_MatchesPerTokenBitForBit(int tokens, int rows, int cols)
    {
        var rng = new Random(4242 + tokens + rows);
        byte[] weights = BuildWeights(DType.Q4_K, rows, cols, rng);
        float[] input = new float[tokens * cols];
        for (int i = 0; i < input.Length; i++) input[i] = Uniform(rng, -2f, 2f);
        float[] expected = new float[tokens * rows], actual = new float[tokens * rows], serial = new float[tokens * rows];
        fixed (byte* w = weights)
        fixed (float* x = input, e = expected, a = actual, s = serial)
        {
            for (int t = 0; t < tokens; t++)
                Q4KQ8KKernels.MatVecQ4K_Q8K(e + (long)t * rows, w, x + (long)t * cols, rows, cols);
            MultiTokenMatVec.MatVecQ4KQ8K(a, w, x, tokens, rows, cols);
            MultiTokenMatVec.MatVecQ4KQ8K(s, w, x, tokens, rows, cols, parallel: false);
        }
        Assert.True(Array.Exists(expected, v => v != 0f), "expected output is all zeros");
        for (int i = 0; i < expected.Length; i++)
        {
            int eb = BitConverter.SingleToInt32Bits(expected[i]);
            Assert.True(eb == BitConverter.SingleToInt32Bits(actual[i]), $"t={i / rows} r={i % rows}: {expected[i]} vs {actual[i]}");
            Assert.True(eb == BitConverter.SingleToInt32Bits(serial[i]), $"serial t={i / rows} r={i % rows}: {expected[i]} vs {serial[i]}");
        }
    }

    /// <summary><see cref="MultiTokenMatVec.MatVecMany"/>: several matrices, one input each, bit-identical to per-matrix MatVec.</summary>
    [Theory]
    [InlineData(DType.Q8_0, 512, 2048, 32)]
    [InlineData(DType.Q4_K, 512, 2048, 32)]
    [InlineData(DType.Q4_K, 2048, 512, 32)]
    [InlineData(DType.Q4_K, 7, 256, 32)]
    [InlineData(DType.Q4_K, 513, 2048, 16)]
    [InlineData(DType.Q6_K, 512, 2048, 32)]
    [InlineData(DType.BFloat16, 64, 2048, 32)]
    [InlineData(DType.Q4_K, 512, 2048, 32, true)]
    [InlineData(DType.Q8_0, 512, 2048, 32, true)]
    [InlineData(DType.Q6_K, 512, 2048, 32, true)]
    public void MatVecMany_MatchesPerMatrixMatVecBitForBit(DType dtype, int rows, int cols, int rowBlock, bool shareInputs = false)
    {
        const int count = 5;
        var rng = new Random(77 + (int)dtype + rows);
        var weights = new byte[count][];
        var inputs = new float[count][];
        for (int i = 0; i < count; i++)
        {
            weights[i] = BuildWeights(dtype, rows, cols, rng);
            inputs[i] = new float[cols];
            for (int j = 0; j < cols; j++) inputs[i][j] = Uniform(rng, -2f, 2f);
        }
        // Shared inputs (a decode step's gate and up matvecs read one vector): MatVecMany quantizes it once.
        if (shareInputs) { inputs[1] = inputs[0]; inputs[3] = inputs[0]; }

        var expected = new float[count * rows];
        var actual = new float[count * rows];
        var handles = new System.Runtime.InteropServices.GCHandle[2 * count];
        try
        {
            float** outs = stackalloc float*[count];
            byte** ws = stackalloc byte*[count];
            float** ins = stackalloc float*[count];
            fixed (float* e = expected, a = actual)
            {
                for (int i = 0; i < count; i++)
                {
                    handles[2 * i] = System.Runtime.InteropServices.GCHandle.Alloc(weights[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                    handles[2 * i + 1] = System.Runtime.InteropServices.GCHandle.Alloc(inputs[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                    ws[i] = (byte*)handles[2 * i].AddrOfPinnedObject();
                    ins[i] = (float*)handles[2 * i + 1].AddrOfPinnedObject();
                    outs[i] = a + (long)i * rows;
                    SimdKernels.MatVec(e + (long)i * rows, ws[i], ins[i], rows, cols, dtype);
                }
                MultiTokenMatVec.MatVecMany(outs, ws, ins, count, rows, cols, dtype, rowBlock);
            }
        }
        finally
        {
            foreach (var h in handles) if (h.IsAllocated) h.Free();
        }

        Assert.True(Array.Exists(expected, v => v != 0f), "expected output is all zeros");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"{dtype} rows={rows} cols={cols}: item {i / rows} row {i % rows}: MatVec {expected[i]} vs MatVecMany {actual[i]}");
    }

    /// <summary>
    /// <see cref="MultiTokenMatVec.MatVecGroups"/>: groups with uneven token counts (including one token), bit-identical to
    /// <see cref="MultiTokenMatVec.MatVec"/> per group with <c>parallel: false</c>, which the prefill MoE used before.
    /// </summary>
    [Theory]
    [InlineData(DType.Q8_0, 512, 2048)]
    [InlineData(DType.Q4_K, 512, 2048)]
    [InlineData(DType.Q4_K, 513, 2048)]
    [InlineData(DType.Q4_K, 2048, 512)]
    [InlineData(DType.Q6_K, 2048, 512)]
    [InlineData(DType.Q6_K, 512, 2048)]
    [InlineData(DType.BFloat16, 64, 2048)]
    // The opt-in Q8_K activation (STINGRAY_Q4E_Q4K_Q8K) on the grouped path: equal to MatVecQ4KQ8K per group.
    [InlineData(DType.Q4_K, 512, 2048, true)]
    [InlineData(DType.Q4_K, 2048, 512, true)]
    [InlineData(DType.Q4_K, 512, 2048, true, true)]
    public void MatVecGroups_MatchesPerGroupSerialMatVecBitForBit(DType dtype, int rows, int cols, bool q8k = false, bool oddBlock = false)
    {
        int[] tokenCounts = [1, 9, 3, 17, 8, 2];
        int count = tokenCounts.Length;
        var rng = new Random(91 + (int)dtype + rows);
        var weights = new byte[count][];
        var inputs = new float[count][];
        var expected = new float[count][];
        var actual = new float[count][];
        for (int i = 0; i < count; i++)
        {
            weights[i] = BuildWeights(dtype, rows, cols, rng);
            inputs[i] = new float[tokenCounts[i] * cols];
            for (int j = 0; j < inputs[i].Length; j++) inputs[i][j] = Uniform(rng, -2f, 2f);
            expected[i] = new float[tokenCounts[i] * rows];
            actual[i] = new float[tokenCounts[i] * rows];
        }

        var handles = new System.Runtime.InteropServices.GCHandle[4 * count];
        try
        {
            float** outs = stackalloc float*[count];
            byte** ws = stackalloc byte*[count];
            float** ins = stackalloc float*[count];
            int* toks = stackalloc int[count];
            for (int i = 0; i < count; i++)
            {
                handles[4 * i] = System.Runtime.InteropServices.GCHandle.Alloc(weights[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                handles[4 * i + 1] = System.Runtime.InteropServices.GCHandle.Alloc(inputs[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                handles[4 * i + 2] = System.Runtime.InteropServices.GCHandle.Alloc(expected[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                handles[4 * i + 3] = System.Runtime.InteropServices.GCHandle.Alloc(actual[i], System.Runtime.InteropServices.GCHandleType.Pinned);
                ws[i] = (byte*)handles[4 * i].AddrOfPinnedObject();
                ins[i] = (float*)handles[4 * i + 1].AddrOfPinnedObject();
                outs[i] = (float*)handles[4 * i + 3].AddrOfPinnedObject();
                toks[i] = tokenCounts[i];
                if (q8k)
                    MultiTokenMatVec.MatVecQ4KQ8K((float*)handles[4 * i + 2].AddrOfPinnedObject(), ws[i], ins[i], tokenCounts[i], rows, cols, parallel: false);
                else
                    MultiTokenMatVec.MatVec((float*)handles[4 * i + 2].AddrOfPinnedObject(), ws[i], ins[i], tokenCounts[i], rows, cols, dtype, parallel: false);
            }
            MultiTokenMatVec.MatVecGroups(outs, ws, ins, toks, count, rows, cols, dtype, rowBlock: oddBlock ? 3 : 16, q4kQ8k: q8k);
        }
        finally
        {
            foreach (var h in handles) if (h.IsAllocated) h.Free();
        }

        for (int i = 0; i < count; i++)
        {
            Assert.True(Array.Exists(expected[i], v => v != 0f), $"group {i}: expected output is all zeros");
            for (int j = 0; j < expected[i].Length; j++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i][j]) == BitConverter.SingleToInt32Bits(actual[i][j]),
                    $"{dtype} rows={rows} cols={cols}: group {i} token {j / rows} row {j % rows}: MatVec {expected[i][j]} vs MatVecGroups {actual[i][j]}");
        }
    }

    /// <summary>
    /// <see cref="MultiTokenMatVec.MatVecPicked"/>: groups that choose from one shared input, bit-identical to <see cref="MultiTokenMatVec.MatVec"/>
    /// on a copy of the chosen rows. FP32 is not read in blocks and takes the copying way inside.
    /// </summary>
    [Theory]
    [InlineData(DType.Q8_0, 512, 2048)]
    [InlineData(DType.Q4_K, 513, 2048)]
    [InlineData(DType.Q4_K, 2048, 512)]
    [InlineData(DType.Q6_K, 512, 2048)]
    [InlineData(DType.BFloat16, 64, 2048)]
    [InlineData(DType.Float32, 96, 256)]
    [InlineData(DType.Q4_K, 512, 2048, true)]
    public void MatVecPicked_MatchesMatVecOnTheChosenRowsBitForBit(DType dtype, int rows, int cols, bool q8k = false)
    {
        const int inputTokens = 23;
        var rng = new Random(17 + (int)dtype + rows);
        int[][] picks = [[4], [0, 1, 2, 5, 6, 9, 11, 20, 22], [22, 3, 3], [.. Enumerable.Range(3, 17)], [7, 8]];
        var input = new float[inputTokens * cols];
        for (int i = 0; i < input.Length; i++) input[i] = Uniform(rng, -2f, 2f);
        var weights = picks.Select(_ => BuildWeights(dtype, rows, cols, rng)).ToArray();
        var expected = picks.Select((p, i) =>
        {
            var chosen = p.SelectMany(t => input.AsSpan(t * cols, cols).ToArray()).ToArray();
            var output = new float[p.Length * rows];
            fixed (float* po = output, pi = chosen)
            fixed (byte* pw = weights[i])
                if (q8k) MultiTokenMatVec.MatVecQ4KQ8K(po, pw, pi, p.Length, rows, cols, parallel: false);
                else MultiTokenMatVec.MatVec(po, pw, pi, p.Length, rows, cols, dtype, parallel: false);
            return output;
        }).ToArray();
        var actual = picks.Select(p => new float[p.Length * rows]).ToArray();

        var pins = new List<System.Runtime.InteropServices.GCHandle>();
        nint Pin(object array)
        {
            pins.Add(System.Runtime.InteropServices.GCHandle.Alloc(array, System.Runtime.InteropServices.GCHandleType.Pinned));
            return pins[^1].AddrOfPinnedObject();
        }
        try
        {
            nint[] outs = [.. actual.Select(Pin)], ws = [.. weights.Select(Pin)], chosen = [.. picks.Select(Pin)];
            int[] counts = [.. picks.Select(p => p.Length)];
            fixed (nint* po = outs, pw = ws, pc = chosen)
            fixed (int* pt = counts)
            fixed (float* pi = input)
                MultiTokenMatVec.MatVecPicked((float**)po, (byte**)pw, pi, inputTokens, (int**)pc, pt, picks.Length, rows, cols, dtype, q8k);
        }
        finally
        {
            foreach (var pin in pins) pin.Free();
        }

        for (int i = 0; i < picks.Length; i++)
        {
            Assert.True(Array.Exists(expected[i], v => v != 0f), $"group {i}: expected output is all zeros");
            for (int j = 0; j < expected[i].Length; j++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i][j]) == BitConverter.SingleToInt32Bits(actual[i][j]),
                    $"{dtype} rows={rows} cols={cols}: group {i} token {j / rows} row {j % rows}: MatVec {expected[i][j]} vs MatVecPicked {actual[i][j]}");
        }
    }

    private static float Uniform(Random rng, float lo, float hi) => lo + rng.NextSingle() * (hi - lo);

    private static void WriteHalf(byte[] buf, int offset, Half value) =>
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(offset), BitConverter.HalfToUInt16Bits(value));

    private static byte[] BuildWeights(DType dtype, int rows, int cols, Random rng)
    {
        switch (dtype)
        {
            case DType.Q8_0:
            {
                // Block: [d: Half][qs: 32 x int8], 34 bytes per 32 values.
                int bpr = (cols / 32) * 34;
                var w = new byte[rows * bpr];
                for (int r = 0; r < rows; r++)
                    for (int b = 0; b < cols / 32; b++)
                    {
                        int off = r * bpr + b * 34;
                        WriteHalf(w, off, (Half)Uniform(rng, 0.001f, 0.011f));
                        rng.NextBytes(w.AsSpan(off + 2, 32));
                    }
                return w;
            }
            case DType.Q4_K:
            {
                // Block: [d: Half][dmin: Half][scales: 12 bytes][qs: 128 bytes], 144 bytes per 256 values.
                int bpr = (cols / 256) * 144;
                var w = new byte[rows * bpr];
                for (int r = 0; r < rows; r++)
                    for (int b = 0; b < cols / 256; b++)
                    {
                        int off = r * bpr + b * 144;
                        WriteHalf(w, off, (Half)Uniform(rng, 0.001f, 0.01f));
                        WriteHalf(w, off + 2, (Half)Uniform(rng, 0.001f, 0.01f));
                        rng.NextBytes(w.AsSpan(off + 4, 140));
                    }
                return w;
            }
            case DType.Q6_K:
            {
                // Block: [ql: 128][qh: 64][scales: 16 x int8][d: Half], 210 bytes per 256 values.
                int bpr = (cols / 256) * 210;
                var w = new byte[rows * bpr];
                for (int r = 0; r < rows; r++)
                    for (int b = 0; b < cols / 256; b++)
                    {
                        int off = r * bpr + b * 210;
                        rng.NextBytes(w.AsSpan(off, 208));
                        WriteHalf(w, off + 208, (Half)Uniform(rng, 0.001f, 0.01f));
                    }
                return w;
            }
            case DType.Float32:
            {
                var values = new float[rows * cols];
                for (int i = 0; i < values.Length; i++) values[i] = Uniform(rng, -0.1f, 0.1f);
                return System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            }
            case DType.BFloat16:
            {
                var w = new byte[rows * cols * 2];
                for (int i = 0; i < rows * cols; i++)
                {
                    uint bits = BitConverter.SingleToUInt32Bits(Uniform(rng, -1f, 1f));
                    BinaryPrimitives.WriteUInt16LittleEndian(w.AsSpan(2 * i), (ushort)(bits >> 16));
                }
                return w;
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "Not a blocked dtype.");
        }
    }
}
