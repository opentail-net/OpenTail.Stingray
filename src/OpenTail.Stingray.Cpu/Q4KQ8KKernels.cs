namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Q4_K x Q8_K dot products that mirror ggml_vec_dot_q4_K_q8_K (AVX2 branch and ggml_vec_dot_q4_K_q8_K_generic), instruction for instruction.
/// The activation is quantized once per row into ggml's Q8_K values, held in the struct-of-arrays scratch of <see cref="SimdKernels.QuantizeRowToQ8K"/>.
/// <see cref="DotQ4K_Q8K_4In"/> is bit-identical to four <see cref="DotQ4K_Q8K"/> calls: each accumulator runs the same operations in the same order.
/// </summary>
public static unsafe class Q4KQ8KKernels
{
    // Q4_K block: d (fp16) at 0, dmin (fp16) at 2, 12 packed scale/min bytes at 4, 128 quant bytes at 16.
    private const int BlockBytes = 144;

    /// <summary>Dot product of one Q4_K row with a Q8_K activation. Uses the AVX2 port when AVX2 and FMA are available.</summary>
    public static float DotQ4K_Q8K(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        if (Avx2.IsSupported && Fma.IsSupported)
            return DotQ4K_Q8K_Avx2(row, scratch, nb);
        return DotQ4K_Q8K_Scalar(row, scratch, nb);
    }

    /// <summary>
    /// Four activations against one Q4_K row in one pass. Each result is bit-identical to <see cref="DotQ4K_Q8K"/> on the same scratch.
    /// </summary>
    public static void DotQ4K_Q8K_4In(byte* row, byte* s0, byte* s1, byte* s2, byte* s3, int cols,
        out float r0, out float r1, out float r2, out float r3)
    {
        int nb = cols / 256;
        if (!(Avx2.IsSupported && Fma.IsSupported))
        {
            r0 = DotQ4K_Q8K_Scalar(row, s0, nb);
            r1 = DotQ4K_Q8K_Scalar(row, s1, nb);
            r2 = DotQ4K_Q8K_Scalar(row, s2, nb);
            r3 = DotQ4K_Q8K_Scalar(row, s3, nb);
            return;
        }

        var v0 = new Q8Views(s0, nb);
        var v1 = new Q8Views(s1, nb);
        var v2 = new Q8Views(s2, nb);
        var v3 = new Q8Views(s3, nb);

        Vector256<byte> m4 = Vector256.Create((byte)0x0F);
        ReadOnlySpan<byte> shuffle = ScaleShuffleK4;
        uint* utmp = stackalloc uint[4];

        Vector256<float> acc0 = Vector256<float>.Zero, acc1 = Vector256<float>.Zero;
        Vector256<float> acc2 = Vector256<float>.Zero, acc3 = Vector256<float>.Zero;
        Vector128<float> accM0 = Vector128<float>.Zero, accM1 = Vector128<float>.Zero;
        Vector128<float> accM2 = Vector128<float>.Zero, accM3 = Vector128<float>.Zero;

        for (int i = 0; i < nb; i++)
        {
            byte* x = row + i * BlockBytes;
            byte* q4 = x + 16;
            float h = HalfConv.ToFloat(x);
            float hMin = HalfConv.ToFloat(x + 2);

            UnpackScales(x + 4, utmp);
            Vector256<short> mins_and_scales = Avx2.ConvertToVector256Int16(Vector128.Create(utmp[0], utmp[1], utmp[2], utmp[3]).AsByte());
            Vector128<short> sc128 = mins_and_scales.GetLower();
            Vector256<byte> scales = Vector256.Create(sc128, sc128).AsByte();
            Vector128<short> mins = mins_and_scales.GetUpper();

            float yd0 = v0.D[i], yd1 = v1.D[i], yd2 = v2.D[i], yd3 = v3.D[i];
            accM0 = MinAccumulate(accM0, -yd0 * hMin, mins, BsumPairs(v0.Bsums + i * 16));
            accM1 = MinAccumulate(accM1, -yd1 * hMin, mins, BsumPairs(v1.Bsums + i * 16));
            accM2 = MinAccumulate(accM2, -yd2 * hMin, mins, BsumPairs(v2.Bsums + i * 16));
            accM3 = MinAccumulate(accM3, -yd3 * hMin, mins, BsumPairs(v3.Bsums + i * 16));

            Vector256<int> sumi0 = Vector256<int>.Zero, sumi1 = Vector256<int>.Zero;
            Vector256<int> sumi2 = Vector256<int>.Zero, sumi3 = Vector256<int>.Zero;

            for (int j = 0; j < 4; j++)
            {
                Vector256<byte> scaleL = Avx2.Shuffle(scales, LoadMask(shuffle, 2 * j));
                Vector256<byte> scaleH = Avx2.Shuffle(scales, LoadMask(shuffle, 2 * j + 1));

                Vector256<byte> q4bits = Avx.LoadVector256(q4 + 32 * j);
                Vector256<byte> q4l = Avx2.And(q4bits, m4);
                Vector256<byte> q4h = Avx2.And(Avx2.ShiftRightLogical(q4bits.AsInt16(), 4).AsByte(), m4);

                int qOff = i * 256 + 64 * j;
                sumi0 = Avx2.Add(sumi0, GroupSum(q4l, q4h, Avx.LoadVector256(v0.Qs + qOff), Avx.LoadVector256(v0.Qs + qOff + 32), scaleL, scaleH));
                sumi1 = Avx2.Add(sumi1, GroupSum(q4l, q4h, Avx.LoadVector256(v1.Qs + qOff), Avx.LoadVector256(v1.Qs + qOff + 32), scaleL, scaleH));
                sumi2 = Avx2.Add(sumi2, GroupSum(q4l, q4h, Avx.LoadVector256(v2.Qs + qOff), Avx.LoadVector256(v2.Qs + qOff + 32), scaleL, scaleH));
                sumi3 = Avx2.Add(sumi3, GroupSum(q4l, q4h, Avx.LoadVector256(v3.Qs + qOff), Avx.LoadVector256(v3.Qs + qOff + 32), scaleL, scaleH));
            }

            acc0 = BlockAccumulate(acc0, yd0 * h, sumi0);
            acc1 = BlockAccumulate(acc1, yd1 * h, sumi1);
            acc2 = BlockAccumulate(acc2, yd2 * h, sumi2);
            acc3 = BlockAccumulate(acc3, yd3 * h, sumi3);
        }

        r0 = Reduce(acc0, accM0);
        r1 = Reduce(acc1, accM1);
        r2 = Reduce(acc2, accM2);
        r3 = Reduce(acc3, accM3);
    }

    /// <summary>
    /// Quantizes <paramref name="input"/> once to Q8_K, then computes output[r] = dot(row r, input) for every row.
    /// </summary>
    public static void MatVecQ4K_Q8K(float* output, byte* weights, float* input, int rows, int cols)
    {
        int scratchBytes = SimdKernels.Q8KScratchBytes(cols);
        byte* scratch = stackalloc byte[scratchBytes];
        SimdKernels.QuantizeRowToQ8K(input, cols, scratch);

        long bytesPerRow = (long)(cols / 256) * BlockBytes;
        if (rows >= 64)
            SimdKernels.KernelFor(0, rows, r => output[r] = DotQ4K_Q8K(weights + r * bytesPerRow, scratch, cols));
        else
            for (int r = 0; r < rows; r++)
                output[r] = DotQ4K_Q8K(weights + r * bytesPerRow, scratch, cols);
    }

    // Port of the AVX2 branch of ggml_vec_dot_q4_K_q8_K. One super-block per iteration.
    internal static float DotQ4K_Q8K_Avx2(byte* row, byte* scratch, int nb)
    {
        var v = new Q8Views(scratch, nb);
        Vector256<byte> m4 = Vector256.Create((byte)0x0F);
        ReadOnlySpan<byte> shuffle = ScaleShuffleK4;
        uint* utmp = stackalloc uint[4];

        Vector256<float> acc = Vector256<float>.Zero;
        Vector128<float> accM = Vector128<float>.Zero;

        for (int i = 0; i < nb; i++)
        {
            byte* x = row + i * BlockBytes;
            byte* q4 = x + 16;
            float yd = v.D[i];
            float d = yd * HalfConv.ToFloat(x);
            float dmin = -yd * HalfConv.ToFloat(x + 2);

            UnpackScales(x + 4, utmp);
            Vector256<short> mins_and_scales = Avx2.ConvertToVector256Int16(Vector128.Create(utmp[0], utmp[1], utmp[2], utmp[3]).AsByte());
            Vector128<short> sc128 = mins_and_scales.GetLower();
            Vector256<byte> scales = Vector256.Create(sc128, sc128).AsByte();

            accM = MinAccumulate(accM, dmin, mins_and_scales.GetUpper(), BsumPairs(v.Bsums + i * 16));

            Vector256<int> sumi = Vector256<int>.Zero;
            for (int j = 0; j < 4; j++)
            {
                Vector256<byte> scaleL = Avx2.Shuffle(scales, LoadMask(shuffle, 2 * j));
                Vector256<byte> scaleH = Avx2.Shuffle(scales, LoadMask(shuffle, 2 * j + 1));

                Vector256<byte> q4bits = Avx.LoadVector256(q4 + 32 * j);
                Vector256<byte> q4l = Avx2.And(q4bits, m4);
                Vector256<byte> q4h = Avx2.And(Avx2.ShiftRightLogical(q4bits.AsInt16(), 4).AsByte(), m4);

                int qOff = i * 256 + 64 * j;
                sumi = Avx2.Add(sumi, GroupSum(q4l, q4h, Avx.LoadVector256(v.Qs + qOff), Avx.LoadVector256(v.Qs + qOff + 32), scaleL, scaleH));
            }

            acc = BlockAccumulate(acc, d, sumi);
        }
        return Reduce(acc, accM);
    }

    // Port of ggml_vec_dot_q4_K_q8_K_generic. Integer work is exact; float steps follow the C order.
    internal static float DotQ4K_Q8K_Scalar(byte* row, byte* scratch, int nb)
    {
        var v = new Q8Views(scratch, nb);
        uint* utmp = stackalloc uint[4];
        byte* scales = (byte*)utmp;
        byte* mins = (byte*)(utmp + 2);
        float* sums = stackalloc float[8];
        int* aux32 = stackalloc int[8];
        new Span<float>(sums, 8).Clear();

        float sumf = 0f;
        for (int i = 0; i < nb; i++)
        {
            byte* x = row + i * BlockBytes;
            byte* q4 = x + 16;
            sbyte* q8 = v.Qs + i * 256;
            short* bsums = v.Bsums + i * 16;

            UnpackScales(x + 4, utmp);
            new Span<int>(aux32, 8).Clear();

            // Group j (32 values) takes the low nibbles of q4[32*(j/2)..] for even j and the high nibbles for odd j.
            for (int j = 0; j < 8; j++)
            {
                int scale = scales[j];
                byte* qb = q4 + 32 * (j >> 1);
                int shift = (j & 1) * 4;
                for (int s = 0; s < 4; s++)
                    for (int l = 0; l < 8; l++)
                    {
                        int idx = 8 * s + l;
                        int a = (qb[idx] >> shift) & 0xF;
                        aux32[l] += scale * (q8[32 * j + idx] * a);
                    }
            }

            int sumi = 0;
            for (int g = 0; g < 16; g++)
                sumi += bsums[g] * mins[g >> 1];

            float d = HalfConv.ToFloat(x) * v.D[i];
            for (int l = 0; l < 8; l++)
                sums[l] += d * aux32[l];
            float dmin = HalfConv.ToFloat(x + 2) * v.D[i];
            sumf -= dmin * sumi;
        }
        for (int l = 0; l < 8; l++)
            sumf += sums[l];
        return sumf;
    }

    // ggml kmask1/2/3 unpacking of the 12 packed scale and min bytes into utmp[0..3].
    private static void UnpackScales(byte* packed, uint* utmp)
    {
        const uint kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
        utmp[0] = Unsafe.ReadUnaligned<uint>(packed);
        utmp[1] = Unsafe.ReadUnaligned<uint>(packed + 4);
        utmp[2] = Unsafe.ReadUnaligned<uint>(packed + 8);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        uint uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
    }

    // Pairwise sums of the 16 bsums of one super-block into 8 sums, one per 32-value group (ggml: _mm_hadd_epi16 of the two halves).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<short> BsumPairs(short* bsums)
    {
        Vector256<short> q8sums = Avx.LoadVector256(bsums);
        return Ssse3.HorizontalAdd(q8sums.GetLower(), q8sums.GetUpper());
    }

    // accM += dmin * (mins . bsum pairs), 4 lanes, one FMA per lane as in ggml.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> MinAccumulate(Vector128<float> accM, float dmin, Vector128<short> mins, Vector128<short> q8s)
    {
        Vector128<int> prod = Sse2.MultiplyAddAdjacent(mins, q8s);
        return Fma.MultiplyAdd(Vector128.Create(dmin), Sse2.ConvertToVector128Single(prod), accM);
    }

    // Sum of the low-nibble and high-nibble products of one 64-value chunk, both scaled by their group scale.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> GroupSum(Vector256<byte> q4l, Vector256<byte> q4h, Vector256<sbyte> q8l, Vector256<sbyte> q8h,
        Vector256<byte> scaleL, Vector256<byte> scaleH)
    {
        Vector256<int> p32l = Avx2.MultiplyAddAdjacent(scaleL.AsInt16(), Avx2.MultiplyAddAdjacent(q4l, q8l));
        Vector256<int> p32h = Avx2.MultiplyAddAdjacent(scaleH.AsInt16(), Avx2.MultiplyAddAdjacent(q4h, q8h));
        return Avx2.Add(p32l, p32h);
    }

    // acc = d * sumi + acc, one FMA per lane.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> BlockAccumulate(Vector256<float> acc, float d, Vector256<int> sumi) =>
        Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);

    // ggml tail: hsum_float_8(acc) + the lane 0 of acc_m after its movehl/add/movehdup/add_ss reduction.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Reduce(Vector256<float> acc, Vector128<float> accM)
    {
        accM = Sse.Add(accM, Sse.MoveHighToLow(accM, accM));
        accM = Sse.AddScalar(accM, Sse3.MoveHighAndDuplicate(accM));
        return HSum256(acc) + accM.ToScalar();
    }

    // Port of hsum_float_8 (same lane order).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum256(Vector256<float> x)
    {
        Vector128<float> res = x.GetUpper();
        res = Sse.Add(res, x.GetLower());
        res = Sse.Add(res, Sse.MoveHighToLow(res, res));
        res = Sse.AddScalar(res, Sse3.MoveHighAndDuplicate(res));
        return res.ToScalar();
    }

    // get_scale_shuffle_k4(index): 32 bytes at 32 * index of the table.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> LoadMask(ReadOnlySpan<byte> table, int index) =>
        System.Runtime.InteropServices.MemoryMarshal.Read<Vector256<byte>>(table.Slice(32 * index));

    // get_scale_shuffle_k4 from ggml's x86 quants.c, 8 rows of 32 bytes.
    private static ReadOnlySpan<byte> ScaleShuffleK4 =>
    [
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    ];

    // Pointers into one Q8_K scratch (layout of SimdKernels.QuantizeRowToQ8K): d[nb], qs[nb*256], bsums[nb*16].
    private readonly struct Q8Views
    {
        public readonly float* D;
        public readonly sbyte* Qs;
        public readonly short* Bsums;

        public Q8Views(byte* scratch, int nb)
        {
            D = (float*)scratch;
            Qs = (sbyte*)(scratch + nb * 4);
            Bsums = (short*)(scratch + nb * 4 + nb * 256);
        }
    }
}
