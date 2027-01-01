using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Cache-blocked FP32 GEMM for <c>Y[m, n] = X[m, k] · Wᵀ + bias</c> where <c>W</c> is a
/// row-major <c>[n, k]</c> Linear weight, repacked once into 16-column panels
/// (<c>[ceil(n/16)][k][16]</c>, zero-padded) by <see cref="PackWeights"/>.
///
/// <para><b>Why this exists.</b> <see cref="SimdKernels.MatMulBatchedF32"/> computes each output
/// as a full-length dot product (2 tokens × 4 weight rows, horizontal reductions at the end) and
/// re-streams the whole activation matrix once per 4 weight rows. That is the right shape for
/// decode-sized batches but leaves most of the FMA throughput unused once <c>m</c> is in the
/// hundreds/thousands (diffusion DiT token counts). This kernel uses the classic 6×16
/// broadcast-FMA register tile (12 YMM accumulators, the same shape as
/// <see cref="SimdKernels.GemmF32_6x2"/>) over K-blocks small enough that a panel slice stays in
/// L1 and an activation row-block stays in L2.</para>
///
/// <para>Summation order differs from the dot-product kernel (K is accumulated in <see cref="Kc"/>
/// blocks, lane-wise), so results agree to FP32 rounding, not bitwise.</para>
/// </summary>
public static unsafe class PackedSgemmF32
{
    public const int Nr = 16;
    public const int Mr = 6;
    /// <summary>K-block: a 256×16 panel slice is 16 KB (L1-resident across a row block).</summary>
    public const int Kc = 256;

    /// <summary>Fewest rows for which <see cref="GemmQuant"/> makes another task.</summary>
    private const int QuantRows = 384;

    /// <summary>A task of <see cref="GemmQuant"/> gets no fewer rows than this: below it, unpacking the weights again costs more than the threads gain.</summary>
    private const int FewestRows = 96;
    /// <summary>Rows per work item: 96×256×4 = 96 KB activation slice (L2-resident across panels).</summary>
    public const int Mc = 96;
    /// <summary>Panels per work item (64 output columns).</summary>
    public const int NcPanels = 4;

    public static bool IsSupported => Avx2.IsSupported && Fma.IsSupported;

    public static long PackedFloats(int n, int k) => (long)((n + Nr - 1) / Nr) * k * Nr;

    /// <summary>Allocates (64-byte aligned native memory) and fills the panel layout. Free with
    /// <see cref="NativeMemory.AlignedFree"/>.</summary>
    public static float* PackWeights(float* w, int n, int k)
    {
        long count = PackedFloats(n, k);
        var dst = (float*)NativeMemory.AlignedAlloc((nuint)(count * sizeof(float)), 64);
        int panels = (n + Nr - 1) / Nr;
        Parallel.For(0, panels, p =>
        {
            float* pd = dst + (long)p * k * Nr;
            int c0 = p * Nr;
            int valid = Math.Min(Nr, n - c0);
            for (int j = 0; j < Nr; j++)
            {
                if (j < valid)
                {
                    float* src = w + (long)(c0 + j) * k;
                    for (int kk = 0; kk < k; kk++) pd[(long)kk * Nr + j] = src[kk];
                }
                else
                {
                    for (int kk = 0; kk < k; kk++) pd[(long)kk * Nr + j] = 0f;
                }
            }
        });
        return dst;
    }

    /// <summary>
    /// <see cref="PackWeights"/> for a weight read through strides: output row <c>r</c> and input column <c>c</c> are
    /// <c>src[r * rowStride + c * colStride]</c>. Lets a caller pack one head's K or V straight out of a fused QKV row
    /// buffer, without first copying or transposing it. Same panel layout as <see cref="PackWeights"/>, so
    /// <see cref="Gemm"/> sees the same values in the same order. Free with <see cref="NativeMemory.AlignedFree"/>.
    /// </summary>
    public static float* PackWeightsStrided(float* src, int n, int k, long rowStride, long colStride)
    {
        long count = PackedFloats(n, k);
        var dst = (float*)NativeMemory.AlignedAlloc((nuint)(count * sizeof(float)), 64);
        int panels = (n + Nr - 1) / Nr;
        Parallel.For(0, panels, p =>
        {
            float* pd = dst + (long)p * k * Nr;
            int c0 = p * Nr;
            int valid = Math.Min(Nr, n - c0);
            for (int kk = 0; kk < k; kk++)
            {
                float* row = pd + (long)kk * Nr;
                for (int j = 0; j < Nr; j++)
                    row[j] = j < valid ? src[(long)(c0 + j) * rowStride + (long)kk * colStride] : 0f;
            }
        });
        return dst;
    }
    public static void Gemm(float* output, float* input, float* packedW, float* bias, int m, int n, int k)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("PackedSgemmF32 requires AVX2 and FMA.");
        if (m <= 0 || n <= 0) return;

        int panels = (n + Nr - 1) / Nr;
        int mBlocks = (m + Mc - 1) / Mc;
        int nBlocks = (panels + NcPanels - 1) / NcPanels;
        int tasks = mBlocks * nBlocks;

        nint o = (nint)output, x = (nint)input, w = (nint)packedW, b = (nint)bias;
        if (tasks == 1)
        {
            RunTile(output, input, packedW, bias, m, n, k, 0, 0);
            return;
        }
        SimdKernels.TakeTurns(tasks, t =>
        {
            // n-block outer so neighbouring tasks share the same activation rows in L3.
            int mb = t % mBlocks, nb = t / mBlocks;
            RunTile((float*)o, (float*)x, (float*)w, (float*)b, m, n, k, mb, nb);
        });
    }

    /// <summary><see cref="Gemm"/> on the calling thread, for callers that already spread their own blocks over the threads.</summary>
    public static void GemmSerial(float* output, float* input, float* packedW, float* bias, int m, int n, int k)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("PackedSgemmF32 requires AVX2 and FMA.");
        int panels = (n + Nr - 1) / Nr;
        for (int nb = 0; nb * NcPanels < panels; nb++)
            for (int mb = 0; mb * Mc < m; mb++)
                RunTile(output, input, packedW, bias, m, n, k, mb, nb);
    }

    private static void RunTile(float* output, float* input, float* packedW, float* bias,
        int m, int n, int k, int mb, int nb)
    {
        int r0 = mb * Mc, r1 = Math.Min(m, r0 + Mc);
        int p0 = nb * NcPanels, p1 = Math.Min((n + Nr - 1) / Nr, p0 + NcPanels);
        if (m >= TogetherRows && k % PageFloats == 0)
        {
            RunTileTogether(output, input, packedW, bias, n, k, r0, r1, p0, p1);
            return;
        }
        for (int k0 = 0; k0 < k; k0 += Kc)
        {
            int kc = Math.Min(Kc, k - k0);
            bool acc = k0 > 0;
            for (int p = p0; p < p1; p++)
            {
                int c0 = p * Nr;
                int valid = Math.Min(Nr, n - c0);
                float* bp = packedW + (long)p * k * Nr + (long)k0 * Nr;
                Panel(input + (long)r0 * k + k0, k, bp, kc, output + (long)r0 * n + c0, n, r1 - r0, valid, acc);
            }
        }

        if (bias != null)
        {
            int c0 = p0 * Nr, c1 = Math.Min(n, p1 * Nr);
            for (int r = r0; r < r1; r++)
            {
                float* orow = output + (long)r * n;
                int c = c0;
                for (; c + 8 <= c1; c += 8)
                    Avx.Store(orow + c, Avx.Add(Avx.LoadVector256(orow + c), Avx.LoadVector256(bias + c)));
                for (; c < c1; c++) orow[c] += bias[c];
            }
        }
    }

    private const int PageFloats = 1024, TogetherRows = 1024;

    /// <summary>
    /// The same tile with its input rows copied next to each other, and its results collected before they are written out. Rows of 1024, 2048, 3072, ...
    /// values lie whole pages apart, so all of a tile's rows compete for the same few places in the L1 cache. The bits do not change. Measured on
    /// 2026-12-25: 2 to 9% faster from 1024 rows on (10% in bge-m3); the same at 512, much slower at 128; other row lengths gain nothing.
    /// </summary>
    private static void RunTileTogether(float* output, float* input, float* packedW, float* bias, int n, int k, int r0, int r1, int p0, int p1)
    {
        const int width = NcPanels * Nr;
        int rows = r1 - r0, c0 = p0 * Nr, columns = Math.Min(n, p1 * Nr) - c0;
        float[] rented = System.Buffers.ArrayPool<float>.Shared.Rent(Mc * (Kc + width) + Nr);
        fixed (float* start = rented)
        {
            float* near = (float*)(((nint)start + 63) & ~63), results = near + Mc * Kc;
            for (int k0 = 0; k0 < k; k0 += Kc)
            {
                int kc = Math.Min(Kc, k - k0);
                bool acc = k0 > 0;
                for (int r = 0; r < rows; r++)
                    new ReadOnlySpan<float>(input + (long)(r0 + r) * k + k0, kc).CopyTo(new Span<float>(near + r * Kc, kc));
                for (int p = p0; p < p1; p++)
                {
                    Panel(near, Kc, packedW + (long)p * k * Nr + (long)k0 * Nr, kc, results + (p - p0) * Nr, width, rows, Nr, acc);
                }
            }
            for (int r = 0; r < rows; r++)
            {
                var result = new Span<float>(results + r * width, columns);
                if (bias != null) System.Numerics.Tensors.TensorPrimitives.Add(result, new ReadOnlySpan<float>(bias + c0, columns), result);
                result.CopyTo(new Span<float>(output + (long)(r0 + r) * n + c0, columns));
            }
        }
        System.Buffers.ArrayPool<float>.Shared.Return(rented);
    }

    /// <summary>
    /// Same GEMM with <c>W</c> left in its GGUF block-quantized form: each task owns
    /// <see cref="NcPanels"/> panels (64 output rows) for ALL <paramref name="m"/> rows, and for each
    /// K-block dequantizes just those 64 rows × <see cref="Kc"/> into a thread-local panel buffer
    /// that stays in L2 while the 6×16 kernel sweeps every token. Each weight element is
    /// dequantized once per call, and activations stay FP32, unlike the int8-activation
    /// (Q8) paths, which are lossy on wide-range diffusion activations. For weights too large to
    /// keep a dequantized FP32 copy of.
    /// </summary>
    public static bool CanGemmQuant(DType dtype, int k)
    {
        int bs = DTypeInfo.BlockSize(dtype);
        return IsSupported && bs > 1 && Kc % bs == 0 && k % bs == 0;
    }

    /// <summary>From this many tokens on, the float product was faster than int8 for Q8_0, Q4_K and Q6_K alike or level with it
    /// (docs/4-performance/2026-12-22-cache-blocking-plan.md, step 4).</summary>
    public const int MinTokensForReading = 24;

    /// <summary>
    /// <see cref="CanGemmQuant"/> plus F16 and BF16 weights (block size 1: the same per-panel dequantize path works
    /// unchanged). Separate so existing <see cref="CanGemmQuant"/> callers keep their F16 routing; used by the
    /// vision encoders' batched linears (2026-09-27), whose F16 mmproj weights are too large to keep an FP32 copy of.
    /// </summary>
    public static bool CanGemmStreaming(DType dtype, int k) =>
        CanGemmQuant(dtype, k) || (IsSupported && (dtype is DType.Float16 or DType.BFloat16));

    /// <summary>
    /// output[m, n] = input[m, k] * weights[n, k]^T for the types of <see cref="CanGemmStreaming"/>, and for plain FP32 weights that are
    /// not worth keeping packed. <paramref name="bias"/>, n values or null, is added to every row.
    /// </summary>
    public static void GemmQuant(float* output, float* input, byte* weights, DType dtype, int m, int n, int k, float* bias = null)
    {
        if (!CanGemmStreaming(dtype, k) && !(IsSupported && dtype == DType.Float32)) throw new NotSupportedException($"GemmQuant: {dtype} with k={k}");
        if (m <= 0 || n <= 0) return;

        int bs = DTypeInfo.BlockSize(dtype);
        long rowBytes = (long)(k / bs) * DTypeInfo.BytesPerBlock(dtype);
        int panels = (n + Nr - 1) / Nr;
        int nBlocks = (panels + NcPanels - 1) / NcPanels;

        // Many rows are cut as well: a task's rows of one K-block then stay in L2, and there are enough tasks to share out evenly.
        // Each task unpacks its weights again, which costs little against so many rows. Measured: 1500 rows of 5120 inputs 20-25% faster, of 1280
        // the same, of 512 25% slower, so short rows stay whole. The bits do not change.
        int rowTasks = k < 1024 ? 1 : Math.Max(1, m / QuantRows);
        // Few output rows (260 in Qwen4's mix) make too few tasks for the threads, so the input rows are cut finer then.
        if (k >= 1024 && nBlocks * rowTasks < SimdKernels.CpuThreads) rowTasks = Math.Max(rowTasks, Math.Min(m / FewestRows, (2 * SimdKernels.CpuThreads + nBlocks - 1) / nBlocks));
        // Rounded up twice, so that the tasks always cover all m rows.
        int taskRows = ((m + rowTasks - 1) / rowTasks + Mr - 1) / Mr * Mr;
        // Long inputs: Mc rows at a time are copied next to each other, and so are the results. Rows of thousands of values lie pages apart, and a tile touches six of
        // each. Measured with BF16, 512, 1100 and 4096 rows: 9728 x 2560 weights 4, 11 and 21% faster, 2560 x 9728 18, 34 and 34%. Fewer rows gain nothing.
        bool together = m >= 512 && k >= 1024;
        const int width = NcPanels * Nr, weightFloats = width * Kc;
        long buffer = weightFloats + (together ? Mc * Kc + (long)taskRows * width : 0);

        nint o = (nint)output, x = (nint)input, w = (nint)weights, b = (nint)bias;
        SimdKernels.TakeTurns(nBlocks * rowTasks,
            () => System.Buffers.ArrayPool<float>.Shared.Rent(checked((int)buffer) + 8 * Kc + Nr),
            (task, rented) =>
            {
                fixed (float* start = rented)
                {
                    int nb = task / rowTasks, r0 = task % rowTasks * taskRows, r1 = Math.Min(m, r0 + taskRows);
                    float* bufBase = (float*)(((nint)start + 63) & ~63), unpacked = bufBase + buffer;
                    int p0 = nb * NcPanels, p1 = Math.Min(panels, p0 + NcPanels);
                    int c0 = p0 * Nr, c1 = Math.Min(n, p1 * Nr);
                    float* near = bufBase + weightFloats, results = near + Mc * Kc;
                    for (int k0 = 0; k0 < k; k0 += Kc)
                    {
                        int kc = Math.Min(Kc, k - k0);
                        int srcBytes = kc / bs * DTypeInfo.BytesPerBlock(dtype);
                        // Dequantize rows [c0, c1) x [k0, k0+kc) straight into panel layout.
                        for (int c = c0; c < p1 * Nr; c += 8)
                        {
                            for (int j = 0; j < 8; j++)
                            {
                                var row = new Span<float>(unpacked + j * Kc, kc);
                                if (c + j < c1)
                                    Dequantize.ToFloat32(new ReadOnlySpan<byte>((byte*)w + (c + j) * rowBytes + (long)k0 / bs * DTypeInfo.BytesPerBlock(dtype), srcBytes), row, dtype, kc);
                                else
                                    row.Clear();
                            }
                            Interleave8(unpacked, bufBase + (long)(c / Nr - p0) * Kc * Nr + c % Nr, kc);
                        }

                        bool acc = k0 > 0;
                        int step = together ? Mc : r1 - r0;
                        for (int b0 = r0; b0 < r1; b0 += step)
                        {
                            int rows = Math.Min(step, r1 - b0), lda = k, ldc = n;
                            float* from = (float*)x + (long)b0 * k + k0, to = (float*)o + (long)b0 * n;
                            if (together)
                            {
                                for (int r = 0; r < rows; r++)
                                    new ReadOnlySpan<float>(from + (long)r * k, kc).CopyTo(new Span<float>(near + r * kc, kc));
                                from = near;
                                to = results + (long)(b0 - r0) * width - c0;
                                (lda, ldc) = (kc, width);
                            }
                            for (int p = p0; p < p1; p++)
                            {
                                int valid = together ? Nr : Math.Min(Nr, n - p * Nr);
                                Panel(from, lda, bufBase + (long)(p - p0) * Kc * Nr, kc, to + p * Nr, ldc, rows, valid, acc);
                            }
                        }
                    }
                    if (together || b != 0)
                        for (int r = r0; r < r1; r++)
                        {
                            var row = new Span<float>((float*)o + (long)r * n + c0, c1 - c0);
                            var result = together ? new ReadOnlySpan<float>(results + (long)(r - r0) * width, c1 - c0) : row;
                            // Here and not in a second pass over all results, which are far more than the caches hold.
                            if (b != 0) System.Numerics.Tensors.TensorPrimitives.Add(result, new ReadOnlySpan<float>((float*)b + c0, c1 - c0), row);
                            else result.CopyTo(row);
                        }
                }
            },
            rented => System.Buffers.ArrayPool<float>.Shared.Return(rented));
    }

    // ── Q8_0 in panels ──────────────────────────────────────────────────────

    private const int Q8Columns = 32, Q8BlockBytes = 34;

    /// <summary>A piece of a Q8_0 panel: the 16 rows' scales for 32 inputs, as floats, then 16 values for each of these inputs.</summary>
    private const int Q8PieceBytes = Nr * sizeof(float) + Q8Columns * Nr;

    /// <summary>
    /// Q8_0 weights, [n, k] in rows, laid out for <see cref="GemmQ8"/>: the panels of <see cref="PackWeights"/>, still in 8 bits, in 1.125 bytes a value instead of 4. Free with
    /// <see cref="NativeMemory.AlignedFree"/>.
    /// </summary>
    public static byte* PackQ8(byte* blocks, int n, int k)
    {
        if (k % Q8Columns != 0) throw new ArgumentException($"Q8_0 rows are whole blocks of {Q8Columns}, not {k}.", nameof(k));
        int panels = (n + Nr - 1) / Nr, pieces = k / Q8Columns;
        var packed = (byte*)NativeMemory.AlignedAlloc((nuint)((long)panels * pieces * Q8PieceBytes), 64);
        Parallel.For(0, panels, p =>
        {
            byte* to = packed + (long)p * pieces * Q8PieceBytes;
            new Span<byte>(to, pieces * Q8PieceBytes).Clear();
            for (int row = p * Nr; row < Math.Min(n, (p + 1) * Nr); row++)
                for (int piece = 0; piece < pieces; piece++)
                {
                    byte* from = blocks + ((long)row * pieces + piece) * Q8BlockBytes, at = to + piece * Q8PieceBytes;
                    ((float*)at)[row % Nr] = HalfConv.ToFloat(*(ushort*)from);
                    for (int c = 0; c < Q8Columns; c++) at[Nr * sizeof(float) + c * Nr + row % Nr] = from[2 + c];
                }
        });
        return packed;
    }

    /// <summary>
    /// <see cref="Gemm"/> with the weights of <see cref="PackQ8"/>, bit for bit what the same weights give as floats. Each piece of a panel becomes floats in the L1 cache and then meets all rows, and
    /// a panel is read from its start to its end. For some tens of rows, where reading float weights from memory takes longer than multiplying with them.
    /// </summary>
    public static void GemmQ8(float* output, float* input, byte* packed, float* bias, int m, int n, int k)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("PackedSgemmF32 requires AVX2 and FMA.");
        if (m <= 0 || n <= 0) return;
        int panels = (n + Nr - 1) / Nr, each = Math.Clamp(panels / (2 * SimdKernels.CpuThreads), 1, NcPanels);
        long panelBytes = (long)(k / Q8Columns) * Q8PieceBytes;
        nint o = (nint)output, x = (nint)input, w = (nint)packed, b = (nint)bias;
        SimdKernels.TakeTurns((panels + each - 1) / each,
            static () => System.Buffers.ArrayPool<float>.Shared.Rent(Kc * Nr + Nr),
            (task, rented) =>
            {
                fixed (float* start = rented)
                {
                    float* floats = (float*)(((nint)start + 63) & ~63);
                    for (int p = task * each; p < Math.Min(panels, (task + 1) * each); p++)
                    {
                        int c0 = p * Nr, valid = Math.Min(Nr, n - c0);
                        byte* panel = (byte*)w + p * panelBytes;
                        for (int k0 = 0; k0 < k; k0 += Kc)
                        {
                            int kc = Math.Min(Kc, k - k0);
                            panel = UnpackQ8(panel, floats, kc);
                            Panel((float*)x + k0, k, floats, kc, (float*)o + c0, n, m, valid, k0 > 0);
                        }
                        if (b == 0) continue;
                        var shift = new ReadOnlySpan<float>((float*)b + c0, valid);
                        for (int r = 0; r < m; r++)
                        {
                            var row = new Span<float>((float*)o + (long)r * n + c0, valid);
                            System.Numerics.Tensors.TensorPrimitives.Add(row, shift, row);
                        }
                    }
                }
            },
            static rented => System.Buffers.ArrayPool<float>.Shared.Return(rented));
    }

    /// <summary>The next <paramref name="kc"/> inputs of a panel as floats; returns where the rest begins.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static byte* UnpackQ8(byte* panel, float* to, int kc)
    {
        for (int k = 0; k < kc; k += Q8Columns)
        {
            var low = Avx.LoadVector256((float*)panel);
            var high = Avx.LoadVector256((float*)panel + 8);
            sbyte* values = (sbyte*)panel + Nr * sizeof(float);
            for (int c = 0; c < Q8Columns; c++, values += Nr, to += Nr)
            {
                Avx.StoreAligned(to, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(values)), low));
                Avx.StoreAligned(to + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(values + 8)), high));
            }
            panel += Q8PieceBytes;
        }
        return panel;
    }

    /// <summary>Writes 8 rows of <paramref name="kc"/> floats, <see cref="Kc"/> apart, as columns of a panel <see cref="Nr"/> wide.</summary>
    private static void Interleave8(float* rows, float* panel, int kc)
    {
        int k = 0;
        for (; k + 8 <= kc; k += 8, panel += 8 * Nr)
        {
            float* r = rows + k;
            var a0 = Avx.LoadVector256(r); var a1 = Avx.LoadVector256(r + Kc);
            var a2 = Avx.LoadVector256(r + 2 * Kc); var a3 = Avx.LoadVector256(r + 3 * Kc);
            var a4 = Avx.LoadVector256(r + 4 * Kc); var a5 = Avx.LoadVector256(r + 5 * Kc);
            var a6 = Avx.LoadVector256(r + 6 * Kc); var a7 = Avx.LoadVector256(r + 7 * Kc);
            var t0 = Avx.UnpackLow(a0, a1); var t1 = Avx.UnpackHigh(a0, a1);
            var t2 = Avx.UnpackLow(a2, a3); var t3 = Avx.UnpackHigh(a2, a3);
            var t4 = Avx.UnpackLow(a4, a5); var t5 = Avx.UnpackHigh(a4, a5);
            var t6 = Avx.UnpackLow(a6, a7); var t7 = Avx.UnpackHigh(a6, a7);
            a0 = Avx.Shuffle(t0, t2, 0x44); a1 = Avx.Shuffle(t0, t2, 0xEE);
            a2 = Avx.Shuffle(t1, t3, 0x44); a3 = Avx.Shuffle(t1, t3, 0xEE);
            a4 = Avx.Shuffle(t4, t6, 0x44); a5 = Avx.Shuffle(t4, t6, 0xEE);
            a6 = Avx.Shuffle(t5, t7, 0x44); a7 = Avx.Shuffle(t5, t7, 0xEE);
            Avx.Store(panel, Avx.Permute2x128(a0, a4, 0x20)); Avx.Store(panel + Nr, Avx.Permute2x128(a1, a5, 0x20));
            Avx.Store(panel + 2 * Nr, Avx.Permute2x128(a2, a6, 0x20)); Avx.Store(panel + 3 * Nr, Avx.Permute2x128(a3, a7, 0x20));
            Avx.Store(panel + 4 * Nr, Avx.Permute2x128(a0, a4, 0x31)); Avx.Store(panel + 5 * Nr, Avx.Permute2x128(a1, a5, 0x31));
            Avx.Store(panel + 6 * Nr, Avx.Permute2x128(a2, a6, 0x31)); Avx.Store(panel + 7 * Nr, Avx.Permute2x128(a3, a7, 0x31));
        }
        for (; k < kc; k++, panel += Nr)
            for (int j = 0; j < 8; j++) panel[j] = rows[j * Kc + k];
    }

    /// <summary>All rows of one panel: six at a time, then what is left in one go, which takes hardly longer than a single row. The bits are those of row by row.</summary>
    /// <param name="valid">Columns of the panel that exist. Fewer than <see cref="Nr"/> go through a buffer, so that nothing is written beside them.</param>
    private static void Panel(float* a, int lda, float* bp, int kc, float* c, int ldc, int rows, int valid, bool accumulate)
    {
        if (valid == Nr)
        {
            for (; rows >= Mr; rows -= Mr, a += (long)Mr * lda, c += (long)Mr * ldc) Kernel<Six>(a, lda, bp, kc, c, ldc, accumulate);
            KernelFor(rows, a, lda, bp, kc, c, ldc, accumulate);
            return;
        }
        float* tmp = stackalloc float[Mr * Nr];
        for (; rows > 0; rows -= Mr, a += (long)Mr * lda, c += (long)Mr * ldc)
        {
            int now = Math.Min(Mr, rows);
            if (accumulate)
                for (int r = 0; r < now; r++) new ReadOnlySpan<float>(c + (long)r * ldc, valid).CopyTo(new Span<float>(tmp + r * Nr, valid));
            KernelFor(now, a, lda, bp, kc, tmp, Nr, accumulate);
            for (int r = 0; r < now; r++) new ReadOnlySpan<float>(tmp + r * Nr, valid).CopyTo(new Span<float>(c + (long)r * ldc, valid));
        }
    }

    private static void KernelFor(int rows, float* a, int lda, float* bp, int kc, float* c, int ldc, bool accumulate)
    {
        switch (rows)
        {
            case 1: Kernel<One>(a, lda, bp, kc, c, ldc, accumulate); break;
            case 2: Kernel<Two>(a, lda, bp, kc, c, ldc, accumulate); break;
            case 3: Kernel<Three>(a, lda, bp, kc, c, ldc, accumulate); break;
            case 4: Kernel<Four>(a, lda, bp, kc, c, ldc, accumulate); break;
            case 5: Kernel<Five>(a, lda, bp, kc, c, ldc, accumulate); break;
            case 6: Kernel<Six>(a, lda, bp, kc, c, ldc, accumulate); break;
        }
    }

    /// <summary>A number of rows the compiler knows: it makes one kernel for each, without the rows that are not there.</summary>
    private interface IRows { static abstract int Count { get; } }
    private readonly struct One : IRows { public static int Count => 1; }
    private readonly struct Two : IRows { public static int Count => 2; }
    private readonly struct Three : IRows { public static int Count => 3; }
    private readonly struct Four : IRows { public static int Count => 4; }
    private readonly struct Five : IRows { public static int Count => 5; }
    private readonly struct Six : IRows { public static int Count => 6; }

    /// <remarks>Optimised at once: the first thousands of calls ran several times slower while the runtime was still warming it up.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel<TRows>(float* a, int lda, float* bp, int kc, float* c, int ldc, bool accumulate) where TRows : struct, IRows
    {
        float* a0 = a + 0 * (long)lda, c0 = c + 0 * (long)ldc;
        float* a1 = a + 1 * (long)lda, c1 = c + 1 * (long)ldc;
        float* a2 = a + 2 * (long)lda, c2 = c + 2 * (long)ldc;
        float* a3 = a + 3 * (long)lda, c3 = c + 3 * (long)ldc;
        float* a4 = a + 4 * (long)lda, c4 = c + 4 * (long)ldc;
        float* a5 = a + 5 * (long)lda, c5 = c + 5 * (long)ldc;
        Vector256<float> x00, x01, x10, x11, x20, x21, x30, x31, x40, x41, x50, x51;
        x00 = x01 = x10 = x11 = x20 = x21 = x30 = x31 = x40 = x41 = x50 = x51 = Vector256<float>.Zero;
        if (accumulate)
        {
            x00 = Avx.LoadVector256(c0); x01 = Avx.LoadVector256(c0 + 8);
            if (TRows.Count > 1) { x10 = Avx.LoadVector256(c1); x11 = Avx.LoadVector256(c1 + 8); }
            if (TRows.Count > 2) { x20 = Avx.LoadVector256(c2); x21 = Avx.LoadVector256(c2 + 8); }
            if (TRows.Count > 3) { x30 = Avx.LoadVector256(c3); x31 = Avx.LoadVector256(c3 + 8); }
            if (TRows.Count > 4) { x40 = Avx.LoadVector256(c4); x41 = Avx.LoadVector256(c4 + 8); }
            if (TRows.Count > 5) { x50 = Avx.LoadVector256(c5); x51 = Avx.LoadVector256(c5 + 8); }
        }

        float* bk = bp;
        for (int kk = 0; kk < kc; kk++, bk += Nr)
        {
            var b0 = Avx.LoadAlignedVector256(bk);
            var b1 = Avx.LoadAlignedVector256(bk + 8);
            var q = Avx.BroadcastScalarToVector256(a0 + kk);
            x00 = Fma.MultiplyAdd(q, b0, x00); x01 = Fma.MultiplyAdd(q, b1, x01);
            if (TRows.Count > 1)
            {
                q = Avx.BroadcastScalarToVector256(a1 + kk);
                x10 = Fma.MultiplyAdd(q, b0, x10); x11 = Fma.MultiplyAdd(q, b1, x11);
            }
            if (TRows.Count > 2)
            {
                q = Avx.BroadcastScalarToVector256(a2 + kk);
                x20 = Fma.MultiplyAdd(q, b0, x20); x21 = Fma.MultiplyAdd(q, b1, x21);
            }
            if (TRows.Count > 3)
            {
                q = Avx.BroadcastScalarToVector256(a3 + kk);
                x30 = Fma.MultiplyAdd(q, b0, x30); x31 = Fma.MultiplyAdd(q, b1, x31);
            }
            if (TRows.Count > 4)
            {
                q = Avx.BroadcastScalarToVector256(a4 + kk);
                x40 = Fma.MultiplyAdd(q, b0, x40); x41 = Fma.MultiplyAdd(q, b1, x41);
            }
            if (TRows.Count > 5)
            {
                q = Avx.BroadcastScalarToVector256(a5 + kk);
                x50 = Fma.MultiplyAdd(q, b0, x50); x51 = Fma.MultiplyAdd(q, b1, x51);
            }
        }

        Avx.Store(c0, x00); Avx.Store(c0 + 8, x01);
        if (TRows.Count > 1) { Avx.Store(c1, x10); Avx.Store(c1 + 8, x11); }
        if (TRows.Count > 2) { Avx.Store(c2, x20); Avx.Store(c2 + 8, x21); }
        if (TRows.Count > 3) { Avx.Store(c3, x30); Avx.Store(c3 + 8, x31); }
        if (TRows.Count > 4) { Avx.Store(c4, x40); Avx.Store(c4 + 8, x41); }
        if (TRows.Count > 5) { Avx.Store(c5, x50); Avx.Store(c5 + 8, x51); }
    }
}
