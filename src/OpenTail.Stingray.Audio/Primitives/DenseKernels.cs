using System.Runtime.Intrinsics;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared per-timestep dense math kernels used by every Transformer/Conformer-family pipeline
/// in this codebase (Chatterbox's S3Gen Conformer encoder, Parakeet's FastConformer encoder,
/// and any future rel-pos-attention port): SIMD Linear/LinearNoBias, LayerNorm, softmax, and
/// SiLU/Swish activation. Extracted after Parakeet's `ParakeetConformerEncoder.cs` and
/// Chatterbox's `ChatterboxFlowEncoder.cs` were found to each hand-roll near-identical private
/// copies of these five functions -- keep this the single source of truth going forward instead
/// of a third copy appearing in the next Conformer-style port.
/// </summary>
public static class DenseKernels
{
    /// <summary>y = W@x + b (bias optional). weight is row-major [outDim, inDim] (torch nn.Linear convention).</summary>
    public static unsafe float[] Linear(float[] input, float[] weight, float[]? bias, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (float* wp = weight, xp = input, yp = output)
        {
            SimdKernels.MatVecF32(yp, wp, xp, outDim, inDim);
        }
        if (bias != null)
            TensorPrimitives.Add((ReadOnlySpan<float>)output, bias, output);
        return output;
    }

    /// <summary>y = W@x, no bias.</summary>
    public static unsafe float[] LinearNoBias(float[] input, float[] weight, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (float* wp = weight, xp = input, yp = output)
        {
            SimdKernels.MatVecF32(yp, wp, xp, outDim, inDim);
        }
        return output;
    }

    /// <summary>
    /// Batched Y[m, outDim] = X[m, inDim] @ W^T (no bias), weight row-major [outDim, inDim]. Use this
    /// instead of calling <see cref="LinearNoBias(float[], float[], int, int)"/> once per token:
    /// a per-token mat-vec re-streams the whole weight for every row, while this packs W once
    /// (cached per weight array, 64-byte-aligned native memory freed with the array) and runs the
    /// blocked <see cref="PackedSgemmF32"/> GEMM. Results match the mat-vec to FP32 rounding.
    /// </summary>
    // Not inlined. Under tiered PGO and on-stack replacement the JIT inlined this method's pinned regions into callers, and a GC
    // during the parallel mat-vec then gave wrong or NaN results (BarkReferenceGoldenTests, 2026-12-19). Keep this attribute.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    public static unsafe void LinearBatchedNoBias(ReadOnlySpan<float> input, float[] weight, Span<float> output, int m, int inDim, int outDim)
    {
        if (m <= 0) return;
        if (input.Length < m * inDim || output.Length < m * outDim)
            throw new ArgumentException("LinearBatchedNoBias: input/output span too small.");
        fixed (float* xp = input, yp = output)
        {
            if (!PackedSgemmF32.IsSupported || m < 2)
            {
                fixed (float* wp = weight)
                    for (int r = 0; r < m; r++)
                        SimdKernels.MatVecF32(yp + (long)r * outDim, wp, xp + (long)r * inDim, outDim, inDim);
                return;
            }
        }
        int rows = outDim, cols = inDim;
        var packed = s_packedWeights.GetValue(weight, w => new PackedLinearF32(w, null, rows, cols));
        if (packed.OutDim != outDim || packed.InDim != inDim)
            throw new ArgumentException($"LinearBatchedNoBias: weight packed as [{packed.OutDim}x{packed.InDim}], called as [{outDim}x{inDim}].");
        packed.Forward(input, output, m);
        // The packed copy is native memory that its finalizer frees, and the cache entry lives only as long as the weight array.
        // A temporary weight (for example Bark's per-head keys) could be collected while the parallel GEMM still reads the packed
        // buffer, which crashes with an access violation. Keeping the weight and the packed object alive until here prevents it.
        GC.KeepAlive(weight);
        GC.KeepAlive(packed);
    }

    /// <summary>Row-array convenience over <see cref="LinearBatchedNoBias"/>: y[r] = W@x[r] + b for all
    /// rows in one batched GEMM (weight row-major [outDim, inDim]), for callers that hold per-frame
    /// row arrays and previously ran one <see cref="Linear"/> per row.</summary>
    public static float[][] LinearBatchedRows(float[][] rows, float[] weight, float[]? bias, int inDim, int outDim)
    {
        int m = rows.Length;
        var x = new float[m * inDim];
        for (int r = 0; r < m; r++) rows[r].AsSpan(0, inDim).CopyTo(x.AsSpan(r * inDim, inDim));
        return LinearBatchedRows(x, m, weight, bias, inDim, outDim);
    }

    /// <summary>As the jagged one, for <paramref name="m"/> rows that lie one after the other.</summary>
    public static float[][] LinearBatchedRows(float[] x, int m, float[] weight, float[]? bias, int inDim, int outDim)
    {
        var y = new float[m * outDim];
        LinearBatchedNoBias(x, weight, y, m, inDim, outDim);
        var output = new float[m][];
        Parallel.For(0, m, r =>
        {
            var row = y.AsSpan(r * outDim, outDim).ToArray();
            if (bias != null) TensorPrimitives.Add((ReadOnlySpan<float>)row, bias, row);
            output[r] = row;
        });
        return output;
    }

    /// <summary>LayerNorm of every row, into new rows.</summary>
    public static float[][] LayerNormRows(float[][] rows, float[] weight, float[] bias, float eps = 1e-5f)
    {
        var output = new float[rows.Length][];
        Parallel.For(0, rows.Length, r => output[r] = LayerNorm(rows[r], weight, bias, eps));
        return output;
    }

    /// <summary>Full multi-head attention over rows of heads * headDim values (<see cref="PackedAttention"/>), before the output projection.</summary>
    public static float[][] AttentionRows(float[][] q, float[][] k, float[][] v, int heads)
    {
        int t = q.Length, keys = k.Length, dim = q[0].Length;
        var output = new float[t * dim];
        PackedAttention.Run(Flat(q), Flat(k), Flat(v), output, t, keys, heads, dim / heads);
        var rows = new float[t][];
        for (int r = 0; r < t; r++) rows[r] = output.AsSpan(r * dim, dim).ToArray();
        return rows;

        float[] Flat(float[][] source)
        {
            var flat = new float[source.Length * dim];
            for (int r = 0; r < source.Length; r++) source[r].AsSpan(0, dim).CopyTo(flat.AsSpan(r * dim));
            return flat;
        }
    }

    /// <summary>The transformer feed-forward step on rows: x + second(relu(first(normed))).</summary>
    public static float[][] ReluFeedForwardRows(float[][] x, float[][] normed, float[] weight1, float[] bias1, float[] weight2, float[] bias2)
    {
        int dim = x[0].Length, wide = bias1.Length;
        var h = LinearBatchedRows(normed, weight1, bias1, dim, wide);
        foreach (var row in h) TensorPrimitives.Max(row, 0f, row);
        var output = LinearBatchedRows(h, weight2, bias2, wide, dim);
        for (int r = 0; r < output.Length; r++) TensorPrimitives.Add(output[r], x[r], output[r]);
        return output;
    }

    // Packed panel copy of each weight array (shape fixed by its first use), freed with the array.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<float[], PackedLinearF32> s_packedWeights = new();

    /// <summary>y = W@x, no bias (span input).</summary>
    public static unsafe float[] LinearNoBias(ReadOnlySpan<float> input, float[] weight, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (float* wp = weight, xp = input, yp = output)
        {
            SimdKernels.MatVecF32(yp, wp, xp, outDim, inDim);
        }
        return output;
    }

    public static unsafe float[] LayerNorm(float[] x, float[] weight, float[] bias, float eps = 1e-5f)
    {
        var output = new float[x.Length];
        fixed (float* op = output, xp = x, wp = weight, bp = bias)
        {
            SimdKernels.LayerNorm(op, xp, wp, bp, x.Length, eps);
        }
        return output;
    }

    /// <summary>In-place SiLU/Swish: x *= sigmoid(x).</summary>
    public static void SiluInPlace(Span<float> x) => SimdKernels.SiluInPlace(x);

    /// <summary>ELU: a value from zero up stays (the exponential of vectors is not exactly 1 at 0), and x below it becomes e^x - 1. A long array is shared out between the threads.</summary>
    public static void EluInPlace(float[] x)
    {
        const int Block = 1 << 15;
        if (x.Length <= Block) EluInPlace(x.AsSpan());
        else Parallel.For(0, (x.Length + Block - 1) / Block, b => EluInPlace(x.AsSpan(b * Block, Math.Min(Block, x.Length - b * Block))));
    }

    /// <inheritdoc cref="EluInPlace(float[])"/>
    public static void EluInPlace(Span<float> x)
    {
        int i = 0;
        for (; i <= x.Length - Vector256<float>.Count; i += Vector256<float>.Count)
        {
            Vector256<float> v = Vector256.Create<float>(x[i..]);
            Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(v, Vector256<float>.Zero), v, Vector256.Exp(v) - Vector256<float>.One).CopyTo(x[i..]);
        }
        for (; i < x.Length; i++)
            if (!(x[i] >= 0f)) x[i] = MathF.Exp(x[i]) - 1f;
    }

    /// <summary>In-place softmax on Span, float-accumulated. Explicit max-subtraction, not
    /// <c>TensorPrimitives.SoftMax(x, x)</c> -- confirmed root cause (2026-09-05) of Chatterbox's
    /// S3Gen CFM decoder producing NaN mid-stack (reproducible, always in the real/non-zero
    /// conditioning branch, always around mid-stage 7-9's transformer blocks): bisected by
    /// swapping this exact call back to the explicit stable formula with everything else held
    /// fixed, which eliminated the NaN. Do not swap back to <c>TensorPrimitives.SoftMax</c> here
    /// without re-verifying against a real Chatterbox generation, not just a golden/unit test.</summary>
    public static void SoftmaxInPlace(Span<float> scores)
    {
        if (scores.IsEmpty) return;
        TensorPrimitives.Subtract(scores, TensorPrimitives.Max(scores), scores);
        TensorPrimitives.Exp(scores, scores);
        TensorPrimitives.Multiply(scores, 1f / TensorPrimitives.Sum(scores), scores);
    }

    /// <summary>In-place softmax, float-accumulated (no double promotion -- matches the numerical path every other softmax in this codebase uses).</summary>
    public static void SoftmaxInPlace(float[] scores) => SoftmaxInPlace(scores.AsSpan());
}
