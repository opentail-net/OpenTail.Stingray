using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// Multi-head attention of the picture and video models on the CPU. Each head is two packed matrix products over a block of queries:
/// scores = Q K^T, softmax per row, output = scores V. Until 2026-12-22 every query-key pair was one dot with its own horizontal sum and a
/// scalar exp.
/// </summary>
public static class WanAttention
{
    /// <summary>Queries per work item: 96 rows of 4096 scores are 1.5 MB, so the threads' blocks fit the shared cache together.</summary>
    private const int QueryBlock = 96;

    public static unsafe void TiledMultiHeadAttention(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> output,
        int qSeq, int kvSeq, int numHeads, int headDim)
    {
        int totalQ = qSeq * numHeads * headDim;

        float[] qTrans = ArrayPool<float>.Shared.Rent(totalQ);
        float[] outTrans = ArrayPool<float>.Shared.Rent(totalQ);

        try
        {
            fixed (float* pQ = q, pK = k, pV = v, pOut = output, pQT = qTrans, pOT = outTrans)
            {
                TransposeToHeadContiguous(pQ, pQT, qSeq, numHeads, headDim);
                float scale = 1.0f / MathF.Sqrt(headDim);
                if (PackedSgemmF32.IsSupported)
                    Packed(pQT, pK, pV, pOT, qSeq, kvSeq, numHeads, headDim, scale);
                else
                    Scalar(pQT, pK, pV, pOT, qSeq, kvSeq, numHeads, headDim, scale);
                TransposeFromHeadContiguous(pOT, pOut, qSeq, numHeads, headDim);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qTrans);
            ArrayPool<float>.Shared.Return(outTrans);
        }
    }

    /// <summary>
    /// <paramref name="q"/> and <paramref name="o"/> are [head, seq, headDim]; <paramref name="k"/> and <paramref name="v"/> are still
    /// [seq, head, headDim] and are read straight into the panels of <see cref="PackedSgemmF32"/>.
    /// </summary>
    private static unsafe void Packed(float* q, float* k, float* v, float* o, int qSeq, int kvSeq, int numHeads, int headDim, float scale)
    {
        const int nr = PackedSgemmF32.Nr;
        // Both products get whole panels: the keys are padded to kp tokens and the head to dp values, with zeros.
        int kp = (kvSeq + nr - 1) / nr * nr, dp = (headDim + nr - 1) / nr * nr, dim = numHeads * headDim;
        long keyFloats = (long)kp * headDim, valueFloats = (long)dp * kp;
        float* packed = (float*)NativeMemory.AlignedAlloc((nuint)((keyFloats + valueFloats) * numHeads * sizeof(float)), 64);
        try
        {
            nint pq = (nint)q, pk = (nint)k, pv = (nint)v, po = (nint)o, pp = (nint)packed;
            DiffusionParallel.For(0, numHeads, h =>
            {
                float* keys = (float*)pp + h * (keyFloats + valueFloats);
                float* values = keys + keyFloats;
                // Key panel p is [headDim][16 tokens].
                for (int t = 0; t < kp; t++)
                {
                    float* panel = keys + (long)(t / nr) * headDim * nr + t % nr;
                    float* src = (float*)pk + (long)t * dim + h * headDim;
                    for (int d = 0; d < headDim; d++) panel[d * nr] = t < kvSeq ? src[d] : 0f;
                }
                // Value panel p is [kp tokens][16 of the head's values].
                for (int p = 0; p < dp / nr; p++)
                {
                    int width = Math.Min(nr, headDim - p * nr);
                    for (int t = 0; t < kp; t++)
                    {
                        var row = new Span<float>(values + ((long)p * kp + t) * nr, nr);
                        if (t >= kvSeq) { row.Clear(); continue; }
                        new ReadOnlySpan<float>((float*)pv + (long)t * dim + h * headDim + p * nr, width).CopyTo(row);
                        row[width..].Clear();
                    }
                }
            });

            int blocks = (qSeq + QueryBlock - 1) / QueryBlock;
            DiffusionParallel.For(0, numHeads * blocks, task =>
            {
                int h = task / blocks, q0 = task % blocks * QueryBlock, rows = Math.Min(QueryBlock, qSeq - q0);
                float* keys = (float*)pp + h * (keyFloats + valueFloats);
                float[] scores = ArrayPool<float>.Shared.Rent(rows * kp), result = ArrayPool<float>.Shared.Rent(rows * dp);
                fixed (float* pS = scores, pR = result)
                {
                    PackedSgemmF32.GemmSerial(pS, (float*)pq + ((long)h * qSeq + q0) * headDim, keys, null, rows, kp, headDim);
                    for (int r = 0; r < rows; r++)
                    {
                        var all = new Span<float>(pS + (long)r * kp, kp);
                        var s = all[..kvSeq];
                        TensorPrimitives.Subtract(s, TensorPrimitives.Max<float>(s), s);
                        TensorPrimitives.Multiply(s, scale, s);
                        ExpKernels.ExpInPlace(s);
                        TensorPrimitives.Multiply(s, 1f / TensorPrimitives.Sum<float>(s), s);
                        all[kvSeq..].Clear();
                    }
                    float* dst = (float*)po + ((long)h * qSeq + q0) * headDim;
                    float* values = keys + keyFloats;
                    if (dp == headDim)
                    {
                        PackedSgemmF32.GemmSerial(dst, pS, values, null, rows, dp, kp);
                    }
                    else
                    {
                        PackedSgemmF32.GemmSerial(pR, pS, values, null, rows, dp, kp);
                        for (int r = 0; r < rows; r++)
                            new ReadOnlySpan<float>(pR + r * dp, headDim).CopyTo(new Span<float>(dst + (long)r * headDim, headDim));
                    }
                }
                ArrayPool<float>.Shared.Return(scores);
                ArrayPool<float>.Shared.Return(result);
            });
        }
        finally
        {
            NativeMemory.AlignedFree(packed);
        }
    }

    /// <summary>For processors without AVX2 and FMA.</summary>
    private static unsafe void Scalar(float* q, float* k, float* v, float* o, int qSeq, int kvSeq, int numHeads, int headDim, float scale)
    {
        int dim = numHeads * headDim;
        nint pq = (nint)q, pk = (nint)k, pv = (nint)v, po = (nint)o;
        DiffusionParallel.For(0, numHeads, h =>
        {
            var scores = new float[kvSeq];
            for (int i = 0; i < qSeq; i++)
            {
                var query = new ReadOnlySpan<float>((float*)pq + ((long)h * qSeq + i) * headDim, headDim);
                for (int j = 0; j < kvSeq; j++)
                    scores[j] = TensorPrimitives.Dot(query, new ReadOnlySpan<float>((float*)pk + (long)j * dim + h * headDim, headDim)) * scale;
                TensorPrimitives.Subtract(scores, TensorPrimitives.Max<float>(scores), scores);
                TensorPrimitives.Exp(scores, scores);
                TensorPrimitives.Divide(scores, TensorPrimitives.Sum<float>(scores), scores);

                var row = new Span<float>((float*)po + ((long)h * qSeq + i) * headDim, headDim);
                row.Clear();
                for (int j = 0; j < kvSeq; j++)
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>((float*)pv + (long)j * dim + h * headDim, headDim), scores[j], row, row);
            }
        });
    }

    public static unsafe void TransposeToHeadContiguous(float* src, float* dst, int seq, int heads, int headDim)
    {
        int dim = heads * headDim;
        nint srcAddr = (nint)src;
        nint dstAddr = (nint)dst;
        DiffusionParallel.For(0, heads, h =>
        {
            float* pSrc = (float*)srcAddr;
            float* pDst = (float*)dstAddr;
            for (int t = 0; t < seq; t++)
            {
                float* srcToken = pSrc + (long)t * dim + (long)h * headDim;
                float* dstHead = pDst + ((long)h * seq + t) * headDim;
                for (int d = 0; d < headDim; d++)
                    dstHead[d] = srcToken[d];
            }
        });
    }

    public static unsafe void TransposeFromHeadContiguous(float* src, float* dst, int seq, int heads, int headDim)
    {
        int dim = heads * headDim;
        nint srcAddr = (nint)src;
        nint dstAddr = (nint)dst;
        DiffusionParallel.For(0, heads, h =>
        {
            float* pSrc = (float*)srcAddr;
            float* pDst = (float*)dstAddr;
            for (int t = 0; t < seq; t++)
            {
                float* srcHead = pSrc + ((long)h * seq + t) * headDim;
                float* dstToken = pDst + (long)t * dim + (long)h * headDim;
                for (int d = 0; d < headDim; d++)
                    dstToken[d] = srcHead[d];
            }
        });
    }
}
