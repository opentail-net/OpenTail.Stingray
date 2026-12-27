using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Multi-head attention over float arrays, over all keys or a range of them per query. Each head is two packed matrix products over a block of queries:
/// scores = Q K^T, softmax per row, output = scores V. One dot product per query-key pair instead walks the keys' rows of all heads for
/// every query, which no cache holds.
/// </summary>
public static unsafe class PackedAttention
{
    /// <summary>Queries per work item: 96 rows of 4096 scores are 1.5 MB, so the threads' blocks fit the shared cache together.</summary>
    private const int QueryBlock = 96;

    /// <summary>
    /// Up to this many queries for each key-value head read the keys and values where they are. Packing them takes as long as several queries do, and a model that writes
    /// word by word would pack all it has read again for every word. One query over 512 or 2048 keys takes 0.2 to 0.4 of the time that way, 4 take 0.3 to 0.7, and with 8 to 16
    /// packing begins to win (Ryzen 5700G, 2026-12-27). Settable for tests and A/B runs.
    /// </summary>
    internal static int FewQueries { get; set; } = 4;

    /// <summary>
    /// <paramref name="q"/> and <paramref name="output"/> are [qSeq, heads * headDim], <paramref name="k"/> and <paramref name="v"/>
    /// [kvSeq, kvHeads * headDim]. Fewer key-value heads than heads means that each serves the same number of neighbouring heads.
    /// <paramref name="scale"/> multiplies the scores; left out, it is 1 / sqrt(headDim).
    /// <paramref name="range"/> gives the keys a query sees (from, to exclusive; at least one); left out, it sees all.
    /// <paramref name="edit"/> changes the scaled scores before the softmax, for a position bias or a soft cap.
    /// <paramref name="stride"/> is the distance in floats between the rows of q, k and v, for a caller that has them side by side in one buffer; the output
    /// has none.
    /// <paramref name="addValues"/> sees each query's weights after the softmax and may add to its result, for values that depend on the distance.
    /// </summary>
    public static void Run(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> output,
        int qSeq, int kvSeq, int heads, int headDim, int kvHeads = 0, float? scale = null, ParallelOptions? parallel = null,
        Func<int, (int From, int To)>? range = null, AttentionScoreEdit? edit = null, AttentionValueEdit? addValues = null, int stride = 0)
    {
        if (kvHeads == 0) kvHeads = heads;
        if (heads % kvHeads != 0) throw new ArgumentException($"{heads} heads cannot share {kvHeads} key-value heads evenly.", nameof(kvHeads));
        int qStride = stride == 0 ? heads * headDim : stride, kvStride = stride == 0 ? kvHeads * headDim : stride;
        if (stride != 0 && stride < heads * headDim) throw new ArgumentException("PackedAttention: the stride is shorter than a row.", nameof(stride));
        long results = (long)qSeq * heads * headDim, queries = (qSeq - 1L) * qStride + heads * headDim, keys = (kvSeq - 1L) * kvStride + kvHeads * headDim;
        if (output.Length < results || (qSeq > 0 && q.Length < queries) || (kvSeq > 0 && (k.Length < keys || v.Length < keys)))
            throw new ArgumentException("PackedAttention: a span is shorter than its shape.");
        if (qSeq <= 0 || kvSeq <= 0) { output[..(int)results].Clear(); return; }
        float factor = scale ?? 1f / MathF.Sqrt(headDim);
        fixed (float* pQ = q, pK = k, pV = v, pO = output)
        {
            if (PackedSgemmF32.IsSupported && (long)qSeq * (heads / kvHeads) > FewQueries) Packed(pQ, pK, pV, pO, qSeq, kvSeq, heads, headDim, kvHeads, qStride, kvStride, factor, parallel, range, edit, addValues);
            else Plain(pQ, pK, pV, pO, qSeq, kvSeq, heads, headDim, kvHeads, qStride, kvStride, factor, parallel, range, edit, addValues);
        }
    }

    private static void Packed(float* q, float* k, float* v, float* o, int qSeq, int kvSeq, int heads, int headDim, int kvHeads, int qStride, int kvStride, float scale,
        ParallelOptions? parallel, Func<int, (int From, int To)>? range, AttentionScoreEdit? edit, AttentionValueEdit? addValues)
    {
        const int nr = PackedSgemmF32.Nr;
        // Both products get whole panels: the keys are padded to kp tokens and the head to dp values, with zeros.
        int kp = (kvSeq + nr - 1) / nr * nr, dp = (headDim + nr - 1) / nr * nr;
        int dim = heads * headDim, share = heads / kvHeads;
        long keyFloats = (long)kp * headDim, valueFloats = (long)dp * kp;
        float* packed = (float*)NativeMemory.AlignedAlloc((nuint)((keyFloats + valueFloats) * kvHeads * sizeof(float)), 64);
        try
        {
            nint pq = (nint)q, pk = (nint)k, pv = (nint)v, po = (nint)o, pp = (nint)packed;
            Each(kvHeads, parallel, h =>
            {
                float* keys = (float*)pp + h * (keyFloats + valueFloats);
                float* values = keys + keyFloats;
                // Key panel p is [headDim][16 tokens].
                for (int t = 0; t < kp; t++)
                {
                    float* panel = keys + (long)(t / nr) * headDim * nr + t % nr;
                    float* src = (float*)pk + (long)t * kvStride + h * headDim;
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
                        new ReadOnlySpan<float>((float*)pv + (long)t * kvStride + h * headDim + p * nr, width).CopyTo(row);
                        row[width..].Clear();
                    }
                }
            });

            int blocks = (qSeq + QueryBlock - 1) / QueryBlock;
            Each(heads * blocks, parallel, task =>
            {
                int h = task / blocks, q0 = task % blocks * QueryBlock, rows = Math.Min(QueryBlock, qSeq - q0);
                float* keys = (float*)pp + h / share * (keyFloats + valueFloats);
                // The block's queries together see the keys from lo, over width of them: whole panels.
                int lo = 0, width = kp;
                if (range is not null)
                {
                    int hi = 0;
                    lo = kvSeq;
                    for (int r = 0; r < rows; r++)
                    {
                        (int from, int to) = range(q0 + r);
                        (lo, hi) = (Math.Min(lo, from), Math.Max(hi, to));
                    }
                    lo = lo / nr * nr;
                    width = (hi - lo + nr - 1) / nr * nr;
                }
                float[] query = ArrayPool<float>.Shared.Rent(rows * headDim), scores = ArrayPool<float>.Shared.Rent(rows * width),
                    result = ArrayPool<float>.Shared.Rent(rows * dp);
                fixed (float* pIn = query, pS = scores, pR = result)
                {
                    for (int r = 0; r < rows; r++)
                        new ReadOnlySpan<float>((float*)pq + (long)(q0 + r) * qStride + h * headDim, headDim).CopyTo(query.AsSpan(r * headDim));
                    PackedSgemmF32.GemmSerial(pS, pIn, keys + (long)lo * headDim, null, rows, width, headDim);
                    for (int r = 0; r < rows; r++)
                    {
                        var all = new Span<float>(pS + (long)r * width, width);
                        (int from, int to) = range?.Invoke(q0 + r) ?? (0, kvSeq);
                        var s = all[(from - lo)..(to - lo)];
                        TensorPrimitives.Multiply(s, scale, s);
                        edit?.Invoke(h, q0 + r, s);
                        TensorPrimitives.Subtract(s, TensorPrimitives.Max<float>(s), s);
                        ExpKernels.ExpInPlace(s);
                        TensorPrimitives.Multiply(s, 1f / TensorPrimitives.Sum<float>(s), s);
                        all[..(from - lo)].Clear();
                        all[(to - lo)..].Clear();
                    }
                    if (width == kp) PackedSgemmF32.GemmSerial(pR, pS, keys + keyFloats, null, rows, dp, kp);
                    else
                    {
                        // A part of the keys is a part of each value panel, so the panels go one by one.
                        float* part = stackalloc float[QueryBlock * nr];
                        for (int p = 0; p < dp / nr; p++)
                        {
                            PackedSgemmF32.GemmSerial(part, pS, keys + keyFloats + ((long)p * kp + lo) * nr, null, rows, nr, width);
                            for (int r = 0; r < rows; r++)
                                new ReadOnlySpan<float>(part + r * nr, nr).CopyTo(new Span<float>(pR + r * dp + p * nr, nr));
                        }
                    }
                    for (int r = 0; r < rows; r++)
                    {
                        var row = new Span<float>((float*)po + (long)(q0 + r) * dim + h * headDim, headDim);
                        new ReadOnlySpan<float>(pR + r * dp, headDim).CopyTo(row);
                        if (addValues is null) continue;
                        (int from, int to) = range?.Invoke(q0 + r) ?? (0, kvSeq);
                        addValues(h, q0 + r, new ReadOnlySpan<float>(pS + (long)r * width + from - lo, to - from), row);
                    }
                }
                ArrayPool<float>.Shared.Return(query);
                ArrayPool<float>.Shared.Return(scores);
                ArrayPool<float>.Shared.Return(result);
            });
        }
        finally
        {
            NativeMemory.AlignedFree(packed);
        }
    }

    /// <summary>Without options the loop runs on the pool inside <see cref="SimdKernels.ForWriting"/>, like the kernels' loops.</summary>
    private static void Each(int count, ParallelOptions? parallel, Action<int> body)
    {
        if (parallel is null) Parallel.For(0, count, body);
        else Parallel.For(0, count, parallel, body);
    }

    /// <summary>Without packing: for <see cref="FewQueries"/>, and for processors without AVX2 and FMA.</summary>
    private static void Plain(float* q, float* k, float* v, float* o, int qSeq, int kvSeq, int heads, int headDim, int kvHeads, int qStride, int kvStride, float scale,
        ParallelOptions? parallel, Func<int, (int From, int To)>? range, AttentionScoreEdit? edit, AttentionValueEdit? addValues)
    {
        int dim = heads * headDim, share = heads / kvHeads;
        nint pq = (nint)q, pk = (nint)k, pv = (nint)v, po = (nint)o;
        Each(heads, parallel, h =>
        {
            var scores = new float[kvSeq];
            int kvOffset = h / share * headDim;
            for (int i = 0; i < qSeq; i++)
            {
                var query = new ReadOnlySpan<float>((float*)pq + (long)i * qStride + h * headDim, headDim);
                (int from, int to) = range?.Invoke(i) ?? (0, kvSeq);
                for (int j = from; j < to; j++)
                    scores[j] = TensorPrimitives.Dot(query, new ReadOnlySpan<float>((float*)pk + (long)j * kvStride + kvOffset, headDim)) * scale;
                var seen = scores.AsSpan(from..to);
                edit?.Invoke(h, i, seen);
                TensorPrimitives.Subtract(seen, TensorPrimitives.Max<float>(seen), seen);
                TensorPrimitives.Exp(seen, seen);
                TensorPrimitives.Divide(seen, TensorPrimitives.Sum<float>(seen), seen);

                var row = new Span<float>((float*)po + (long)i * dim + h * headDim, headDim);
                row.Clear();
                for (int j = from; j < to; j++)
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>((float*)pv + (long)j * kvStride + kvOffset, headDim), scores[j], row, row);
                addValues?.Invoke(h, i, seen, row);
            }
        });
    }
}

/// <summary>Changes one query's scaled scores in place; <paramref name="scores"/> starts at the first key the query sees.</summary>
public delegate void AttentionScoreEdit(int head, int query, Span<float> scores);

/// <summary>Adds to one query's result; <paramref name="weights"/> are its attention weights, from the first key the query sees.</summary>
public delegate void AttentionValueEdit(int head, int query, ReadOnlySpan<float> weights, Span<float> result);
