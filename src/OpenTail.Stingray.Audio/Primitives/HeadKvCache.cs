using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// The keys and values of one attention layer that generates one position at a time. Each head's rows are next to each other in
/// memory, so a step reads them straight through; stored per position, every head would skip over all the others' values.
/// </summary>
/// <param name="heads">Key-value heads.</param>
/// <param name="headDim">Values per head.</param>
/// <param name="capacity">Positions to make room for at first; the cache grows when they are used up.</param>
/// <param name="queryHeads">More query heads than key-value heads means that each key-value head serves the same number of neighbouring query heads.</param>
/// <param name="scale">Multiplies the scores; left out, it is 1 / sqrt(headDim).</param>
/// <param name="window">Keeps the last so many positions only: a new one takes the place of the oldest. 0 keeps all. The order of the rows means nothing to the attention.</param>
public sealed class HeadKvCache(int heads, int headDim, int capacity = 256, int queryHeads = 0, float? scale = null, int window = 0)
{
    /// <summary>Below this many values per step, sharing the heads between threads costs more than it saves.</summary>
    private const int ParallelFrom = 1 << 16;

    private readonly int _queryHeads = queryHeads == 0 ? heads : queryHeads;
    private readonly float _scale = scale ?? 1f / MathF.Sqrt(headDim);
    private readonly float[][] _keys = NewRows(heads, headDim, capacity);
    private readonly float[][] _values = NewRows(heads, headDim, capacity);

    private int _oldest; // with a full window: the row that the next position takes

    /// <summary>Positions stored.</summary>
    public int Count { get; private set; }

    /// <summary>One head's stored keys, [Count, headDim].</summary>
    public ReadOnlySpan<float> Keys(int head) => _keys[head].AsSpan(0, Count * headDim);

    /// <summary>One head's stored values, [Count, headDim].</summary>
    public ReadOnlySpan<float> Values(int head) => _values[head].AsSpan(0, Count * headDim);

    private static float[][] NewRows(int heads, int headDim, int capacity)
    {
        var rows = new float[heads][];
        for (int h = 0; h < heads; h++) rows[h] = new float[capacity * headDim];
        return rows;
    }

    /// <summary>Forgets every position from <paramref name="count"/> on.</summary>
    public void Truncate(int count)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, Count);
        if (window > 0 && Count == window) throw new InvalidOperationException("A full window has lost the order of its positions.");
        Count = count;
    }

    /// <summary>Adds the keys and values of the next position, each [heads * headDim].</summary>
    public void Append(ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        bool full = window > 0 && Count == window;
        int at = (full ? _oldest : Count) * headDim;
        for (int h = 0; h < heads; h++)
        {
            if (at == _keys[h].Length)
            {
                Array.Resize(ref _keys[h], Math.Max(2 * at, headDim));
                Array.Resize(ref _values[h], Math.Max(2 * at, headDim));
            }
            key.Slice(h * headDim, headDim).CopyTo(_keys[h].AsSpan(at));
            value.Slice(h * headDim, headDim).CopyTo(_values[h].AsSpan(at));
        }
        if (full) _oldest = (_oldest + 1) % window;
        else Count++;
    }

    /// <summary>
    /// One query, the first [query heads * headDim] values of <paramref name="query"/>, against every stored position:
    /// softmax(scale q K^T) V for each head.
    /// </summary>
    public float[] Attend(float[] query)
    {
        var output = new float[_queryHeads * headDim];
        Attend(query, output, 0);
        return output;
    }

    /// <summary>As <see cref="Attend(float[])"/>, for the query that starts at <paramref name="offset"/>; the result goes to the same place in <paramref name="output"/>.</summary>
    public void Attend(float[] query, float[] output, int offset)
    {
        if ((long)Count * _queryHeads * headDim >= ParallelFrom) Parallel.For(0, _queryHeads, h => Head(query, output, offset, h));
        else
            for (int h = 0; h < _queryHeads; h++) Head(query, output, offset, h);
    }

    private void Head(float[] query, float[] output, int offset, int head)
    {
        int n = Count, shared = head * heads / _queryHeads;
        var q = query.AsSpan(offset + head * headDim, headDim);
        var o = output.AsSpan(offset + head * headDim, headDim);
        o.Clear();
        var keys = Keys(shared);
        var values = Values(shared);
        Span<float> scores = n <= 4096 ? stackalloc float[n] : new float[n];
        for (int j = 0; j < n; j++) scores[j] = TensorPrimitives.Dot(q, keys.Slice(j * headDim, headDim));
        TensorPrimitives.Multiply(scores, _scale, scores);
        DenseKernels.SoftmaxInPlace(scores);
        for (int j = 0; j < n; j++) TensorPrimitives.MultiplyAdd(values.Slice(j * headDim, headDim), scores[j], o, o);
    }
}
