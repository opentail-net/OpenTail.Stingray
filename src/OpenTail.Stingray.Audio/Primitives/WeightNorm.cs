namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>PyTorch's <c>weight_norm</c> (dim 0): a layer stored as a length per row and a direction, which are multiplied into plain weights once.</summary>
internal static class WeightNorm
{
    /// <summary>Row i of <paramref name="v"/>, scaled to the length <c>g[i]</c>. A row of zeros stays one.</summary>
    public static float[] Fold(ReadOnlySpan<float> g, ReadOnlySpan<float> v)
    {
        int row = v.Length / g.Length;
        var weight = new float[v.Length];
        for (int i = 0; i < g.Length; i++)
        {
            double squares = 0;
            foreach (float value in v.Slice(i * row, row)) squares += (double)value * value;
            if (squares > 0) TensorPrimitives.Multiply(v.Slice(i * row, row), (float)(g[i] / Math.Sqrt(squares)), weight.AsSpan(i * row, row));
        }
        return weight;
    }
}
