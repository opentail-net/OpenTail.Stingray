namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// A ConvNeXt layer over rows [t, dim]: each channel is filtered over a few neighbouring rows, then norm and a wide layer with GELU, scaled for each channel and added to the input. Used by the
/// decoder of ZONOS3 Mini and by all networks of Supertonic 3.
/// </summary>
internal sealed class ConvNextBlock
{
    /// <summary>The weights. <paramref name="Taps"/> is [dim, kernel], as files have it; <paramref name="Scale"/> is null for a layer without one.</summary>
    internal sealed record Weights(float[] Taps, float[] Bias, float[] Norm, float[] NormBias, float[] WideBias, float[] OutputBias, float[]? Scale);

    private const float Eps = 1e-6f;

    private readonly Weights _w;
    private readonly float[] _tapRows, _outputBias;
    private readonly Action<float[], float[], int> _up, _down;
    private readonly int _dim, _kernel, _dilation, _before;
    private readonly bool _repeatEdge;

    /// <param name="up">Rows of dim values times the wide matrix, without its bias: input, output, number of rows.</param>
    /// <param name="down">The same, back to dim values.</param>
    /// <param name="looksAhead">The filter's middle meets the row itself; otherwise its last tap does, and it sees only earlier rows.</param>
    /// <param name="repeatEdge">Beyond the ends stand copies of the first and the last row; otherwise zeros.</param>
    public ConvNextBlock(Weights weights, Action<float[], float[], int> up, Action<float[], float[], int> down, int dilation = 1, bool looksAhead = false, bool repeatEdge = false)
    {
        (_w, _up, _down, _dilation, _repeatEdge, _dim) = (weights, up, down, dilation, repeatEdge, weights.Bias.Length);
        _kernel = weights.Taps.Length / _dim;
        _before = looksAhead ? _kernel / 2 : _kernel - 1;
        _tapRows = new float[weights.Taps.Length];
        for (int i = 0; i < _tapRows.Length; i++) _tapRows[i % _kernel * _dim + i / _kernel] = weights.Taps[i];
        _outputBias = [.. weights.OutputBias];
        if (weights.Scale is { } scale) TensorPrimitives.Multiply(_outputBias, scale, _outputBias);
    }

    /// <summary>Changes <paramref name="x"/> in place. It may hold several <paramref name="sequences"/> of the same length, one after the other, which do not see each other.</summary>
    /// <param name="filtered">Room for as many values as <paramref name="x"/>, as <paramref name="result"/>.</param>
    /// <param name="wide">Room for the wide rows.</param>
    public void Apply(float[] x, int rows, float[] filtered, float[] wide, float[] result, int sequences = 1)
    {
        int dim = _dim, length = rows / sequences;
        SimdKernels.ParallelForCapped(0, rows, r =>
        {
            var row = filtered.AsSpan(r * dim, dim);
            _w.Bias.CopyTo(row);
            int first = r / length * length, at = r - first;
            for (int tap = 0; tap < _kernel; tap++)
            {
                int from = at + (tap - _before) * _dilation;
                if ((uint)from >= (uint)length)
                {
                    if (!_repeatEdge) continue;
                    from = Math.Clamp(from, 0, length - 1);
                }
                TensorPrimitives.MultiplyAdd(x.AsSpan((first + from) * dim, dim), _tapRows.AsSpan(tap * dim, dim), row, row);
            }
        });
        RowKernels.LayerNormRows(filtered, filtered, rows, dim, _w.Norm, _w.NormBias, Eps);
        _up(filtered, wide, rows);
        int width = _w.WideBias.Length;
        SimdKernels.ParallelForCapped(0, rows, r =>
        {
            var row = wide.AsSpan(r * width, width);
            TensorPrimitives.Add(row, _w.WideBias, row);
            ErfGelu.InPlace(row);
        });
        _down(wide, result, rows);
        SimdKernels.ParallelForCapped(0, rows, r =>
        {
            Span<float> row = x.AsSpan(r * dim, dim), change = result.AsSpan(r * dim, dim);
            if (_w.Scale is { } scale) TensorPrimitives.MultiplyAdd(change, scale, row, row);
            else TensorPrimitives.Add(row, change, row);
            TensorPrimitives.Add(row, _outputBias, row);
        });
    }
}
