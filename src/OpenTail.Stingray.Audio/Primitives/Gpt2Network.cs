using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>One layer of a <see cref="Gpt2Network"/>. A bias that the model does not have stays null.</summary>
public sealed class Gpt2Layer
{
    public required float[] Norm1 { get; init; }
    public float[]? Norm1Bias { get; init; }

    /// <summary>[3 * width, width]: query, key and value, one after the other.</summary>
    public required DenseMatrix Qkv { get; init; }
    public float[]? QkvBias { get; init; }

    /// <summary>[width, width]: what the heads found, mixed.</summary>
    public required DenseMatrix Mix { get; init; }
    public float[]? MixBias { get; init; }

    public required float[] Norm2 { get; init; }
    public float[]? Norm2Bias { get; init; }

    /// <summary>[inner width, width].</summary>
    public required DenseMatrix Up { get; init; }
    public float[]? UpBias { get; init; }

    /// <summary>[width, inner width].</summary>
    public required DenseMatrix Down { get; init; }
    public float[]? DownBias { get; init; }
}

/// <summary>
/// The layers of GPT-2, which several voices write their sound codes with: norm, attention, norm, two matrices with a GELU between them. Embeddings, positions, the last norm
/// and the head are the caller's. <see cref="Run"/> takes many rows at once and reads each weight once for all of them; <see cref="Step"/> takes one.
/// </summary>
/// <param name="exactGelu">The GELU with the error function; otherwise the one with tanh ("gelu_new").</param>
public sealed class Gpt2Network(Gpt2Layer[] layers, int heads, bool exactGelu)
{
    private const float NormEpsilon = 1e-5f;

    private readonly int _width = layers[0].Norm1.Length, _inner = layers[0].Up.OutDim;

    /// <summary>An empty memory for one sequence, with room for <paramref name="capacity"/> positions at first.</summary>
    public HeadKvCache[] NewCache(int capacity) => [.. layers.Select(_ => new HeadKvCache(heads, _width / heads, capacity))];

    /// <summary>
    /// Runs <paramref name="x"/> [rows, width], which it changes, through the layers and returns the rows from <paramref name="from"/> on. The last layer does not work out the
    /// earlier ones, which only serve as keys and values there. With a <paramref name="cache"/>, which must be empty, the keys and values are kept for <see cref="Step"/>.
    /// </summary>
    /// <param name="causal">A row sees itself and the rows before it; otherwise every row sees all.</param>
    public float[] Run(float[] x, int rows, int from = 0, HeadKvCache[]? cache = null, bool causal = true)
    {
        if (cache is not null && (!causal || cache[0].Count != 0)) throw new ArgumentException("Only a causal run can fill a memory, and only an empty one.", nameof(cache));
        int width = _width, inner = _inner;
        // One set of buffers for all layers: fresh ones would be tens of MB a layer.
        float[] h = new float[rows * width], qkv = new float[rows * 3 * width], added = new float[rows * width], mlp = new float[rows * inner];
        for (int l = 0; l < layers.Length; l++)
        {
            Gpt2Layer layer = layers[l];
            int first = l == layers.Length - 1 ? from : 0, n = rows - first;
            NormRows(x, rows, layer.Norm1, layer.Norm1Bias, h);
            Multiply(layer.Qkv, layer.QkvBias, h, qkv, rows);
            if (cache is not null)
                for (int i = 0; i < rows; i++) cache[l].Append(qkv.AsSpan(i * 3 * width + width, width), qkv.AsSpan(i * 3 * width + 2 * width, width));
            Attend(qkv, rows, first, h, width, heads, causal);
            Multiply(layer.Mix, layer.MixBias, h, added, n);
            if (first > 0) x = x[(first * width)..];
            TensorPrimitives.Add(x.AsSpan(0, n * width), added.AsSpan(0, n * width), x);

            NormRows(x, n, layer.Norm2, layer.Norm2Bias, h);
            Multiply(layer.Up, layer.UpBias, h, mlp, n);
            Parallel.For(0, n, i => Gelu(mlp.AsSpan(i * inner, inner)));
            Multiply(layer.Down, layer.DownBias, mlp, added, n);
            TensorPrimitives.Add(x.AsSpan(0, n * width), added.AsSpan(0, n * width), x);
        }
        return x;
    }

    /// <summary>The next position: <paramref name="x"/> [width] goes in and its result comes out in the same place.</summary>
    public void Step(float[] x, HeadKvCache[] cache)
    {
        using var writing = SimdKernels.ForWriting(); // the threads stay awake between the steps
        var h = new float[_width];
        for (int l = 0; l < layers.Length; l++)
        {
            Gpt2Layer layer = layers[l];
            Norm(x, layer.Norm1, layer.Norm1Bias, h);
            float[] qkv = Multiply(layer.Qkv, layer.QkvBias, h);
            cache[l].Append(qkv.AsSpan(_width, _width), qkv.AsSpan(2 * _width, _width));
            TensorPrimitives.Add(x, Multiply(layer.Mix, layer.MixBias, cache[l].Attend(qkv)), x);

            Norm(x, layer.Norm2, layer.Norm2Bias, h);
            float[] mlp = Multiply(layer.Up, layer.UpBias, h);
            Gelu(mlp);
            TensorPrimitives.Add(x, Multiply(layer.Down, layer.DownBias, mlp), x);
        }
    }

    private void Gelu(Span<float> x)
    {
        if (exactGelu) ErfGelu.InPlace(x);
        else TanhGelu(x);
    }

    private static unsafe void TanhGelu(Span<float> x)
    {
        fixed (float* p = x) SimdKernels.GeluInPlace(p, x.Length);
    }

    private static float[] Multiply(DenseMatrix matrix, float[]? bias, float[] x)
    {
        float[] y = matrix.Apply(x);
        if (bias is not null) TensorPrimitives.Add(y, bias, y);
        return y;
    }

    private static void Multiply(DenseMatrix matrix, float[]? bias, float[] x, float[] y, int rows)
    {
        matrix.ApplyRows(x, y, rows);
        if (bias is null) return;
        for (int i = 0; i < rows; i++)
        {
            var row = y.AsSpan(i * bias.Length, bias.Length);
            TensorPrimitives.Add(row, bias, row);
        }
    }

    /// <summary>
    /// Multi-head attention of the rows from <paramref name="first"/> on over all of them. <paramref name="qkv"/> is [rows, 3 * width]. With <paramref name="causal"/>, row i sees rows 0 to i.
    /// </summary>
    internal static void Attend(float[] qkv, int rows, int first, float[] output, int width, int heads, bool causal) =>
        PackedAttention.Run(qkv.AsSpan(first * 3 * width), qkv.AsSpan(width), qkv.AsSpan(2 * width), output, rows - first, rows, heads, width / heads,
            range: causal ? i => (0, first + i + 1) : null, stride: 3 * width);

    /// <summary><see cref="Norm"/> of each row.</summary>
    internal static void NormRows(float[] x, int rows, float[] weight, float[]? bias, float[] y) =>
        Parallel.For(0, rows, i => Norm(x.AsSpan(i * weight.Length, weight.Length), weight, bias, y.AsSpan(i * weight.Length, weight.Length)));

    /// <summary>LayerNorm of one row. Mean and variance in double, which Bark needs for its reference's numbers.</summary>
    internal static void Norm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, Span<float> y)
    {
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double variance = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; variance += d * d; }
        variance /= x.Length;
        float inv = (float)(1.0 / Math.Sqrt(variance + NormEpsilon));
        if (bias.IsEmpty)
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i];
        else
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i] + bias[i];
    }
}
