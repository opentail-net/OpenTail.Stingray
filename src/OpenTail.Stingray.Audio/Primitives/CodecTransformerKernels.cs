using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// The transformer inside a speech codec, over whole utterances [t, dim]: norm, causal sliding-window attention with RoPE, LayerScale, norm, feed-forward,
/// LayerScale. With RMSNorm and SwiGLU in QwenTTS (half-split RoPE, separate q, k and v) and Fish Speech (interleaved RoPE, fused qkv), with LayerNorm
/// and GELU in MOSS-TTS-Nano (interleaved, fused) and, seeing everything and without LayerScale, in Nemotron 3 Diarization (half-split, fused).
/// </summary>
internal static class CodecTransformerKernels
{
    /// <summary>One layer's weights, linear ones [out, in]. <see cref="K"/> and <see cref="V"/> are null when <see cref="Q"/> holds q, k and v fused.</summary>
    internal readonly record struct LayerWeights(float[] AttnNorm, float[] Q, float[]? K, float[]? V, float[] O, float[] AttnScale,
        float[] FfnNorm, float[] Gate, float[] Up, float[] Down, float[] FfnScale);

    /// <summary>One layer's weights with LayerNorm and GELU; <see cref="Q"/> holds q, k and v fused.</summary>
    internal readonly record struct GeluLayerWeights(float[] AttnNorm, float[] AttnNormBias, DenseMatrix Q, DenseMatrix O, float[]? AttnScale,
        float[] FfnNorm, float[] FfnNormBias, DenseMatrix Up, DenseMatrix Down, float[]? FfnScale, float[]? OBias = null, float[]? UpBias = null, float[]? DownBias = null);

    /// <summary>
    /// The memory for what layers write in between, made once for all layers of a decoder: a layer over a thousand rows writes 50 MB, and new memory costs about as much as the arithmetic on it.
    /// </summary>
    /// <param name="narrow">The most values that any layer's rows hold, or its queries.</param>
    /// <param name="wide">The most that the wide part of any layer holds, or its queries, keys and values together.</param>
    internal sealed class Room(int narrow, int wide)
    {
        public readonly float[] Normed = new float[narrow], Result = new float[narrow], Query = new float[narrow], Key = new float[narrow], Value = new float[narrow], Seen = new float[narrow], Wide = new float[wide];
    }

    /// <summary>One layer over <paramref name="x"/> [t, dim], in place. A token sees itself and the <paramref name="window"/> - 1 tokens before it, or with 0 all tokens.</summary>
    internal static void GeluLayer(float[] x, int t, in GeluLayerWeights w, int heads, int headDim, int window, float eps, in Rope rope, Room room)
    {
        int dim = w.AttnNorm.Length, ffn = w.Up.OutDim, width = heads * headDim;
        float[] normed = room.Normed, wide = room.Wide, result = room.Result, q = room.Query, k = room.Key, v = room.Value, seen = room.Seen;
        RowKernels.LayerNormRows(x, normed, t, dim, w.AttnNorm, w.AttnNormBias, eps);
        w.Q.ApplyRows(normed, wide, t);
        Split(wide, q, k, v, t, width);
        Attend(q, k, v, seen, t, heads, headDim, window, rope);
        w.O.ApplyRows(seen, result, t);
        AddToRows(result, w.OBias, t);
        AddScaledRows(x, result, w.AttnScale, t);

        RowKernels.LayerNormRows(x, normed, t, dim, w.FfnNorm, w.FfnNormBias, eps);
        w.Up.ApplyRows(normed, wide, t);
        AddToRows(wide, w.UpBias, t);
        SimdKernels.ParallelForCapped(0, t, i => ErfGelu.InPlace(wide.AsSpan(i * ffn, ffn)));
        w.Down.ApplyRows(wide, result, t);
        AddToRows(result, w.DownBias, t);
        AddScaledRows(x, result, w.FfnScale, t);
    }

    /// <summary>One layer over <paramref name="x"/> [t, dim], in place. A token sees itself and the <paramref name="window"/> - 1 tokens before it.</summary>
    internal static void Layer(float[] x, int t, in LayerWeights w, int heads, int headDim, int window, float eps, in Rope rope)
    {
        int dim = w.AttnNorm.Length, ffn = w.Gate.Length / dim;
        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, w.AttnNorm, eps);
        int width = heads * headDim;
        float[] q, k, v, seen = new float[t * width];
        if (w.K is { } wk && w.V is { } wv) (q, k, v) = (Linear(normed, w.Q, t, dim, width), Linear(normed, wk, t, dim, width), Linear(normed, wv, t, dim, width));
        else
        {
            (q, k, v) = (new float[t * width], new float[t * width], new float[t * width]);
            Split(Linear(normed, w.Q, t, dim, 3 * width), q, k, v, t, width);
        }
        Attend(q, k, v, seen, t, heads, headDim, window, rope);
        AddScaledRows(x, Linear(seen, w.O, t, width, dim), w.AttnScale, t);

        RowKernels.RmsNormRows(x, normed, t, dim, w.FfnNorm, eps);
        var gate = Linear(normed, w.Gate, t, dim, ffn);
        var up = Linear(normed, w.Up, t, dim, ffn);
        SwiGlu(gate, up, t, ffn);
        AddScaledRows(x, Linear(up, w.Down, t, ffn, dim), w.FfnScale, t);
    }

    /// <summary>up = SiLU(gate) * up for rows of <paramref name="width"/> values; <paramref name="gate"/> is used up.</summary>
    internal static void SwiGlu(float[] gate, float[] up, int rows, int width) => SimdKernels.ParallelForCapped(0, rows, i =>
    {
        Span<float> g = gate.AsSpan(i * width, width), u = up.AsSpan(i * width, width);
        TensorPrimitives.Multiply(u, g, u);
        TensorPrimitives.Sigmoid(g, g); // SiLU(gate) * up = sigmoid(gate) * gate * up
        TensorPrimitives.Multiply(u, g, u);
    });

    /// <summary>Queries, keys and values that one matrix gave side by side.</summary>
    private static void Split(float[] fused, float[] q, float[] k, float[] v, int t, int width)
    {
        for (int i = 0; i < t; i++)
        {
            var row = fused.AsSpan(i * 3 * width, 3 * width);
            row[..width].CopyTo(q.AsSpan(i * width));
            row.Slice(width, width).CopyTo(k.AsSpan(i * width));
            row[(2 * width)..].CopyTo(v.AsSpan(i * width));
        }
    }

    private static void Attend(float[] q, float[] k, float[] v, float[] output, int t, int heads, int headDim, int window, in Rope rope)
    {
        rope.Apply(q, t, heads);
        rope.Apply(k, t, heads);

        PackedAttention.Run(q, k, v, output, t, t, heads, headDim, range: window == 0 ? null : i => (Math.Max(0, i - window + 1), i + 1));
    }

    internal static float[] Linear(float[] x, DenseMatrix weight, int rows)
    {
        var y = new float[rows * weight.OutDim];
        weight.ApplyRows(x, y, rows);
        return y;
    }

    internal static float[] Linear(float[] x, float[] weight, int rows, int inDim, int outDim)
    {
        var y = new float[rows * outDim];
        DenseKernels.LinearBatchedNoBias(x, weight, y, rows, inDim, outDim);
        return y;
    }

    /// <summary>Adds the same values to every row.</summary>
    internal static void AddToRows(float[] x, float[]? values, int rows)
    {
        if (values is null) return;
        for (int i = 0; i < rows; i++)
        {
            var row = x.AsSpan(i * values.Length, values.Length);
            TensorPrimitives.Add(row, values, row);
        }
    }

    /// <summary>x += y * scale, with one scale per channel (LayerScale), or none.</summary>
    private static void AddScaledRows(float[] x, float[] y, float[]? scale, int rows)
    {
        if (scale is null)
        {
            TensorPrimitives.Add(x, y.AsSpan(0, x.Length), x);
            return;
        }
        for (int i = 0; i < rows; i++)
        {
            var row = x.AsSpan(i * scale.Length, scale.Length);
            TensorPrimitives.MultiplyAdd(y.AsSpan(i * scale.Length, scale.Length), scale, row, row);
        }
    }

    /// <summary>Rotary position table for positions 0 to t - 1. Interleaved pairs values 2i and 2i + 1 of a head; otherwise i and i + half.</summary>
    internal readonly struct Rope
    {
        private readonly float[] _cos, _sin;
        private readonly int _headDim;
        private readonly bool _interleaved;

        internal Rope(int t, int headDim, float freqBase, bool interleaved)
            : this(t, [.. Enumerable.Range(0, headDim / 2).Select(i => 1f / MathF.Pow(freqBase, 2f * i / headDim))], length: 1f, interleaved) { }

        /// <summary>With the angles of a file: value pair i turns by <paramref name="frequencies"/>[i] for every <paramref name="length"/> positions.</summary>
        internal Rope(int t, float[] frequencies, float length, bool interleaved)
        {
            int half = frequencies.Length;
            (_cos, _sin, _headDim, _interleaved) = (new float[t * half], new float[t * half], 2 * half, interleaved);
            for (int i = 0; i < half; i++)
                for (int p = 0; p < t; p++) (_sin[p * half + i], _cos[p * half + i]) = MathF.SinCos(p / length * frequencies[i]);
        }

        /// <summary>Turns every head of <paramref name="x"/> [t, heads * headDim] by its position; the first row is at position <paramref name="first"/>.</summary>
        internal void Apply(Span<float> x, int t, int heads, int first = 0)
        {
            int half = _headDim / 2, step = _interleaved ? 2 : 1, pair = _interleaved ? 1 : half;
            for (int p = 0; p < t; p++)
                for (int h = 0; h < heads; h++)
                {
                    var head = x.Slice((p * heads + h) * _headDim, _headDim);
                    for (int i = 0; i < half; i++)
                    {
                        float a = head[i * step], b = head[i * step + pair], c = _cos[(first + p) * half + i], s = _sin[(first + p) * half + i];
                        head[i * step] = a * c - b * s;
                        head[i * step + pair] = a * s + b * c;
                    }
                }
        }
    }
}
