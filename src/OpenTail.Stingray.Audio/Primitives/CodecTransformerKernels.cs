using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// The transformer inside a speech codec's decoder, over whole utterances [t, dim]: RMSNorm, causal sliding-window attention with RoPE, LayerScale,
/// RMSNorm, SwiGLU, LayerScale. Used by QwenTTS (half-split RoPE, separate q, k and v) and Fish Speech (interleaved RoPE, fused qkv).
/// </summary>
internal static class CodecTransformerKernels
{
    /// <summary>One layer's weights, linear ones [out, in]. <see cref="K"/> and <see cref="V"/> are null when <see cref="Q"/> holds q, k and v fused.</summary>
    internal readonly record struct LayerWeights(float[] AttnNorm, float[] Q, float[]? K, float[]? V, float[] O, float[] AttnScale,
        float[] FfnNorm, float[] Gate, float[] Up, float[] Down, float[] FfnScale);

    /// <summary>One layer over <paramref name="x"/> [t, dim], in place. A token sees itself and the <paramref name="window"/> - 1 tokens before it.</summary>
    internal static void Layer(float[] x, int t, in LayerWeights w, int heads, int headDim, int window, float eps, in Rope rope)
    {
        int dim = w.AttnNorm.Length, width = heads * headDim, ffn = w.Gate.Length / dim;
        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, w.AttnNorm, eps);
        float[] q, k, v;
        if (w.K is { } wk && w.V is { } wv) (q, k, v) = (Linear(normed, w.Q, t, dim, width), Linear(normed, wk, t, dim, width), Linear(normed, wv, t, dim, width));
        else
        {
            var fused = Linear(normed, w.Q, t, dim, 3 * width);
            (q, k, v) = (new float[t * width], new float[t * width], new float[t * width]);
            for (int i = 0; i < t; i++)
            {
                var row = fused.AsSpan(i * 3 * width, 3 * width);
                row[..width].CopyTo(q.AsSpan(i * width));
                row.Slice(width, width).CopyTo(k.AsSpan(i * width));
                row[(2 * width)..].CopyTo(v.AsSpan(i * width));
            }
        }
        rope.Apply(q, t, heads);
        rope.Apply(k, t, heads);

        var context = new float[t * width];
        PackedAttention.Run(q, k, v, context, t, t, heads, headDim, range: i => (Math.Max(0, i - window + 1), i + 1));
        AddScaledRows(x, Linear(context, w.O, t, width, dim), w.AttnScale, t);

        RowKernels.RmsNormRows(x, normed, t, dim, w.FfnNorm, eps);
        var gate = Linear(normed, w.Gate, t, dim, ffn);
        var up = Linear(normed, w.Up, t, dim, ffn);
        TensorPrimitives.Multiply(up, gate, up);
        TensorPrimitives.Sigmoid(gate, gate); // SiLU(gate) * up = sigmoid(gate) * gate * up
        TensorPrimitives.Multiply(up, gate, up);
        AddScaledRows(x, Linear(up, w.Down, t, ffn, dim), w.FfnScale, t);
    }

    internal static float[] Linear(float[] x, float[] weight, int rows, int inDim, int outDim)
    {
        var y = new float[rows * outDim];
        DenseKernels.LinearBatchedNoBias(x, weight, y, rows, inDim, outDim);
        return y;
    }

    /// <summary>x += y * scale, with one scale per channel (LayerScale).</summary>
    private static void AddScaledRows(float[] x, float[] y, float[] scale, int rows)
    {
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
        {
            int half = headDim / 2;
            (_cos, _sin, _headDim, _interleaved) = (new float[t * half], new float[t * half], headDim, interleaved);
            for (int i = 0; i < half; i++)
            {
                float freq = 1f / MathF.Pow(freqBase, 2f * i / headDim);
                for (int p = 0; p < t; p++) (_sin[p * half + i], _cos[p * half + i]) = MathF.SinCos(p * freq);
            }
        }

        /// <summary>Turns every head of <paramref name="x"/> [t, heads * headDim] by its position.</summary>
        internal void Apply(float[] x, int t, int heads)
        {
            int half = _headDim / 2, step = _interleaved ? 2 : 1, pair = _interleaved ? 1 : half;
            for (int p = 0; p < t; p++)
                for (int h = 0; h < heads; h++)
                {
                    var head = x.AsSpan((p * heads + h) * _headDim, _headDim);
                    for (int i = 0; i < half; i++)
                    {
                        float a = head[i * step], b = head[i * step + pair], c = _cos[p * half + i], s = _sin[p * half + i];
                        head[i * step] = a * c - b * s;
                        head[i * step + pair] = a * s + b * c;
                    }
                }
        }
    }
}
