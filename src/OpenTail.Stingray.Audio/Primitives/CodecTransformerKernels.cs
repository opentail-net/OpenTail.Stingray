using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// The transformer inside a speech codec, over whole utterances [t, dim]: norm, causal sliding-window attention with RoPE, LayerScale, norm, feed-forward,
/// LayerScale. With RMSNorm and SwiGLU in QwenTTS (half-split RoPE, separate q, k and v) and Fish Speech (interleaved RoPE, fused qkv), with LayerNorm
/// and GELU in MOSS-TTS-Nano (interleaved, fused).
/// </summary>
internal static class CodecTransformerKernels
{
    /// <summary>One layer's weights, linear ones [out, in]. <see cref="K"/> and <see cref="V"/> are null when <see cref="Q"/> holds q, k and v fused.</summary>
    internal readonly record struct LayerWeights(float[] AttnNorm, float[] Q, float[]? K, float[]? V, float[] O, float[] AttnScale,
        float[] FfnNorm, float[] Gate, float[] Up, float[] Down, float[] FfnScale);

    /// <summary>One layer's weights with LayerNorm and GELU, linear ones [out, in]; <see cref="Q"/> holds q, k and v fused.</summary>
    internal readonly record struct GeluLayerWeights(float[] AttnNorm, float[] AttnNormBias, float[] Q, float[] O, float[] AttnScale,
        float[] FfnNorm, float[] FfnNormBias, float[] Up, float[] Down, float[] FfnScale);

    /// <summary>One layer over <paramref name="x"/> [t, dim], in place. A token sees itself and the <paramref name="window"/> - 1 tokens before it.</summary>
    internal static void GeluLayer(float[] x, int t, in GeluLayerWeights w, int heads, int headDim, int window, float eps, in Rope rope)
    {
        int dim = w.AttnNorm.Length, ffn = w.Up.Length / dim;
        var normed = new float[t * dim];
        RowKernels.LayerNormRows(x, normed, t, dim, w.AttnNorm, w.AttnNormBias, eps);
        Attend(x, normed, t, w.Q, null, null, w.O, w.AttnScale, heads, headDim, window, rope);

        RowKernels.LayerNormRows(x, normed, t, dim, w.FfnNorm, w.FfnNormBias, eps);
        var up = Linear(normed, w.Up, t, dim, ffn);
        SimdKernels.ParallelForCapped(0, t, i => ErfGelu.InPlace(up.AsSpan(i * ffn, ffn)));
        AddScaledRows(x, Linear(up, w.Down, t, ffn, dim), w.FfnScale, t);
    }

    /// <summary>One layer over <paramref name="x"/> [t, dim], in place. A token sees itself and the <paramref name="window"/> - 1 tokens before it.</summary>
    internal static void Layer(float[] x, int t, in LayerWeights w, int heads, int headDim, int window, float eps, in Rope rope)
    {
        int dim = w.AttnNorm.Length, ffn = w.Gate.Length / dim;
        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, w.AttnNorm, eps);
        Attend(x, normed, t, w.Q, w.K, w.V, w.O, w.AttnScale, heads, headDim, window, rope);

        RowKernels.RmsNormRows(x, normed, t, dim, w.FfnNorm, eps);
        var gate = Linear(normed, w.Gate, t, dim, ffn);
        var up = Linear(normed, w.Up, t, dim, ffn);
        TensorPrimitives.Multiply(up, gate, up);
        TensorPrimitives.Sigmoid(gate, gate); // SiLU(gate) * up = sigmoid(gate) * gate * up
        TensorPrimitives.Multiply(up, gate, up);
        AddScaledRows(x, Linear(up, w.Down, t, ffn, dim), w.FfnScale, t);
    }

    /// <summary>x += attention(normed) * scale.</summary>
    private static void Attend(float[] x, float[] normed, int t, float[] wq, float[]? wk, float[]? wv, float[] wo, float[] scale, int heads, int headDim, int window, in Rope rope)
    {
        int dim = scale.Length, width = heads * headDim;
        float[] q, k, v;
        if (wk is not null && wv is not null) (q, k, v) = (Linear(normed, wq, t, dim, width), Linear(normed, wk, t, dim, width), Linear(normed, wv, t, dim, width));
        else
        {
            var fused = Linear(normed, wq, t, dim, 3 * width);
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
        AddScaledRows(x, Linear(context, wo, t, width, dim), scale, t);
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
