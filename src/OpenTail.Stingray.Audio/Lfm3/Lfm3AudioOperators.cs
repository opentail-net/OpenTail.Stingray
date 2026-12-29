using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>CPU operators for the internal LFM3 audio transformer.</summary>
internal static class Lfm3AudioOperators
{
    /// <summary>Short causal depthwise convolution of B*x, gated by C. Inputs are [time, channel].</summary>
    internal static float[] ShortConv(float[] bcx, float[] kernel, int channels)
    {
        if (channels <= 0 || kernel.Length % channels != 0 || bcx.Length % (3 * channels) != 0)
            throw new ArgumentException("Invalid short-convolution shape.");
        int taps = kernel.Length / channels, frames = bcx.Length / (3 * channels);
        if (taps < 1) throw new ArgumentException("The kernel must contain at least one tap.", nameof(kernel));
        var bx = new float[checked(frames * channels)];
        for (int t = 0; t < frames; t++)
        for (int c = 0; c < channels; c++)
            bx[t * channels + c] = bcx[t * 3 * channels + c] * bcx[t * 3 * channels + 2 * channels + c];
        var output = new float[bx.Length];
        Parallel.For(0, frames, t =>
        {
            for (int c = 0; c < channels; c++)
            {
                float sum = 0;
                for (int k = 0; k < taps; k++)
                {
                    int source = t + k - taps + 1;
                    if (source >= 0) sum += bx[source * channels + c] * kernel[c * taps + k];
                }
                output[t * channels + c] = sum * bcx[t * 3 * channels + channels + c];
            }
        });
        return output;
    }

    /// <summary>Apply NeoX rotary positions to head-contiguous rows.</summary>
    internal static void ApplyRope(float[] values, int frames, int heads, int headDim, float theta = 1_000_000f)
    {
        if (frames < 0 || heads <= 0 || headDim <= 0 || headDim % 2 != 0 ||
            values.Length != checked(frames * heads * headDim) || !float.IsFinite(theta) || theta <= 0)
            throw new ArgumentException("Invalid rotary shape or base.");
        int half = headDim / 2;
        for (int t = 0; t < frames; t++)
        for (int h = 0; h < heads; h++)
        for (int i = 0; i < half; i++)
        {
            float angle = t * MathF.Pow(theta, -2f * i / headDim);
            (float sin, float cos) = MathF.SinCos(angle);
            int p = (t * heads + h) * headDim + i;
            float a = values[p], b = values[p + half];
            values[p] = a * cos - b * sin;
            values[p + half] = a * sin + b * cos;
        }
    }

    /// <summary>Causal grouped-query attention, including the current frame in the window.</summary>
    internal static float[] Attention(float[] q, float[] k, float[] v, int frames,
        int heads, int kvHeads, int headDim, int window)
    {
        if (frames < 0 || heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0 || headDim <= 0 || window <= 0 ||
            q.Length != checked(frames * heads * headDim) ||
            k.Length != checked(frames * kvHeads * headDim) || v.Length != k.Length)
            throw new ArgumentException("Invalid attention shape.");
        var output = new float[q.Length];
        float scale = 1f / MathF.Sqrt(headDim);
        Parallel.For(0, frames * heads, index =>
        {
            int t = index / heads, h = index % heads, kv = h / (heads / kvHeads);
            int first = Math.Max(0, t - window + 1), count = t - first + 1;
            var scores = new float[count];
            var query = q.AsSpan(index * headDim, headDim);
            float max = float.NegativeInfinity;
            for (int j = 0; j < count; j++)
            {
                int p = ((first + j) * kvHeads + kv) * headDim;
                scores[j] = TensorPrimitives.Dot(query, k.AsSpan(p, headDim)) * scale;
                max = MathF.Max(max, scores[j]);
            }
            float sum = 0;
            for (int j = 0; j < count; j++) sum += scores[j] = MathF.Exp(scores[j] - max);
            var destination = output.AsSpan(index * headDim, headDim);
            for (int j = 0; j < count; j++)
            {
                int p = ((first + j) * kvHeads + kv) * headDim;
                TensorPrimitives.MultiplyAdd(v.AsSpan(p, headDim), scores[j] / sum, destination, destination);
            }
        });
        return output;
    }
}
