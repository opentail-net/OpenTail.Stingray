using OpenTail.Stingray.Diffusion.Primitives;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// Three-axis rotary positions of Qwen-Image 2.1 for text, given pictures and the target picture. A text token has the same position on
/// all three axes. A picture keeps the frame axis at the position reached before it and centres rows and columns on zero; what follows it
/// goes on after its longer side.
/// Adjacent pairs of the head are rotated. Reference: diffusers QwenImage21Rope and stable-diffusion.cpp QwenImage21Layout.
/// </summary>
public static class QwenImage21RoPE
{
    /// <summary>[tokens * 3] of (frame, row, column) positions of text tokens, the first of which is at <paramref name="start"/>.</summary>
    public static int[] TextPositions(int count, int start = 0)
    {
        var positions = new int[count * 3];
        for (int i = 0; i < count; i++) positions.AsSpan(i * 3, 3).Fill(start + i);
        return positions;
    }

    /// <summary>[h * w * 3] positions of a picture's tokens in row order, with <paramref name="reached"/> the position after what is before it.</summary>
    public static int[] ImagePositions(int reached, int h, int w)
    {
        var positions = new int[h * w * 3];
        for (int r = 0, i = 0; r < h; r++)
            for (int c = 0; c < w; c++, i += 3)
            {
                positions[i] = reached;
                positions[i + 1] = r - (h - h / 2);
                positions[i + 2] = c - (w - w / 2);
            }
        return positions;
    }

    /// <summary>
    /// Cosines and sines [tokens * headDim / 2], one value per rotated pair. The positions hold one value per axis for each token;
    /// <paramref name="axesDim"/> gives each axis's share of the head, and its length is the number of axes.
    /// </summary>
    public static (float[] Cos, float[] Sin) Build(ReadOnlySpan<float> positions, int[] axesDim, float theta)
    {
        int axes = axesDim.Length, tokens = positions.Length / axes, pairs = axesDim.Sum() / 2;
        var invFreq = axesDim.Select(d => InterleavedRoPE.ComputeInvFreqs(d, theta)).ToArray();
        var cos = new float[tokens * pairs];
        var sin = new float[tokens * pairs];
        for (int t = 0, at = 0; t < tokens; t++)
            for (int axis = 0; axis < axes; axis++)
                foreach (float freq in invFreq[axis])
                {
                    float angle = positions[t * axes + axis] * freq;
                    cos[at] = MathF.Cos(angle);
                    sin[at++] = MathF.Sin(angle);
                }
        return (cos, sin);
    }

    /// <summary>The same for whole-number positions, which are converted to float first.</summary>
    public static (float[] Cos, float[] Sin) Build(ReadOnlySpan<int> positions, int[] axesDim, float theta)
    {
        var floats = new float[positions.Length];
        for (int i = 0; i < floats.Length; i++) floats[i] = positions[i];
        return Build((ReadOnlySpan<float>)floats, axesDim, theta);
    }

    /// <summary>Rotates queries or keys [tokens, heads * headDim] in place.</summary>
    public static void Apply(float[] x, float[] cos, float[] sin, int tokens, int heads, int headDim)
    {
        int pairs = headDim / 2;
        DiffusionParallel.For(0, tokens, t =>
        {
            for (int h = 0; h < heads; h++)
            {
                var head = x.AsSpan((t * heads + h) * headDim, headDim);
                for (int p = 0; p < pairs; p++)
                {
                    float a = head[2 * p], b = head[2 * p + 1], c = cos[t * pairs + p], s = sin[t * pairs + p];
                    head[2 * p] = a * c - b * s;
                    head[2 * p + 1] = a * s + b * c;
                }
            }
        });
    }
}
