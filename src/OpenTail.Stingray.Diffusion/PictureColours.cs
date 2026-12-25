using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Gives an enlarged picture the colours of the one it was made from, and keeps its details. Reference: ComfyUI ldm/seedvr/color_fix.py ("lab"), after StableSR's wavelet fix.
/// </summary>
internal static class PictureColours
{
    private const int Levels = 5;

    /// <summary>How much of the brightness stays the enlarged picture's own.</summary>
    private const float OwnBrightness = 0.8f;

    private const float Edge = 6f / 29f, Kappa = 29f / 3f * (29f / 3f) * (29f / 3f), WhiteX = 0.95047f, WhiteZ = 1.08883f;

    /// <param name="picture">[3, height, width], from 0 to 1.</param>
    /// <param name="original">The picture it was made from, enlarged plainly to the same size.</param>
    public static float[] Match(float[] picture, float[] original, int height, int width)
    {
        if (picture.Length != 3 * height * width || original.Length != picture.Length) throw new ArgumentException($"The pictures have {picture.Length} and {original.Length} values, expected 3 x {height} x {width}.");
        int area = height * width;
        // Details are the picture's, slow changes the original's.
        var mixed = (float[])picture.Clone();
        TensorPrimitives.Subtract(mixed, SlowChanges(picture, height, width), mixed);
        TensorPrimitives.Add(mixed, SlowChanges(original, height, width), mixed);
        TensorPrimitives.Clamp(mixed, 0f, 1f, mixed);

        float[] lab = ToLab(mixed, area), wanted = ToLab(original, area);
        Parallel.For(0, 3, DiffusionParallel.Options(), channel =>
        {
            var own = lab.AsSpan(channel * area, area);
            var matched = WithValuesOf(own, wanted.AsSpan(channel * area, area));
            if (channel > 0) matched.CopyTo(own);
            else for (int i = 0; i < area; i++) own[i] = OwnBrightness * own[i] + (1f - OwnBrightness) * matched[i];
        });
        return FromLab(lab, area);
    }

    /// <summary>What is left after five blurs, each twice as wide as the one before.</summary>
    internal static float[] SlowChanges(float[] picture, int height, int width)
    {
        float[] from = (float[])picture.Clone(), between = new float[from.Length];
        int widest = Math.Max(1, Math.Min(height, width) / 8);
        for (int level = 0; level < Levels; level++)
        {
            int reach = Math.Min(1 << level, widest);
            // 1-2-1 across, then down; the edge pixels go on outside.
            DiffusionParallel.For(0, 3 * height, line =>
            {
                var row = from.AsSpan(line * width, width);
                var to = between.AsSpan(line * width, width);
                for (int x = 0; x < width; x++) to[x] = 0.5f * row[x] + 0.25f * (row[Math.Max(0, x - reach)] + row[Math.Min(width - 1, x + reach)]);
            });
            DiffusionParallel.For(0, 3 * height, line =>
            {
                int plane = line / height * height, y = line - plane;
                ReadOnlySpan<float> middle = between.AsSpan(line * width, width), above = between.AsSpan((plane + Math.Max(0, y - reach)) * width, width),
                    below = between.AsSpan((plane + Math.Min(height - 1, y + reach)) * width, width);
                var to = from.AsSpan(line * width, width);
                for (int x = 0; x < width; x++) to[x] = 0.5f * middle[x] + 0.25f * (above[x] + below[x]);
            });
        }
        return from;
    }

    /// <summary>The smallest value becomes the smallest wanted one, and so on: the same order, the wanted values.</summary>
    internal static float[] WithValuesOf(ReadOnlySpan<float> values, ReadOnlySpan<float> wanted)
    {
        float[] keys = values.ToArray(), sorted = wanted.ToArray(), result = new float[keys.Length];
        int[] places = [.. Enumerable.Range(0, keys.Length)];
        Array.Sort(keys, places);
        Array.Sort(sorted);
        for (int rank = 0; rank < places.Length; rank++) result[places[rank]] = sorted[rank];
        return result;
    }

    /// <summary>To CIELAB, planes L, a and b.</summary>
    internal static float[] ToLab(float[] rgb, int area)
    {
        var lab = new float[3 * area];
        DiffusionParallel.For(0, area, i =>
        {
            float r = Linear(rgb[i]), g = Linear(rgb[area + i]), b = Linear(rgb[2 * area + i]);
            float x = Root((0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / WhiteX), y = Root(0.2126729f * r + 0.7151522f * g + 0.0721750f * b),
                z = Root((0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / WhiteZ);
            (lab[i], lab[area + i], lab[2 * area + i]) = (116f * y - 16f, 500f * (x - y), 200f * (y - z));
        });
        return lab;

        static float Linear(float v) => v > 0.04045f ? MathF.Pow((v + 0.055f) / 1.055f, 2.4f) : v / 12.92f;
        static float Root(float v) => v > Edge * Edge * Edge ? MathF.Cbrt(v) : (Kappa * v + 16f) / 116f;
    }

    /// <summary>Back to red, green, blue in 0..1.</summary>
    internal static float[] FromLab(float[] lab, int area)
    {
        var rgb = new float[3 * area];
        DiffusionParallel.For(0, area, i =>
        {
            float fy = (lab[i] + 16f) / 116f, x = Cube(lab[area + i] / 500f + fy) * WhiteX, y = Cube(fy), z = Cube(fy - lab[2 * area + i] / 200f) * WhiteZ;
            rgb[i] = Shown(3.2404542f * x - 1.5371385f * y - 0.4985314f * z);
            rgb[area + i] = Shown(-0.9692660f * x + 1.8760108f * y + 0.0415560f * z);
            rgb[2 * area + i] = Shown(0.0556434f * x - 0.2040259f * y + 1.0572252f * z);
        });
        return rgb;

        static float Cube(float v) => v > Edge ? v * v * v : (116f * v - 16f) / Kappa;
        static float Shown(float v) => Math.Clamp(v > 0.0031308f ? 1.055f * MathF.Pow(v, 1f / 2.4f) - 0.055f : 12.92f * v, 0f, 1f);
    }
}
