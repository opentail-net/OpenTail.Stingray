// Copyright (c) Zhongkai Fu. All rights reserved.
// Adapted from TensorSharp Gemma4ImageProcessor under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
namespace OpenTail.Stingray.Vision;

/// <summary>Dynamic, aspect-preserving Gemma 4 vision preprocessing.</summary>
public static class Gemma4VImageSizing
{
    private static readonly int[] SupportedBudgets = [70, 140, 280, 560, 1120];

    /// <summary>Match llama.cpp's dynamic-size image alignment and pixel limits.</summary>
    public static (int Width, int Height) TargetSize(int width, int height, int patch, int merge, int maxTokens = 280)
    {
        if (width <= 0 || height <= 0 || patch <= 0 || merge <= 0)
            throw new ArgumentOutOfRangeException(nameof(width));
        if (!SupportedBudgets.Contains(maxTokens))
            throw new ArgumentOutOfRangeException(nameof(maxTokens));
        int unit = checked(patch * merge);
        long minPixels = checked(70L * unit * unit), maxPixels = checked((long)maxTokens * unit * unit);
        static int Round(float value, int unit) => checked((int)MathF.Round(value / unit, MidpointRounding.AwayFromZero) * unit);
        static int Floor(float value, int unit) => checked((int)MathF.Floor(value / unit) * unit);
        static int Ceil(float value, int unit) => checked((int)MathF.Ceiling(value / unit) * unit);
        int w = Math.Max(unit, Round(width, unit)), h = Math.Max(unit, Round(height, unit));
        if ((long)w * h > maxPixels)
        {
            float beta = MathF.Sqrt((float)height * width / maxPixels);
            h = Math.Max(unit, Floor(height / beta, unit));
            w = Math.Max(unit, Floor(width / beta, unit));
        }
        else if ((long)w * h < minPixels)
        {
            float beta = MathF.Sqrt((float)minPixels / ((float)height * width));
            h = Ceil(height * beta, unit);
            w = Ceil(width * beta, unit);
        }
        if ((long)w * h > maxPixels)
        {
            if (w > h) w = Math.Max(unit, checked((int)(maxPixels / h / unit * unit)));
            else h = Math.Max(unit, checked((int)(maxPixels / w / unit * unit)));
        }
        return (w, h);
    }

    /// <summary>Resize RGB24 with the Pillow bicubic filter and normalize to planar CHW.</summary>
    public static PreprocessedImage Preprocess(ReadOnlySpan<byte> rgb, int width, int height,
        Gemma4VVisionModel model, int maxTokens = 280)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (width <= 0 || height <= 0 || rgb.Length != checked(width * height * 3))
            throw new ArgumentException("Expected a complete RGB24 image.", nameof(rgb));
        var (w, h) = TargetSize(width, height, model.PatchSize, model.NMerge, maxTokens);
        byte[] pixels = w == width && h == height ? rgb.ToArray() : PillowResize.Bicubic(rgb, width, height, w, h);
        int plane = checked(w * h);
        var chw = new float[checked(plane * 3)];
        for (int p = 0; p < plane; p++)
            for (int c = 0; c < 3; c++)
                chw[c * plane + p] = (pixels[p * 3 + c] / 255f - model.ImageMean[c]) / model.ImageStd[c];
        return new(chw, w, h);
    }
}
