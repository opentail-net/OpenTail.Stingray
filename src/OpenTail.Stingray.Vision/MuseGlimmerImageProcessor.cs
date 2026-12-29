// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp's MuseGlimmerImageProcessor under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System;
using System.Threading.Tasks;

namespace OpenTail.Stingray.Vision;

/// <summary>RGB24 preprocessing for the Muse-Glimmer vision tower.</summary>
internal sealed class MuseGlimmerImageProcessor
{
    private readonly float[] _mean, _std;
    internal int PatchSize { get; }
    internal int MergeSize { get; }
    internal int MaxTokens { get; }

    internal MuseGlimmerImageProcessor(int patchSize = 14, int mergeSize = 2, int maxTokens = 4096,
        float[]? mean = null, float[]? std = null)
    {
        if (patchSize <= 0 || mergeSize <= 0 || maxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(patchSize), "Patch, merge and token limits must be positive.");
        _ = checked(patchSize * mergeSize);
        PatchSize = patchSize;
        MergeSize = mergeSize;
        MaxTokens = maxTokens;
        _mean = CopyStats(mean, false);
        _std = CopyStats(std, true);
    }

    // The 1.5 video tower pools 2 x 2 patches before the regular 2 x 2 merge.
    internal static MuseGlimmerImageProcessor ForVideo(float[]? mean = null, float[]? std = null) =>
        new(14, 4, 256, mean, std);

    private static float[] CopyStats(float[]? values, bool positive)
    {
        if (values is null) return [0.5f, 0.5f, 0.5f];
        if (values.Length != 3 || values.Any(v => !float.IsFinite(v) || (positive && v <= 0)))
            throw new ArgumentException("Expected three finite channel values and positive standard deviations.");
        return (float[])values.Clone();
    }

    /// <summary>Choose the nearest aspect ratio among floor/ceiling token-grid candidates, preferring more tokens on ties.</summary>
    internal (int Width, int Height) ComputeTargetSize(int width, int height)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        int unit = checked(PatchSize * MergeSize);
        double h = (double)height / unit, w = (double)width / unit;
        double ratio = (double)height / width;
        if (h * w > MaxTokens)
        {
            h = Math.Sqrt(MaxTokens / ratio);
            w = h * ratio;
        }
        int[] hs = [(int)Math.Floor(h), (int)Math.Ceiling(h)];
        int[] ws = [(int)Math.Floor(w), (int)Math.Ceiling(w)];
        int bestH = -1, bestW = -1;
        double bestDistance = 0;
        foreach (int y in hs)
            foreach (int x in ws)
            {
                if (y < 1 || x < 1 || (long)y * x > MaxTokens) continue;
                double distance = Math.Abs((double)y / x - ratio);
                if (bestH < 0 || distance < bestDistance ||
                    (distance == bestDistance && (long)y * x > (long)bestH * bestW))
                {
                    bestH = y;
                    bestW = x;
                    bestDistance = distance;
                }
            }
        if (bestH < 0)
        {
            // Extremely thin images can have no floor/ceiling candidate under the cap.
            bestH = Math.Clamp((int)Math.Round(h, MidpointRounding.AwayFromZero), 1, MaxTokens);
            bestW = Math.Clamp((int)Math.Round(w, MidpointRounding.AwayFromZero), 1, MaxTokens / bestH);
        }
        return (checked(bestW * unit), checked(bestH * unit));
    }

    internal int TokenCount(int width, int height)
    {
        int unit = checked(PatchSize * MergeSize);
        if (width <= 0 || height <= 0 || width % unit != 0 || height % unit != 0)
            throw new ArgumentException("Dimensions must be aligned to the merged patch grid.");
        return checked((width / unit) * (height / unit));
    }

    internal (float[] Pixels, int Width, int Height) ProcessFile(string path)
    {
        byte[] rgb = ImageIO.LoadRgb(path, out int width, out int height);
        return Preprocess(rgb, width, height);
    }

    /// <summary>Resize packed RGB24 to the selected grid and return normalized channel-first pixels.</summary>
    internal (float[] Pixels, int Width, int Height) Preprocess(byte[] rgb, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(rgb);
        if (width <= 0 || height <= 0 || (long)width * height * 3 != rgb.LongLength)
            throw new ArgumentException("Invalid RGB24 dimensions or buffer length.", nameof(rgb));
        var (dstW, dstH) = ComputeTargetSize(width, height);
        byte[] resized = MuseGlimmerLanczos.Resize(rgb, width, height, dstW, dstH);
        int plane = checked(dstW * dstH);
        var pixels = new float[checked(3 * plane)];
        Parallel.For(0, dstH, y =>
        {
            for (int x = 0; x < dstW; x++)
            {
                int i = y * dstW + x, src = 3 * i;
                for (int c = 0; c < 3; c++)
                    pixels[c * plane + i] = (resized[src + c] / 255f - _mean[c]) / _std[c];
            }
        });
        return (pixels, dstW, dstH);
    }
}
