// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp Lfm3Video.cs under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Globalization;
using System.Numerics;

namespace OpenTail.Stingray.Vision;

/// <summary>A temporal patch's frame indices in the sampled frame list and its timestamp.</summary>
internal readonly record struct Lfm3VideoGroup(int First, int Second, double Seconds)
{
    internal string Label => Lfm3VideoPlan.FormatTimestamp(Seconds);
}

/// <summary>Sampling, shared resize dimensions and temporal pairs for an LFM3 video.</summary>
internal sealed class Lfm3VideoPlan
{
    internal const int MaxOmniFrames = 384;
    internal int SourceFrames { get; }
    internal double SourceFps { get; }
    internal int[] FrameIndices { get; }
    internal int Width { get; }
    internal int Height { get; }
    internal IReadOnlyList<Lfm3VideoGroup> Groups { get; }
    internal int RowsPerGroup => Lfm3ImageProcessor.TokenCount(Width, Height);
    internal int RowCount => checked(RowsPerGroup * Groups.Count);

    private Lfm3VideoPlan(int sourceFrames, double sourceFps, int[] indices, int width, int height,
        IReadOnlyList<Lfm3VideoGroup> groups)
    {
        SourceFrames = sourceFrames;
        SourceFps = sourceFps;
        FrameIndices = indices;
        Width = width;
        Height = height;
        Groups = groups;
    }

    /// <summary>Sample at two frames per second, bounded to the available frames and the Omni limit.</summary>
    internal static Lfm3VideoPlan Create(int sourceFrames, double fps, int width, int height, int maxFrames = MaxOmniFrames)
    {
        if (sourceFrames < 1 || !double.IsFinite(fps) || fps <= 0 || maxFrames < 4)
            throw new ArgumentOutOfRangeException(nameof(sourceFrames), "Invalid video frame count, rate or limit.");
        int count = Math.Min(sourceFrames, (int)Math.Clamp(Math.Truncate(sourceFrames / fps * 2), 4, maxFrames));
        var indices = new int[count];
        double step = count > 1 ? (double)(sourceFrames - 1) / (count - 1) : 0;
        for (int i = 0; i < count; i++) indices[i] = (int)Math.Round(i * step, MidpointRounding.ToEven);
        double clock = Math.Round(fps, 6, MidpointRounding.ToEven);
        if (clock <= 0) throw new ArgumentOutOfRangeException(nameof(fps));
        var groups = new List<Lfm3VideoGroup>((count + 1) / 2);
        for (int i = 0; i < count; i += 2)
        {
            int j = Math.Min(i + 1, count - 1);
            groups.Add(new(i, j, ((double)indices[i] + indices[j]) / (2 * clock)));
        }
        var size = Lfm3ImageProcessor.SmartResizeVideo(count, width, height);
        return new(sourceFrames, fps, indices, size.Width, size.Height, groups);
    }

    /// <summary>Plan already sampled frames, optionally keeping distant frames in separate patches.</summary>
    internal static Lfm3VideoPlan FromTimestamps(int width, int height, IReadOnlyList<double> seconds,
        double maxPairGap = double.PositiveInfinity)
    {
        ArgumentNullException.ThrowIfNull(seconds);
        if (seconds.Count == 0 || double.IsNaN(maxPairGap) || maxPairGap < 0)
            throw new ArgumentException("Invalid frame timestamps or pairing gap.");
        for (int i = 0; i < seconds.Count; i++)
            if (!double.IsFinite(seconds[i]) || seconds[i] < 0 || (i > 0 && seconds[i] < seconds[i - 1]))
                throw new ArgumentException("Frame timestamps must be finite, nonnegative and ordered.", nameof(seconds));
        var groups = new List<Lfm3VideoGroup>();
        for (int i = 0; i < seconds.Count;)
        {
            int j = i + 1 < seconds.Count && seconds[i + 1] - seconds[i] <= maxPairGap ? i + 1 : i;
            groups.Add(new(i, j, seconds[i] + (seconds[j] - seconds[i]) / 2));
            i = j + 1;
        }
        var size = Lfm3ImageProcessor.SmartResizeVideo(seconds.Count, width, height);
        return new(seconds.Count, 0, Enumerable.Range(0, seconds.Count).ToArray(), size.Width, size.Height, groups);
    }

    /// <summary>Format the exact binary timestamp to one decimal, using ties-to-even.</summary>
    internal static string FormatTimestamp(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < 0) throw new ArgumentOutOfRangeException(nameof(seconds));
        long bits = BitConverter.DoubleToInt64Bits(seconds);
        int exponent = (int)((bits >> 52) & 0x7ff);
        long mantissa = bits & 0xfffffffffffffL;
        if (exponent == 0) exponent++;
        else mantissa |= 1L << 52;
        exponent -= 1075;
        BigInteger tenths;
        if (exponent >= 0) tenths = (new BigInteger(mantissa) * 10) << exponent;
        else
        {
            BigInteger denominator = BigInteger.One << -exponent;
            tenths = BigInteger.DivRem(new BigInteger(mantissa) * 10, denominator, out BigInteger remainder);
            int comparison = (remainder * 2).CompareTo(denominator);
            if (comparison > 0 || (comparison == 0 && !tenths.IsEven)) tenths++;
        }
        BigInteger whole = BigInteger.DivRem(tenths, 10, out BigInteger fraction);
        return "<" + whole.ToString(CultureInfo.InvariantCulture) + "." + fraction.ToString(CultureInfo.InvariantCulture) + " seconds>";
    }
}

/// <summary>Rows of the encoded soundtrack following one visual group.</summary>
internal readonly record struct Lfm3SoundtrackPiece(int Group, long SampleStart, long SampleEnd, int RowStart, int RowCount);

/// <summary>Partition a once-encoded soundtrack on the video group's source clock.</summary>
internal static class Lfm3SoundtrackLayout
{
    internal static IReadOnlyList<Lfm3SoundtrackPiece> Split(Lfm3VideoPlan plan, long samples, out long trimmedSamples)
    {
        ArgumentNullException.ThrowIfNull(plan);
        if (plan.SourceFps <= 0 || samples < 0) throw new ArgumentException("A source clock and nonnegative sample count are required.");
        const int rate = 16000, samplesPerRow = 1280;
        long duration = checked((long)Math.Round(plan.SourceFrames / plan.SourceFps * rate, MidpointRounding.ToEven));
        trimmedSamples = Math.Min(samples, duration);
        if (trimmedSamples == 0) return [];
        long total = trimmedSamples;
        int melFrames = total <= 400 ? 1 : checked((int)(1 + (total - 400 + 159) / 160));
        int rows = checked((melFrames + 7) / 8);
        long Start(int g) => Math.Min(total, checked((long)Math.Round(
            plan.FrameIndices[plan.Groups[g].First] / plan.SourceFps * rate, MidpointRounding.ToEven)));
        var pieces = new List<Lfm3SoundtrackPiece>();
        long seen = 0;
        int assigned = 0;
        for (int g = 0; g < plan.Groups.Count; g++)
        {
            long begin = g == 0 ? 0 : Start(g);
            long end = g + 1 == plan.Groups.Count ? total : Start(g + 1);
            if (begin >= end) continue;
            seen += end - begin;
            int rowEnd = end == total ? rows : (int)Math.Clamp(Math.Round(seen / (double)samplesPerRow, MidpointRounding.ToEven), assigned, rows);
            pieces.Add(new(g, begin, end, assigned, rowEnd - assigned));
            assigned = rowEnd;
        }
        return pieces;
    }
}
