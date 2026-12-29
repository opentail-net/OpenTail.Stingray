// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp MuseVideoFrames and QwenVideoFrames under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Globalization;

namespace OpenTail.Stingray.Vision;

/// <summary>Host-side sampling and prompt layout for Muse-Glimmer 1.5 temporal patches.</summary>
internal static class MuseVideoFrames
{
    internal const string ImagePlaceholder = "<|patch|>";
    internal const string VideoPlaceholder = "<|video|>";
    internal const string VideoStart = "<|vid_start|>";
    internal const string VideoEnd = "<|vid_end|>";
    internal const string FrameSeparator = "<|vid_frame_separator|>";
    internal const double MaxPairedFrameGapSeconds = 0.575;
    internal const int MaxFrames = 600;

    /// <summary>Indices refer to the input frame list. A repeated index fills an incomplete temporal patch.</summary>
    internal readonly record struct Group(int First, int Second, double Seconds);
    internal sealed record Item(int ImageIndex, IReadOnlyList<Group>? Groups)
    {
        internal bool IsVideo => Groups is not null;
    }
    internal sealed record SampledClip(int[] FrameIndices, IReadOnlyList<Group> Groups);

    /// <summary>
    /// Group already sampled frames in prompt order. Untimed frames are still images. A time
    /// that does not increase starts a new clip. Distant frames each fill their own patch.
    /// </summary>
    internal static IReadOnlyList<Item> Layout(int imageCount, IReadOnlyList<double?>? timestamps)
    {
        if (imageCount < 0) throw new ArgumentOutOfRangeException(nameof(imageCount));
        var items = new List<Item>();
        bool timed = timestamps is not null && timestamps.Count == imageCount;
        int i = 0;
        while (i < imageCount)
        {
            if (!timed || timestamps![i] is not double first)
            {
                items.Add(new(i++, null));
                continue;
            }
            ValidateTime(first);
            int end = i + 1;
            while (end < imageCount && timestamps[end] is double next && next > timestamps[end - 1]!.Value)
            {
                ValidateTime(next);
                end++;
            }
            var groups = new List<Group>();
            for (int f = i; f < end;)
            {
                double t = timestamps[f]!.Value;
                int second = f + 1 < end && timestamps[f + 1]!.Value - t <= MaxPairedFrameGapSeconds ? f + 1 : f;
                groups.Add(new(f, second, t));
                f = second + 1;
            }
            items.Add(new(-1, groups));
            i = end;
        }
        return items;
    }

    /// <summary>
    /// Select an even number of source frames at approximately 2 fps, spread over the clip.
    /// Uses the float32 linspace and truncation of llama.cpp's Muse-Glimmer video helper.
    /// The resulting groups index the sampled list, and always pair adjacent samples.
    /// </summary>
    internal static SampledClip Sample(int sourceFrames, double sourceFps)
    {
        float fps = (float)sourceFps;
        if (sourceFrames < 1 || !float.IsFinite(fps) || fps <= 0)
            throw new ArgumentOutOfRangeException(nameof(sourceFrames), "A positive frame count and rate are required.");
        int n = (int)Math.Min(Math.Min((double)sourceFrames * 2 / fps, MaxFrames), sourceFrames);
        n = Math.Min(Math.Max(2, n / 2 * 2), sourceFrames);
        int last = sourceFrames - 1;
        float step = n > 1 ? (float)last / (n - 1) : 0;
        var indices = new int[n];
        for (int i = 0; i < n - 1; i++)
            indices[i] = i < n / 2 ? (int)(i * step) : (int)MathF.FusedMultiplyAdd(-step, n - 1 - i, last);
        indices[^1] = last;
        var groups = new List<Group>((n + 1) / 2);
        for (int i = 0; i < n; i += 2)
            groups.Add(new(i, Math.Min(i + 1, n - 1), (double)indices[i] / fps));
        return new(indices, groups);
    }

    /// <summary>The first frame's source time labels a temporal patch.</summary>
    internal static string TimeLabel(double seconds)
    {
        ValidateTime(seconds);
        return "Time: " + seconds.ToString("F1", CultureInfo.InvariantCulture) + "s";
    }

    private static void ValidateTime(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < 0)
            throw new ArgumentOutOfRangeException(nameof(seconds), "Frame times must be finite and nonnegative.");
    }

    internal enum PieceKind { Marker, Text, VisionRows }
    internal readonly record struct Piece(PieceKind Kind, string? Text, int Group);

    /// <summary>Whole-clip delimiters surround labels and rows; there are no per-pair image delimiters.</summary>
    internal static IReadOnlyList<Piece> Prompt(IReadOnlyList<Group> groups)
    {
        ArgumentNullException.ThrowIfNull(groups);
        if (groups.Count == 0) throw new ArgumentException("A clip must have at least one temporal patch.", nameof(groups));
        var pieces = new List<Piece>();
        pieces.Add(new(PieceKind.Marker, VideoStart, -1));
        for (int i = 0; i < groups.Count; i++)
        {
            if (groups[i].First < 0 || groups[i].Second < groups[i].First)
                throw new ArgumentException("Invalid temporal patch indices.", nameof(groups));
            if (i > 0) pieces.Add(new(PieceKind.Marker, FrameSeparator, -1));
            pieces.Add(new(PieceKind.Text, TimeLabel(groups[i].Seconds), -1));
            pieces.Add(new(PieceKind.VisionRows, null, i));
        }
        pieces.Add(new(PieceKind.Marker, VideoEnd, -1));
        return pieces;
    }
}
