// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Adapted from TensorSharp Lfm3VisionLayout.cs and Lfm3AudioPrompt.cs under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.

namespace OpenTail.Stingray.Vision;

internal enum Lfm3VideoPieceKind { Marker, Text, VisionRows, AudioRows }

/// <summary>A prompt token marker, text label, or slice of a projected media block.</summary>
internal readonly record struct Lfm3VideoPiece(
    Lfm3VideoPieceKind Kind, string? Text, int Group, int RowStart, int RowCount);

/// <summary>Ordered video prompt pieces, including outer vision markers and optional soundtrack slices.</summary>
internal static class Lfm3VideoLayout
{
    internal const string VisionStart = "<|vision_start|>";
    internal const string VisionEnd = "<|vision_end|>";

    /// <summary>
    /// Each temporal pair contributes a timestamp, a marked visual block and then its bare audio rows.
    /// The outer markers already exist in the chat template when replacing a video placeholder.
    /// </summary>
    internal static IReadOnlyList<Lfm3VideoPiece> Build(Lfm3VideoPlan plan,
        IReadOnlyList<Lfm3SoundtrackPiece>? soundtrack = null, bool inner = false)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var audio = new Dictionary<int, Lfm3SoundtrackPiece>();
        int nextRow = 0, previousGroup = -1;
        if (soundtrack is not null)
        {
            foreach (var piece in soundtrack)
            {
                if (piece.Group <= previousGroup || piece.Group >= plan.Groups.Count ||
                    piece.RowStart != nextRow || piece.RowCount < 0 || piece.SampleStart < 0 ||
                    piece.SampleEnd <= piece.SampleStart)
                    throw new ArgumentException("Soundtrack pieces must have ordered groups and contiguous rows.", nameof(soundtrack));
                audio.Add(piece.Group, piece);
                previousGroup = piece.Group;
                nextRow = checked(nextRow + piece.RowCount);
            }
        }
        var result = new List<Lfm3VideoPiece>();
        void Marker(string text) => result.Add(new(Lfm3VideoPieceKind.Marker, text, -1, 0, 0));
        if (!inner) Marker(VisionStart);
        for (int g = 0; g < plan.Groups.Count; g++)
        {
            result.Add(new(Lfm3VideoPieceKind.Text, plan.Groups[g].Label, -1, 0, 0));
            Marker(VisionStart);
            result.Add(new(Lfm3VideoPieceKind.VisionRows, null, g, 0, plan.RowsPerGroup));
            Marker(VisionEnd);
            if (audio.TryGetValue(g, out var piece) && piece.RowCount > 0)
                result.Add(new(Lfm3VideoPieceKind.AudioRows, null, g, piece.RowStart, piece.RowCount));
        }
        if (!inner) Marker(VisionEnd);
        return result;
    }
}
