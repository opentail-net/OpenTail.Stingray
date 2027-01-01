namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// Cuts a long recording into pieces for Parakeet. The model reads each piece with attention over all of it, so encoder
/// time grows with the square of the length, and Parakeet v3 also emits nothing for whole spans of a long recording
/// (reproduced with CrispASR on the same GGUF, gap repair off, 2026-12-22; CrispASR uses 30 s as its reliable window).
/// A cut is put at the quietest place in the last <see cref="SearchSeconds"/> of a piece, so it does not fall inside a word.
/// Pieces do not overlap, so no word is transcribed twice.
/// </summary>
internal static class ParakeetSplitter
{
    /// <summary>The longest piece; a recording up to this length is read whole.</summary>
    public const int MaxPieceSeconds = 30;

    /// <summary>How far back from the longest piece's end a quiet place is looked for.</summary>
    public const int SearchSeconds = 10;

    /// <summary>A cut never leaves less than this after it.</summary>
    public const int MinTailSeconds = 5;

    private const int SampleRate = 16000;
    private const int EnergyWindow = SampleRate / 5; // 200 ms
    private const int Step = SampleRate / 100;       // 10 ms

    public const int MaxPieceSamples = MaxPieceSeconds * SampleRate;

    /// <summary>
    /// A recording of any length through a recogniser that hears <see cref="MaxPieceSeconds"/> at a time: one segment for each piece, and all their text. Chinese and Japanese pieces join without a space.
    /// </summary>
    public static SpeechToTextResult TranscribeInPieces(float[] pcm16k, SpeechToTextRequest request, string language, Func<float[], (string Text, int[] Tokens)> transcribe)
    {
        var pieces = Split(pcm16k);
        var segments = new List<SpeechSegment>();
        var all = new System.Text.StringBuilder();
        for (int i = 0; i < pieces.Count; i++)
        {
            request.Cancellation.ThrowIfCancellationRequested();
            var (start, length) = pieces[i];
            var (text, tokens) = transcribe(pieces.Count == 1 ? pcm16k : pcm16k.AsSpan(start, length).ToArray());
            if (text.Length > 0)
            {
                if (all.Length > 0 && all[^1] < '\u2E80') all.Append(' ');
                all.Append(text);
                segments.Add(new() { Id = segments.Count, Start = TimeSpan.FromSeconds((double)start / SampleRate), End = TimeSpan.FromSeconds((double)(start + length) / SampleRate), Text = text, Tokens = tokens });
            }
            if (pieces.Count > 1) request.Progress?.Invoke(i + 1, pieces.Count);
            SpentMemory.Release();
        }
        return new(all.ToString(), language, TimeSpan.FromSeconds((double)pcm16k.Length / SampleRate), segments);
    }

    /// <summary>Consecutive (start, length) pieces of 16 kHz audio that cover every sample exactly once.</summary>
    public static List<(int Start, int Length)> Split(ReadOnlySpan<float> pcm)
    {
        var pieces = new List<(int, int)>();
        int start = 0;
        while (pcm.Length - start > MaxPieceSamples)
        {
            int latest = Math.Min(start + MaxPieceSamples, pcm.Length - MinTailSeconds * SampleRate);
            int earliest = start + MaxPieceSamples - SearchSeconds * SampleRate;
            int cut = QuietestPlace(pcm, earliest, latest);
            pieces.Add((start, cut - start));
            start = cut;
        }
        pieces.Add((start, pcm.Length - start));
        return pieces;
    }

    /// <summary>The position in [earliest, latest] with the least energy around it; the latest one when several are equal.</summary>
    private static int QuietestPlace(ReadOnlySpan<float> pcm, int earliest, int latest)
    {
        int best = latest;
        float bestEnergy = float.PositiveInfinity;
        for (int at = latest; at >= earliest; at -= Step)
        {
            int from = Math.Max(0, at - EnergyWindow / 2);
            var window = pcm[from..Math.Min(pcm.Length, at + EnergyWindow / 2)];
            float energy = System.Numerics.Tensors.TensorPrimitives.SumOfSquares(window) / window.Length;
            if (energy < bestEnergy) (best, bestEnergy) = (at, energy);
        }
        return best;
    }
}
