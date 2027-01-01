namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// Cuts a long recording into pieces of at most 35 seconds, each cut at the quietest place near its end: the same planner the
/// reference uses, with the same 80000-sample search and 1600-sample energy window.
/// </summary>
internal static class CohereTranscribeChunking
{
    public const int ChunkSamples = 35 * CohereTranscribeConfig.SampleRate;
    public const int BoundaryContextSamples = 80000;
    public const int MinEnergyWindowSamples = 1600;
    /// <summary>The shortest piece the model takes: 20 ms.</summary>
    public const int MinPieceSamples = 320;

    /// <summary>Half-open sample ranges covering the whole recording, in order.</summary>
    public static List<(int Start, int End)> Plan(ReadOnlySpan<float> mono) => Plan(mono, ChunkSamples, Math.Min(BoundaryContextSamples, ChunkSamples / 2), MinEnergyWindowSamples);

    /// <summary>The planner with its sizes given, for tests and for the reference's option values.</summary>
    public static List<(int Start, int End)> Plan(ReadOnlySpan<float> mono, int chunkSamples, int boundaryContext, int minEnergyWindow)
    {
        int total = mono.Length;
        if (total <= 0) throw new ArgumentException("The recording is empty.", nameof(mono));
        var chunks = new List<(int Start, int End)>();
        int index = 0;
        while (index < total)
        {
            if (index + chunkSamples >= total)
            {
                chunks.Add((index, total));
                break;
            }
            int searchStart = Math.Max(index, index + chunkSamples - boundaryContext);
            int searchEnd = Math.Min(index + chunkSamples, total);
            int split = index + chunkSamples;
            if (searchEnd > searchStart)
            {
                if (searchEnd - searchStart <= minEnergyWindow)
                {
                    split = (searchStart + searchEnd) / 2;
                }
                else
                {
                    float minEnergy = float.PositiveInfinity;
                    int upper = searchEnd - searchStart - minEnergyWindow;
                    for (int i = 0; i < upper; i += minEnergyWindow)
                    {
                        double sum = 0;
                        for (int j = 0; j < minEnergyWindow; j++)
                        {
                            double value = mono[searchStart + i + j];
                            sum += value * value;
                        }
                        float energy = MathF.Sqrt((float)(sum / minEnergyWindow));
                        if (energy < minEnergy)
                        {
                            minEnergy = energy;
                            split = searchStart + i;
                        }
                    }
                }
            }
            split = Math.Max(index + 1, Math.Min(split, total));
            chunks.Add((index, split));
            index = split;
        }
        return chunks;
    }

    /// <summary>
    /// A final piece shorter than 20 ms takes its missing samples from the piece before it, so that every piece is decodable.
    /// Throws when the piece before would be too short to give them.
    /// </summary>
    public static void MergeShortTail(List<(int Start, int End)> chunks)
    {
        if (chunks.Count < 2) return;
        var tail = chunks[^1];
        int length = tail.End - tail.Start;
        if (length >= MinPieceSamples) return;
        int transfer = MinPieceSamples - length;
        var previous = chunks[^2];
        if (previous.End - previous.Start - transfer < MinPieceSamples)
            throw new InvalidDataException("The pieces of this recording would be shorter than 20 ms.");
        chunks[^2] = (previous.Start, previous.End - transfer);
        chunks[^1] = (tail.Start - transfer, tail.End);
    }
}
