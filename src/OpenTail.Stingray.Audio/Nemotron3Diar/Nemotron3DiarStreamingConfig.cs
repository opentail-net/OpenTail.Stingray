namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>
/// The streaming geometry of Nemotron 3 Diarization, in 80 ms encoder frames where a count is a length, and the
/// thresholds and boosts of the speaker memory. The defaults are the reference's struct defaults.
/// </summary>
internal sealed record Nemotron3DiarStreamingConfig
{
    public int SpkcacheLen { get; init; } = 264;
    public int FifoLen { get; init; }
    public int ChunkLen { get; init; } = 264;
    public int ChunkLeftContext { get; init; }
    public int ChunkRightContext { get; init; }
    public int SpkcacheUpdatePeriod { get; init; } = 188;
    public int SpkcacheSilFramesPerSpeaker { get; init; } = 1;
    public float PredScoreThreshold { get; init; } = 0.25F;
    public float ScoresBoostLatest { get; init; } = 0.05F;
    public float StrongBoostRate { get; init; } = 0.75F;
    public float WeakBoostRate { get; init; } = 1.5F;
    public float MinPosScoresRate { get; init; } = 0.5F;
    public int MaxIndex { get; init; } = 99999;

    /// <summary>
    /// The geometry of the default latency profile (<c>very_high</c>): the model's own thresholds and left context, with the
    /// cache, FIFO, chunk and update period the reference sets for it. Offline runs use this profile.
    /// </summary>
    public Nemotron3DiarStreamingConfig ForVeryHighProfile() => this with
    {
        SpkcacheLen = 264,
        FifoLen = 40,
        ChunkLen = 340,
        ChunkRightContext = 40,
        SpkcacheUpdatePeriod = 300,
    };
}
