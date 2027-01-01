using OpenTail.Stingray.Audio.Nemotron3Diar;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Nemotron 3 Diarization rules that need no checkpoint: the speaker memory and the turns.</summary>
public sealed class Nemotron3DiarFastTests
{
    // ---- Speaker memory ------------------------------------------------------------------------------------------

    /// <summary>
    /// Two speakers, 2-wide embeddings, a cache of 4 frames, a FIFO of 2, an update every 3 frames. Window 2 overfills the
    /// cache to 6 frames, so the compression runs. Its scores were worked out by hand from the reference formula
    /// (log-odds with the 0.25 floor, the -inf for activity at or below 0.5, the best frame of each speaker boosted by
    /// -log(0.5), the silence slot ranked first). Kept: cache frame 5 and cache frame 1, with a silence slot after each
    /// speaker's last real frame, in speaker-major order.
    /// </summary>
    [Fact]
    public void SpeakerMemoryCompressesToHighestScoringFramesInSpeakerOrder()
    {
        var config = new Nemotron3DiarStreamingConfig
        {
            SpkcacheLen = 4,
            FifoLen = 2,
            SpkcacheUpdatePeriod = 3,
            SpkcacheSilFramesPerSpeaker = 1,
            ScoresBoostLatest = 0F,
        };
        var memory = new Nemotron3DiarSpeakerMemory(config, speakers: 2, embeddingDim: 2, silenceEmbedding: [9F, 9F]);

        // Window 1: no cache yet; three frames arrive and the FIFO moves all three to the cache (3 frames, no compression).
        memory.Update([1F, 0F, 2F, 0F, 3F, 0F], windowFrames: 3, probabilities: new float[6], leftContext: 0, rightContext: 0);
        Assert.Equal(3, memory.CacheFrames);
        Assert.Equal(0, memory.FifoFrames);

        // Window 2: the cache rows (0..2) and the chunk rows (3..5) carry the activity of the six packed frames.
        float[] probabilities =
        [
            0.9F, 0.1F,
            0.1F, 0.9F,
            0.8F, 0.2F,
            0.6F, 0.3F,
            0.2F, 0.7F,
            0.95F, 0.05F,
        ];
        memory.Update([4F, 0F, 5F, 0F, 6F, 0F], windowFrames: 3, probabilities, leftContext: 0, rightContext: 0);

        Assert.Equal(4, memory.CacheFrames);
        Assert.Equal(0, memory.FifoFrames);
        float[] expected = [6F, 0F, 9F, 9F, 2F, 0F, 9F, 9F];
        Assert.Equal(expected, memory.CacheEmbeddings.ToArray());
    }

    [Fact]
    public void SpeakerMemoryKeepsOnlyTheCentralFramesOfAChunk()
    {
        var config = new Nemotron3DiarStreamingConfig { SpkcacheLen = 16, FifoLen = 10, SpkcacheUpdatePeriod = 4 };
        var memory = new Nemotron3DiarSpeakerMemory(config, speakers: 2, embeddingDim: 2, silenceEmbedding: [9F, 9F]);

        // One left and one right context frame around three central frames; the FIFO is not full, so nothing moves.
        float[] chunk = [0F, 0F, 1F, 0F, 2F, 0F, 3F, 0F, 0F, 0F];
        memory.Update(chunk, windowFrames: 5, new float[10], leftContext: 1, rightContext: 1);

        Assert.Equal(0, memory.CacheFrames);
        Assert.Equal(3, memory.FifoFrames);
        Assert.Equal(new float[] { 1F, 0F, 2F, 0F, 3F, 0F }, memory.FifoEmbeddings.ToArray());
    }

    [Fact]
    public void SpeakerMemoryRejectsAMismatchedSilenceEmbedding()
    {
        var config = new Nemotron3DiarStreamingConfig();
        Assert.Throws<ArgumentException>(() => new Nemotron3DiarSpeakerMemory(config, 8, 512, new float[511]));
    }

    // ---- Turns ----------------------------------------------------------------------------------------------------

    /// <summary>Frame-major [frames, 2] timeline: speaker 0 talks at frames 0-1, 3-5 and 7-9; speaker 1 at 1-2 and at frame 5 only at 0.5.</summary>
    private static float[] TwoSpeakerTimeline()
    {
        float[] speaker0 = [0.9F, 0.9F, 0.1F, 0.6F, 0.6F, 0.6F, 0.4F, 0.9F, 0.9F, 0.9F];
        float[] speaker1 = [0.1F, 0.8F, 0.8F, 0.1F, 0.1F, 0.5F, 0.1F, 0.1F, 0.1F, 0.1F];
        var timeline = new float[speaker0.Length * 2];
        for (int frame = 0; frame < speaker0.Length; frame++)
        {
            timeline[frame * 2] = speaker0[frame];
            timeline[frame * 2 + 1] = speaker1[frame];
        }
        return timeline;
    }

    private static (int Speaker, int Start, int End)[] AsTuples(IReadOnlyList<Nemotron3DiarFrameTurn> turns) =>
        turns.Select(turn => (turn.Speaker, turn.StartFrame, turn.EndFrame)).ToArray();

    [Fact]
    public void TurnsUseTheThresholdAndCloseAnOpenTurnAtTheEnd()
    {
        float[] timeline = TwoSpeakerTimeline();
        var turns = Nemotron3DiarTurns.Decode(timeline, frames: 10, speakers: 2);

        // Speaker 1's 0.5 at frame 5 counts as active (>= 0.5); speaker 0's 0.4 at frame 6 ends its turn.
        Assert.Equal(
            new (int, int, int)[] { (0, 0, 2), (1, 1, 3), (0, 3, 6), (1, 5, 6), (0, 7, 10) },
            AsTuples(turns));
    }

    [Fact]
    public void TurnsAboveAHigherThresholdDropTheWeakerFrames()
    {
        var turns = Nemotron3DiarTurns.Decode(TwoSpeakerTimeline(), frames: 10, speakers: 2, threshold: 0.75F);
        Assert.Equal(new (int, int, int)[] { (0, 0, 2), (1, 1, 3), (0, 7, 10) }, AsTuples(turns));
    }

    [Fact]
    public void TurnsPadBothSidesAndClipToTheTimeline()
    {
        var turns = Nemotron3DiarTurns.Decode(TwoSpeakerTimeline(), frames: 10, speakers: 2, padFrames: 1);

        // [0,2) grows to [0,3) and [7,10) to [6,10), clipped at the end; the neighbours of each turn stay separate.
        Assert.Equal(
            new (int, int, int)[] { (0, 0, 3), (1, 0, 4), (0, 2, 7), (1, 4, 7), (0, 6, 10) },
            AsTuples(turns));
    }

    [Fact]
    public void TurnsShorterThanTheMinimumAfterPaddingAreDropped()
    {
        var turns = Nemotron3DiarTurns.Decode(TwoSpeakerTimeline(), frames: 10, speakers: 2, minFrames: 3);
        Assert.Equal(new (int, int, int)[] { (0, 3, 6), (0, 7, 10) }, AsTuples(turns));
    }

    [Fact]
    public void TurnsAreOrderedByStartThenSpeaker()
    {
        var turns = Nemotron3DiarTurns.Decode(TwoSpeakerTimeline(), frames: 10, speakers: 2);
        Assert.Equal(turns.OrderBy(turn => turn.StartFrame).ThenBy(turn => turn.Speaker), turns);
    }

    [Fact]
    public void SilentTimelineGivesNoTurns()
    {
        Assert.Empty(Nemotron3DiarTurns.Decode(new float[0], frames: 0, speakers: 8));
        Assert.Empty(Nemotron3DiarTurns.Decode(new float[80], frames: 10, speakers: 8, threshold: 0.5F));
    }
}
