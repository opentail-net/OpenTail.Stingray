using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsDecodeWindowTests
{
    [Theory]
    [InlineData(20, 3, 8, 12)]
    [InlineData(20, 12, 8, 8)]
    [InlineData(2, 2, 8, 0)]
    [InlineData(20, 4, 0, 16)]
    public void IncludesAllNewFrames(int total, int chunk, int context, int expectedStart)
    {
        Assert.Equal(expectedStart, QwenTtsPipeline.DecodeWindowStart(total, chunk, context));
    }

    [Theory]
    [InlineData(-1, 0, 8)]
    [InlineData(2, -1, 8)]
    [InlineData(2, 3, 8)]
    [InlineData(2, 1, -1)]
    public void RejectsInvalidWindows(int total, int chunk, int context)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => QwenTtsPipeline.DecodeWindowStart(total, chunk, context));
    }
    [Fact]
    public void RealCodecReturnsEveryFrameForLargeChunk()
    {
        string? model = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_BASE");
        string? codec = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_CODEC");
        Assert.SkipUnless(model is not null && File.Exists(model) && codec is not null && File.Exists(codec),
            "Set the Qwen TTS Base and codec paths for the real decode-window check.");
        using var pipeline = QwenTtsPipeline.Load(model!, codec!);
        int[][] frames = Enumerable.Range(0, 12).Select(_ => new int[16]).ToArray();
        float[] chunk = pipeline.DecodeChunk(frames, chunkCount: 12, contextFrames: 8);
        Assert.Equal(12 * 1920, chunk.Length);
        Assert.All(chunk, sample => Assert.True(float.IsFinite(sample)));
    }
}
