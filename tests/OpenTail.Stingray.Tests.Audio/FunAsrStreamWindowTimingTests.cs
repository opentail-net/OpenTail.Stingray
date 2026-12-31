using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.FunASR;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio;

// Item 33 of docs/1-correctness/bugstofix.md: FunASR streaming segments restarted at zero for every window. The windowing is tested through
// FunAsrPipeline.StreamWindowsAsync with a fake transcriber (no model weights): a speech window gives one segment spanning the window, and a silent
// window gives none. Times must follow the stream, including after silent windows, a trailing partial window and a non-16 kHz stream.
public sealed class FunAsrStreamWindowTimingTests
{
    private const float Speech = 0.5f;
    private const float Silence = 0f;

    // A window with speech gives one segment from 0 to its length; a window whose first sample is silence gives no segment (as a window without speech does).
    private static SpeechToTextResult FakeTranscribe(float[] samples, int rate)
    {
        double seconds = (double)samples.Length / rate;
        if (samples[0] == Silence)
            return new SpeechToTextResult(string.Empty, "zh", TimeSpan.FromSeconds(seconds), []);
        var segment = new SpeechSegment { Id = 0, Start = TimeSpan.Zero, End = TimeSpan.FromSeconds(seconds), Text = "w" };
        return new SpeechToTextResult("w", "zh", TimeSpan.FromSeconds(seconds), [segment]);
    }

    // The stream: each block of samples at its own level (speech or silence), delivered in chunks of chunkSize.
    private static async IAsyncEnumerable<ReadOnlyMemory<float>> Stream(IEnumerable<(float Level, int Count)> blocks, int chunkSize)
    {
        foreach (var (level, count) in blocks)
        {
            var samples = Enumerable.Repeat(level, count).ToArray();
            for (int at = 0; at < samples.Length; at += chunkSize)
            {
                yield return samples.AsMemory(at, Math.Min(chunkSize, samples.Length - at));
                await Task.Yield();
            }
        }
    }

    private static async Task<List<SpeechSegment>> Collect(int rate, int windowSamples, IAsyncEnumerable<ReadOnlyMemory<float>> stream)
    {
        var segments = new List<SpeechSegment>();
        await foreach (var segment in FunAsrPipeline.StreamWindowsAsync(stream, rate, windowSamples, samples => FakeTranscribe(samples, rate)))
            segments.Add(segment);
        return segments;
    }

    private static void AssertSegments(IReadOnlyList<SpeechSegment> segments, (double Start, double End)[] expected)
    {
        Assert.Equal(expected.Length, segments.Count);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(i, segments[i].Id);
            Assert.Equal(expected[i].Start, segments[i].Start.TotalSeconds, 6);
            Assert.Equal(expected[i].End, segments[i].End.TotalSeconds, 6);
        }
    }

    [Fact]
    public async Task TwoFullWindowsAndATrailingPartial_FollowTheStreamAt16k()
    {
        // 2 s + 2 s + 0.5 s of speech, in 1000-sample chunks.
        var segments = await Collect(16000, 32000, Stream([(Speech, 32000), (Speech, 32000), (Speech, 8000)], chunkSize: 1000));
        AssertSegments(segments, [(0.0, 2.0), (2.0, 4.0), (4.0, 4.5)]);
    }

    [Fact]
    public async Task ASilentWindow_DoesNotMoveTheLaterSegmentsBackToZero()
    {
        // speech 2 s, silence 2 s (no segment), speech 2 s: the last segment starts at 4 s, not at 2 s.
        var segments = await Collect(16000, 32000, Stream([(Speech, 32000), (Silence, 32000), (Speech, 32000)], chunkSize: 1600));
        AssertSegments(segments, [(0.0, 2.0), (4.0, 6.0)]);
    }

    [Fact]
    public async Task A48kStream_UsesItsOwnRateForTheTimes()
    {
        // 2 s windows at 48 kHz (96000 samples), then a 0.5 s partial: the times are seconds of the stream, not of samples.
        var segments = await Collect(48000, 96000, Stream([(Speech, 96000), (Speech, 96000), (Speech, 24000)], chunkSize: 4800));
        AssertSegments(segments, [(0.0, 2.0), (2.0, 4.0), (4.0, 4.5)]);
    }

    [Fact]
    public async Task AStreamThatEndsOnAWindowBoundary_HasNoEmptyTrailingSegment()
    {
        var segments = await Collect(16000, 16000, Stream([(Speech, 16000), (Speech, 16000)], chunkSize: 4000));
        AssertSegments(segments, [(0.0, 1.0), (1.0, 2.0)]);
    }

    [Fact]
    public async Task ANonPositiveRateOrWindow_IsRefused()
    {
        var stream = Stream([(Speech, 100)], chunkSize: 100);
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await Collect(0, 100, stream));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(async () => await Collect(16000, 0, Stream([(Speech, 100)], chunkSize: 100)));
    }
}
