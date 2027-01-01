using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class VibeVoiceAsrSpeakerTests
{
    [Theory]
    [InlineData("\n Speaker 0:Good morning.\n Speaker 1: Hello.", "A=Good morning.|B=Hello.")]
    [InlineData(" and the nets are dry.", "=and the nets are dry.")]
    [InlineData(" and dry.\nSpeaker 2:Yes.", "=and dry.|C=Yes.")]
    [InlineData("\n Speaker 0:", "A=")] // the words come with the next piece
    [InlineData("The speaker 3 of them like is loud.", "=The speaker 3 of them like is loud.")]
    [InlineData(" \n", "")]
    public void TheModelsLabels_BecomeSpeakers(string text, string expected) =>
        Assert.Equal(expected, string.Join('|', VibeVoiceAsrPipeline.BySpeaker(text).Select(part => $"{part.Speaker}={part.Text}")));
}

/// <summary>The recognisers on their own files and real recordings (STINGRAY_RUN_HEAVY_TESTS=1).</summary>
public sealed class VibeVoiceAsrPipelineTests : HeavyTestBase
{
    private const string Model = "vibevoice-asr-streaming-1.5b-q8_0.gguf", BitNet = "vibevoice-asr-bitnet-both-q5.gguf", Large = "vibevoice-asr-q8_0.gguf";
    private const string Clips = "examples/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-000";

    [Fact]
    public async Task ARecording_IsWrittenDown_WholeAndWhileItIsSpoken()
    {
        string? model = AudioTestPaths.FindModelFile(Model), first = AudioTestPaths.FindRepoOrModel(Clips + "0.wav"), second = AudioTestPaths.FindRepoOrModel(Clips + "1.wav");
        Assert.SkipUnless(model is not null && first is not null && second is not null, $"{Model} or the LibriSpeech clips are not on this PC");
        using var pipeline = VibeVoiceAsrPipeline.Load(model!);
        var (samples, rate, _) = WavReader.ReadWav(first!);
        float[] sound = [.. samples, .. WavReader.ReadWav(second!).Samples];
        string said = string.Join(' ', new[] { first!, second! }.Select(wav => File.ReadAllText(Path.ChangeExtension(wav, ".txt"))));

        var whole = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = sound, SampleRate = rate });

        Assert.InRange(WordsOff(said, whole.Text), 0, Words(said).Length / 8);
        Assert.True(whole.Segments.Count > 1);
        Assert.All(whole.Segments, segment => Assert.Equal("A", segment.Speaker)); // one reader
        Assert.True(whole.Segments[^1].End <= whole.Duration);

        var live = new List<SpeechSegment>();
        await foreach (var segment in pipeline.TranscribeStreamAsync(Parts(sound, rate / 3), new SpeechToTextRequest { AudioSamples = [], SampleRate = rate }, TestContext.Current.CancellationToken)) live.Add(segment);
        Assert.InRange(WordsOff(said, string.Join(' ', live.Select(segment => segment.Text))), 0, Words(said).Length / 8);
        Assert.Equal(whole.Segments[^1].Start.TotalSeconds, live[^1].Start.TotalSeconds, 1);
    }

    /// <summary>71 s: longer than the model is given at once. Of a recording that is too long for it, it writes a few sentences and ends.</summary>
    [Fact]
    public void BitNet_WritesARecordingDown_InPiecesWhenItIsLong()
    {
        string? model = AudioTestPaths.FindModelFile(BitNet), first = AudioTestPaths.FindRepoOrModel(Clips + "0.wav"), second = AudioTestPaths.FindRepoOrModel(Clips + "1.wav");
        Assert.SkipUnless(model is not null && first is not null && second is not null, $"{BitNet} or the LibriSpeech clips are not on this PC");
        using var pipeline = VibeVoiceAsrPipeline.Load(model!);
        var (samples, rate, _) = WavReader.ReadWav(first!);
        float[] both = [.. samples, .. WavReader.ReadWav(second!).Samples], sound = [.. both, .. both, .. both, .. both];
        string said = string.Join(' ', Enumerable.Repeat(File.ReadAllText(Path.ChangeExtension(first!, ".txt")) + " " + File.ReadAllText(Path.ChangeExtension(second!, ".txt")), 4));
        var steps = new List<(int, int)>();

        var heard = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = sound, SampleRate = rate, Progress = (done, all) => steps.Add((done, all)) });

        Assert.Equal("VibeVoice-ASR-BitNet", pipeline.Architecture);
        Assert.InRange(WordsOff(said, heard.Text), 0, Words(said).Length / 8);
        Assert.Equal([(1, 2), (2, 2)], steps);
        Assert.Equal(2, heard.Segments.Count); // it gives no times: a piece is a segment
        Assert.Equal(heard.Segments[0].End, heard.Segments[1].Start);
        Assert.Equal(heard.Duration.TotalSeconds, heard.Segments[1].End.TotalSeconds, 2);
    }

    [Fact]
    public void TheLargeModel_GivesEverySentenceItsTimesAndSpeaker()
    {
        string? model = AudioTestPaths.FindModelFile(Large), clip = AudioTestPaths.FindRepoOrModel(Clips + "0.wav");
        Assert.SkipUnless(model is not null && clip is not null, $"{Large} or the LibriSpeech clip is not on this PC");
        using var pipeline = VibeVoiceAsrPipeline.Load(model!);
        var (samples, rate, _) = WavReader.ReadWav(clip!);
        string said = File.ReadAllText(Path.ChangeExtension(clip!, ".txt"));

        var heard = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = rate });

        Assert.Equal("VibeVoice-ASR", pipeline.Architecture);
        Assert.InRange(WordsOff(said, heard.Text), 0, Words(said).Length / 8);
        Assert.NotEmpty(heard.Segments);
        Assert.All(heard.Segments, segment => Assert.True(segment.Speaker == "A" && segment.End > segment.Start && segment.End <= heard.Duration));
    }

    private static async IAsyncEnumerable<ReadOnlyMemory<float>> Parts(float[] sound, int length)
    {
        foreach (float[] part in sound.Chunk(length))
        {
            yield return part;
            await Task.Yield();
        }
    }

    private static string[] Words(string text) => [.. new string([.. text.ToLowerInvariant().Where(c => char.IsLetter(c) || c is ' ')]).Split(' ', StringSplitOptions.RemoveEmptyEntries)];

    /// <summary>How many words have to be changed, added or taken out.</summary>
    private static int WordsOff(string said, string written)
    {
        string[] a = Words(said), b = Words(written);
        int[] row = [.. Enumerable.Range(0, b.Length + 1)];
        for (int i = 1; i <= a.Length; i++)
        {
            int corner = row[0];
            row[0] = i;
            for (int j = 1; j <= b.Length; j++)
                (corner, row[j]) = (row[j], Math.Min(Math.Min(row[j], row[j - 1]) + 1, corner + (a[i - 1] == b[j - 1] ? 0 : 1)));
        }
        return row[^1];
    }
}
