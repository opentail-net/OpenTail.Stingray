using OpenTail.Stingray.Audio.SenseVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Real, first-attempt exercise of the newly-ported SenseVoice-Small CTC ASR pipeline
/// (<see cref="SenseVoicePipeline"/>) against the real local checkpoint
/// (`F:\_models\stt\sensevoice-small.int8.onnx`, resolved via the same absolute-path convention as
/// this session's other "fetched-outside-the-repo" sidecar files) and its real tokens.txt
/// (`F:\_models\stt\sensevoice-small-tokens.txt`, downloaded from
/// `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` on Hugging Face -- confirmed
/// vocab_size=25055 matching the checkpoint's own real ONNX metadata), on the same real
/// LibriSpeech clip used throughout this session's other ASR ports (see
/// `CitrinetAsrRealWeightsTests`/`MarbleNetVadRealWeightsTests`).
/// </summary>
public sealed class SenseVoiceRealWeightsTests
{
    private static string? FindRepoFile(string relPath) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(relPath);


    [Fact]
    public void Transcribe_OnRealLibriSpeechClip_ProducesNonEmptyText()
    {
        string? onnxPath = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("sensevoice-small.int8.onnx");
        Assert.SkipUnless(onnxPath is not null, "sensevoice-small.int8.onnx not found in any model folder");
        string? tokensPath = SenseVoicePipeline.ResolveTokensPath(onnxPath!);
        Assert.SkipUnless(tokensPath is not null, "sensevoice tokens file not found next to the model");

        string? wavPath = FindRepoFile("examples/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav");
        Assert.SkipUnless(wavPath != null, "librispeech reference clip not found");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var pipeline = SenseVoicePipeline.TryLoad(onnxPath!, tokensPath!);
        Assert.NotNull(pipeline);

        var (rawSamples, rawRate, rawChannels) = WavReader.ReadWav(wavPath!);
        Assert.Equal(1, rawChannels);
        var waveform = rawRate == 16000
            ? rawSamples
            : AudioResampler.Resample(rawSamples, rawRate, 16000, channels: 1, ResampleQuality.BestQuality);

        var result = pipeline!.Transcribe(waveform);
        sw.Stop();

        Console.WriteLine($"[SenseVoice] {sw.ElapsedMilliseconds}ms");
        Console.WriteLine($"[SenseVoice] lang={result.Language} emotion={result.Emotion} event={result.Event}");
        Console.WriteLine($"[SenseVoice] transcript='{result.Text}'");

        Assert.False(string.IsNullOrWhiteSpace(result.Text));
    }

    /// <summary>The <see cref="ISpeechToTextPipeline"/> path <c>stingray stt -m sensevoice</c> uses (docs/103 item 5):
    /// exact LibriSpeech reference transcript, case-insensitive, and the detected language tag.</summary>
    [Fact]
    public void SpeechToTextPipeline_OnRealLibriSpeechClip_MatchesReferenceTranscript()
    {
        string? onnxPath = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("sensevoice-small.int8.onnx");
        Assert.SkipUnless(onnxPath is not null, "sensevoice-small.int8.onnx not found in any model folder");
        string? tokensPath = SenseVoicePipeline.ResolveTokensPath(onnxPath!);
        Assert.SkipUnless(tokensPath is not null, "sensevoice tokens file not found next to the model");
        string? wavPath = FindRepoFile("examples/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav");
        Assert.SkipUnless(wavPath != null, "librispeech reference clip not found");

        using ISpeechToTextPipeline pipeline = SenseVoicePipeline.TryLoad(onnxPath!, tokensPath!)!;
        var (samples, rate, _) = WavReader.ReadWav(wavPath!);
        var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = rate });

        string reference = File.ReadAllText(Path.ChangeExtension(wavPath!, ".txt")).Trim();
        Console.WriteLine($"[SenseVoice stt] lang={result.Language} '{result.Text}' vs '{reference}'");
        Assert.Equal(reference, result.Text, ignoreCase: true);
        Assert.Equal("en", result.Language);
        Assert.Single(result.Segments);
    }
}
