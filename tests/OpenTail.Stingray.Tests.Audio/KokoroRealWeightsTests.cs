
namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class KokoroRealWeightsTests : HeavyTestBase
{
    private static string? FindModelPath(string fileName) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(fileName);

    [Fact]
    public void Kokoro_RealGgufModelAndVoice_SynthesizesAudioWaveform()
    {
        string? modelPath = FindModelPath("kokoro-82m-q8_0.gguf");
        string? voicePath = FindModelPath("kokoro-voice-af_heart.gguf");

        if (modelPath is null) Assert.Skip("modelPath not found (checkpoint or fixture missing).");

        using var model = KokoroModel.Load(modelPath, voicePath);
        using var pipeline = new KokoroPipeline(model);

        var request = new AudioGenerationRequest
        {
            Text = "Hello! This is a test of Kokoro 82M voice synthesis in OpenTail Stingray.",
            Voice = "af_heart",
            Speed = 1.0f
        };

        var result = pipeline.Generate(request);
        Assert.NotNull(result);
        Assert.Equal(24000, result.SampleRate);
        Assert.NotEmpty(result.Samples);
        Assert.True(result.Duration.TotalSeconds > 0.5, "Generated audio must have non-trivial duration");

        // Verify audio is non-silent
        float energy = 0f;
        foreach (var s in result.Samples) energy += s * s;
        Assert.True(energy > 0.1f, "Audio energy must be non-zero");
    }

    private const string LongText =
        "Good morning, and welcome to the old town. My name is Alice, and today I will show you how it grew around the water. Watch your step! The stones are wet, and the tide is coming in. " +
        "Long ago there were only a few houses here, a chapel, and a wooden pier. The fishermen went out before sunrise and came back when the bells rang at noon. Listen! You can still hear the same bells today. " +
        "One winter the pier was lost in a storm, and the people decided to build a new one of stone. It took them many years. Some said it was a waste of money. How wrong they were! " +
        "The new pier brought ships from the north, and the ships brought salt, timber, and wool. Soon there were shops along the water, a school, and a market on every second Friday. " +
        "Now please follow me up the hill. From the top you can see both rivers, the lighthouse, and the long bridge to the island. My grandmother walked across it on the first day. " +
        "She was a little girl, and she remembered the music for the rest of her life. We will stop here for a short rest. If you would like a cup of tea, the small shop behind the church is very good. " +
        "After that we will visit the museum, where the oldest map of the town is kept behind glass. Please do not touch the frame. Thank you for coming, and enjoy the rest of your day.";

    /// <summary>More text than the model can read at once (512 sounds), and more sound than Whisper hears at once (30 s): what is said must be what was written, all of it and in order.</summary>
    [Fact]
    public void Kokoro_LongText_ComesBackWholeThroughWhisper()
    {
        string? modelPath = FindModelPath("kokoro-82m-q8_0.gguf"), voicePath = FindModelPath("kokoro-voice-af_heart.gguf"), whisperPath = FindModelPath("ggml-base.bin");
        Assert.SkipUnless(modelPath is not null && voicePath is not null && whisperPath is not null, "kokoro-82m-q8_0.gguf, its voice or ggml-base.bin not found");

        using var kokoro = new KokoroPipeline(KokoroModel.Load(modelPath, voicePath));
        var speech = kokoro.Generate(new AudioGenerationRequest { Text = LongText, Voice = "af_heart" });
        using var whisper = WhisperPipeline.Load(whisperPath);
        var heard = whisper.Transcribe(new SpeechToTextRequest { AudioSamples = speech.Samples, SampleRate = speech.SampleRate, Language = "en" });

        string[] said = Words(LongText), written = Words(heard.Text);
        var row = Enumerable.Range(0, written.Length + 1).ToArray();   // edit distance in words
        for (int i = 1; i <= said.Length; i++)
        {
            int diagonal = row[0]++;
            for (int j = 1; j <= written.Length; j++)
                (diagonal, row[j]) = (row[j], Math.Min(Math.Min(row[j], row[j - 1]) + 1, diagonal + (said[i - 1] == written[j - 1] ? 0 : 1)));
        }
        TestContext.Current.TestOutputHelper?.WriteLine($"{speech.Duration.TotalSeconds:F1} s of speech, {said.Length} words, {row[^1]} wrong: {heard.Text}");
        Assert.InRange(row[^1], 0, said.Length / 20);

        static string[] Words(string text) => new string([.. text.ToLowerInvariant().Select(c => char.IsLetter(c) ? c : ' ')]).Split(' ', StringSplitOptions.RemoveEmptyEntries);
    }
}
