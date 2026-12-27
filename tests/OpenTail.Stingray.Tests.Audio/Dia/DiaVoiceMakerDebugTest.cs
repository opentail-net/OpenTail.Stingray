using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Dia;
using OpenTail.Stingray.Audio.Parler;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// Conversations for Dia to go on from, made by the model itself, as <c>Dia/voice.bin</c> was until 2026-12-27 (<see cref="DiaVoice.Standard"/>): draws the same short conversation with several seeds and writes each as sound and as a <see cref="DiaVoice"/>, to choose from by ear and by transcription.
/// Runs only with <c>DIA_VOICES_OUT</c> set to a folder; <c>DIA_VOICES_SEEDS</c> is how many (8) and <c>DIA_VOICES_TEXT</c> is what they say.
/// </summary>
public sealed class DiaVoiceMakerDebugTest
{
    [Fact]
    public void MakeVoices()
    {
        string? folder = Environment.GetEnvironmentVariable("DIA_VOICES_OUT");
        Assert.SkipUnless(folder is not null, "set DIA_VOICES_OUT to a folder to make voices.");
        string text = Environment.GetEnvironmentVariable("DIA_VOICES_TEXT") ?? "[S1] Good morning, and welcome back. How did you sleep? [S2] Very well, thank you. The house was quiet all night.";
        int seeds = int.TryParse(Environment.GetEnvironmentVariable("DIA_VOICES_SEEDS"), out int n) ? n : 8;
        const string dac = @"F:\_models\tts\parler-tts-mini-v1.safetensors";
        using DiaPipeline pipeline = DiaPipeline.Load(@"F:\_models\tts\dia-1.6b-0626", dac);
        Directory.CreateDirectory(folder!);
        string dialogue = Assert.Single(DiaPipeline.Pieces(text, 1000));
        for (int seed = 1; seed <= seeds; seed++)
        {
            var speech = pipeline.Synthesize(DiaTokenizer.Encode(dialogue), new Random(seed), [], DiaPipeline.MostFrames(dialogue));
            if (speech is not { } made) continue;
            int[][] frames = [.. Enumerable.Range(0, made.Codes[0].Length).Select(t => made.Codes.Select(book => book[t]).ToArray())];
            using (FileStream file = File.Create(Path.Combine(folder!, $"voice{seed}.bin"))) new DiaVoice(text, frames).Write(file);
            new AudioGenerationResult(pipeline.Decode(made.Codes), DiaPipeline.SampleRate).SaveWav(Path.Combine(folder!, $"voice{seed}.wav"));
            Console.WriteLine($"DIA_VOICE seed {seed}: {frames.Length / 86.13:F2} s, ended by itself: {made.Ended}");
        }
    }

    /// <summary>Tries a voice on short lines, which the model cannot say without one. <c>DIA_TRY_VOICE</c> is the file, or <c>none</c>; <c>DIA_TRY_LINES</c> are the lines, separated by <c>|</c>; the sound goes to <c>DIA_TRY_OUT</c>.</summary>
    [Fact]
    public void TryVoice()
    {
        string? file = Environment.GetEnvironmentVariable("DIA_TRY_VOICE"), folder = Environment.GetEnvironmentVariable("DIA_TRY_OUT");
        Assert.SkipUnless(file is not null && folder is not null, "set DIA_TRY_VOICE and DIA_TRY_OUT to try a voice.");
        string[] lines = (Environment.GetEnvironmentVariable("DIA_TRY_LINES") ?? "Hello, how are you today?").Split('|');
        using DiaPipeline pipeline = DiaPipeline.Load(@"F:\_models\tts\dia-1.6b-0626", @"F:\_models\tts\parler-tts-mini-v1.safetensors");
        Directory.CreateDirectory(folder!);
        if (file == "none") pipeline.Voice = null;
        else
            using (FileStream voice = File.OpenRead(file!)) pipeline.Voice = DiaVoice.Read(voice);
        for (int line = 0; line < lines.Length; line++)
            for (int seed = 1; seed <= 2; seed++)
            {
                var clock = System.Diagnostics.Stopwatch.StartNew();
                AudioGenerationResult said = pipeline.Generate(new AudioGenerationRequest { Text = lines[line], Seed = seed, OutputPath = Path.Combine(folder!, $"line{line + 1}-{seed}.wav") });
                Console.WriteLine($"DIA_TRY line {line + 1} seed {seed}: {said.Duration.TotalSeconds:F2} s of speech in {clock.Elapsed.TotalSeconds:F1} s");
            }
    }
}
