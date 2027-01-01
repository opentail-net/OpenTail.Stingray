using OpenTail.Stingray.Audio.Parakeet;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class ParakeetTests
{
    [Fact]
    public void ParakeetMelExtractor_ExtractMel_Produces80ChannelLogMelSpectrogram()
    {
        var extractor = new ParakeetMelExtractor();
        int sampleRate = 16000;
        int durationSamples = sampleRate * 1; // 1 second of audio
        var pcm = new float[durationSamples];

        // Synthesize test audio (sine wave 440 Hz)
        for (int i = 0; i < durationSamples; i++)
        {
            pcm[i] = 0.5f * MathF.Sin(2.0f * MathF.PI * 440.0f * i / sampleRate);
        }

        float[] mel = extractor.ExtractMel(pcm);

        Assert.NotNull(mel);
        Assert.NotEmpty(mel);
        Assert.Equal(0, mel.Length % ParakeetMelExtractor.NumMels);

        int numFrames = mel.Length / ParakeetMelExtractor.NumMels;
        Assert.True(numFrames > 90); // ~100 frames for 1 second with 10ms hop

        for (int i = 0; i < mel.Length; i++)
        {
            Assert.False(float.IsNaN(mel[i]), $"NaN at mel index {i}");
            Assert.False(float.IsInfinity(mel[i]), $"Infinity at mel index {i}");
        }
    }

    [Fact]
    public void ParakeetTokenizer_EncodeAndDecode_PreservesTextAndHandlesSpecialTokens()
    {
        var tokenizer = new ParakeetTokenizer();
        string text = "the speech recognition model is fast and accurate";

        int[] tokens = tokenizer.Encode(text);

        Assert.NotNull(tokens);
        Assert.NotEmpty(tokens);

        foreach (int t in tokens)
        {
            Assert.InRange(t, 0, tokenizer.VocabSize - 1);
            Assert.NotEqual(ParakeetTokenizer.BlankTokenId, t);
        }

        string decoded = tokenizer.Decode(tokens);
        Assert.NotNull(decoded);
        Assert.NotEmpty(decoded);
        Assert.Equal(text, decoded, ignoreCase: true);
    }

    /// <summary>A word's first piece belongs to that word alone. Until 2027-01-01 it also ended the word before it, so that subtitles said "ask not", "not what".</summary>
    [Fact]
    public void CtcDecoder_GivesEachWordItsOwnSegment()
    {
        var tokenizer = new ParakeetTokenizer();
        int[] ids = [.. Enumerable.Range(4, tokenizer.VocabSize - 4)];
        int[] starts = [.. ids.Where(i => tokenizer.GetToken(i).StartsWith('\u2581') && tokenizer.GetToken(i).Length > 1).Take(3)];
        int rest = ids.First(i => !tokenizer.GetToken(i).StartsWith('\u2581'));
        int[] frames = [0, starts[0], starts[0], 0, starts[1], rest, rest, 0, rest, starts[2], 0]; // a repeat after a blank is a new piece
        var (text, tokens, segments) = new ParakeetCtcDecoder(tokenizer).DecodeGreedy([.. frames.Select(Logits)], frames.Length, TimeSpan.FromSeconds(1));

        Assert.Equal([starts[0], starts[1], rest, rest, starts[2]], tokens);
        Assert.Equal(text, string.Join(' ', segments.Select(s => s.Text)));
        Assert.Equal([(1.08, 1.24), (1.32, 1.72), (1.72, 1.80)], segments.Select(s => (Math.Round(s.Start.TotalSeconds, 2), Math.Round(s.End.TotalSeconds, 2))));

        float[] Logits(int token)
        {
            var logits = new float[tokenizer.VocabSize];
            logits[token] = 5;
            return logits;
        }
    }

    // ParakeetConformerEncoder is now a real, weight-driven port (no procedural fast-path
    // constructor exists anymore -- see docs/audio-review-progress.md's Parakeet section).
    // Encoder/decoder/pipeline coverage against real GGUF weights lives in
    // OpenTail.Stingray.Tests.Audio/ParakeetConformerEncoderTests.cs (HeavyTestBase).
}
