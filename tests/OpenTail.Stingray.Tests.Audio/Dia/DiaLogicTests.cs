using System.Linq;
using OpenTail.Stingray.Audio.Dia;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// Weight-free checks of the Dia front end and sampler: the byte tokenizer, the constants the loop depends on, and the
/// masks and top-k/top-p rules of <see cref="DiaSampler"/>. The network itself is checked against real weights in
/// <see cref="DiaRealWeightsTests"/>.
/// </summary>
public sealed class DiaLogicTests
{
    private const int Channels = DiaArchitecture.Channels;
    private const int Vocab = DiaArchitecture.AudioVocab;
    private const int Stride = Channels * Vocab;

    [Fact]
    public void Tokenizer_MapsBytesAndSpeakerTags()
    {
        // "A" = 65, then [S1] -> 1, "b" = 98, [S2] -> 2.
        int[] ids = DiaTokenizer.Encode("A[S1]b[S2]");
        Assert.Equal([65, 1, 98, 2], ids);
    }

    [Fact]
    public void Tokenizer_UsesUtf8Bytes()
    {
        // "é" is two UTF-8 bytes: 0xC3 0xA9 = 195, 169.
        Assert.Equal([195, 169], DiaTokenizer.Encode("é"));
    }

    [Fact]
    public void Tokenizer_DropsZeroBytesAndTruncatesAtTheTextLimit()
    {
        // A NUL is dropped (the reference reads token 0 as padding).
        Assert.Equal([104, 105], DiaTokenizer.Encode("h\0i"));

        int[] long_ = DiaTokenizer.Encode(new string('x', 5000));
        Assert.Equal(DiaArchitecture.MaxTextLength, long_.Length);
    }

    /// <summary>Text without tags gave half a minute of drone (2026-12-26): the model only knows dialogue. Every piece names its speaker.</summary>
    [Theory]
    [InlineData(" Hello, how are you today? ", "[S1] Hello, how are you today? [S2]")]
    [InlineData("[S1] Hello. [S2] Good morning.", "[S1] Hello. [S2] Good morning. [S1]")]
    [InlineData("[S2] Hello. [S1]", "[S2] Hello. [S1]")]
    [InlineData("  ", "")]
    [InlineData("[S1] It rained all day. [S2] It was very wet. The boats stayed home. [S1] Yes.", "[S1] It rained all day. [S2]|[S2] It was very wet. [S1]|[S2] The boats stayed home. [S1]|[S1] Yes. [S2]")]
    public void Pieces_NameTheirSpeakers(string text, string expected) => Assert.Equal(expected, string.Join('|', DiaPipeline.Pieces(text, 30)));

    [Fact]
    public void Voice_IsReadAsWritten()
    {
        var voice = new DiaVoice("[S1] Héllo.", [[1, 2, 3, 4, 5, 6, 7, 8, 1023], [0, 0, 0, 0, 0, 0, 0, 0, 9]]);
        using var file = new MemoryStream();
        voice.Write(file);
        file.Position = 0;
        DiaVoice read = DiaVoice.Read(file);
        Assert.Equal(voice.Text, read.Text);
        Assert.Equal(voice.Codes, read.Codes);
    }

    [Fact]
    public void APause_IsDrawnMoreFreelyThanSpeech()
    {
        const float speech = DiaPipeline.DefaultTemperature;
        Assert.Equal(speech, DiaPause.TemperatureAfter(0, speech));
        Assert.Equal(speech, DiaPause.TemperatureAfter(DiaPause.Shortest - 1, speech));
        Assert.Equal(DiaPause.Temperature, DiaPause.TemperatureAfter(DiaPause.Shortest, speech));
        Assert.Equal(2f, DiaPause.TemperatureAfter(100, 2f)); // a caller's own is never lowered
        static int[] Frame(int first) => [first, 1, 1, 1, 1, 1, 1, 1, 1];
        const int silent = 568, murmur = 698, vowel = 9;
        Assert.Equal(0, DiaPause.AtTheEnd([]));
        Assert.Equal(2, DiaPause.AtTheEnd([Frame(silent), Frame(vowel), Frame(murmur), Frame(silent)]));
        Assert.Equal(0, DiaPause.AtTheEnd([Frame(silent), Frame(vowel)]));
        Assert.InRange(DiaPause.AtTheEnd(DiaVoice.Standard.Codes), DiaPause.Shortest, DiaPause.Lost / 2); // the built-in conversation ends with a short pause
    }

    /// <summary>Logits where the end has the given place among 1024 codes, with guidance (0 is first) and without.</summary>
    [Theory]
    [InlineData(0, 0, true)]
    [InlineData(0, 4, true)]   // the reference goes on here, and babbles
    [InlineData(0, 5, false)]  // still in the last word
    [InlineData(1, 0, false)]
    public void TheEnd_ComesWhenGuidanceAsksForIt_AndItIsLikely(int guidedPlace, int place, bool over)
    {
        static float[] With(int above) => [.. Enumerable.Range(0, Vocab).Select(v => v == DiaArchitecture.EosToken ? 5f : v < above ? 6f : 1f)];
        Assert.Equal(over, DiaSampler.IsOver(With(guidedPlace), With(place)));
    }

    [Fact]
    public void MostFrames_GrowWithTheText()
    {
        Assert.InRange(DiaPipeline.MostFrames("[S1] Hello, how are you today? [S2]"), 500, 700);   // 86 frames a second
        Assert.True(DiaPipeline.MostFrames(new string('x', 1000)) > DiaPipeline.DefaultMaxTokens);
    }

    [Theory]
    [InlineData("[S1] Please bring your notes to the meeting. [S2]", 1.5, 1.136)] // 28 characters a second
    [InlineData("[S1] Please bring your notes to the meeting. [S2]", 2.15, 1.067)] // 18, a little too fast
    [InlineData("[S1] Please bring your notes to the meeting. [S2]", 3.0, 1)]
    [InlineData("[S1] (laughs) Yes. [S2]", 1.5, 1)] // the laugh is no word
    [InlineData("[S1] Yes. [S2]", 0, 1)]
    public void OnlyAHurriedLine_IsMadeSlower_AndNeverMoreThanTwelvePercent(string piece, double seconds, double times)
    {
        var speech = new float[(int)((seconds + 0.5) * DiaPipeline.SampleRate)];
        Assert.Equal(times, DiaPipeline.Unhurried(speech, piece).Length / (double)speech.Length, 0.01);
    }

    [Fact]
    public void Constants_MatchTheCheckpointConfig()
    {
        // The delay pattern has one entry per audio channel; the maximum delay is the reference's MaxDelay.
        Assert.Equal(Channels, DiaArchitecture.DelayPattern.Length);
        Assert.Equal(DiaArchitecture.MaxDelay, DiaArchitecture.DelayPattern.Max());
        // Audio ids run 0..1023 for codes; 1024 EOS, 1025 PAD, 1026 BOS within the 1028-entry table.
        Assert.Equal(1024, DiaArchitecture.EosToken);
        Assert.Equal(1025, DiaArchitecture.PadToken);
        Assert.Equal(1026, DiaArchitecture.BosToken);
        Assert.Equal(Vocab, DiaArchitecture.AudioVocab);
    }

    [Fact]
    public void Sampler_NeverPicksEosOutsideChannelZero()
    {
        // EOS (1024) is the largest logit in channel 1, but only channel 0 may emit EOS.
        float[] logits = new float[2 * Stride];
        logits[Stride + 1 * Vocab + DiaArchitecture.EosToken] = 50f;
        logits[Stride + 1 * Vocab + 500] = 10f;

        int[] pred = DiaSampler.SampleFrame(logits, new Random(1), cfgScale: 0f, temperature: 0f, topP: 1f, topK: 0);
        Assert.NotEqual(DiaArchitecture.EosToken, pred[1]);
        Assert.Equal(500, pred[1]);
    }

    [Fact]
    public void Sampler_NeverPicksAudioIdsAboveEos()
    {
        // Ids 1025..1027 (PAD, BOS and one unused) are never valid audio in any channel.
        float[] logits = new float[2 * Stride];
        for (int c = 0; c < Channels; c++)
            logits[Stride + c * Vocab + DiaArchitecture.BosToken] = 80f;

        int[] pred = DiaSampler.SampleFrame(logits, new Random(2), cfgScale: 0f, temperature: 0f, topP: 1f, topK: 0);
        foreach (int p in pred)
            Assert.True(p <= DiaArchitecture.EosToken, $"picked {p}");
    }

    [Fact]
    public void Sampler_ClassifierFreeGuidanceExtrapolatesFromUnconditional()
    {
        // cfg = cond + scale * (cond - uncond). With cond 1 and uncond 0 at token 7, scale 2 gives 3 at token 7,
        // and token 8 (cond 0.5, uncond 0.5) gives 0.5. Token 7 must win.
        float[] logits = new float[2 * Stride];
        for (int c = 0; c < Channels; c++)
        {
            logits[Stride + c * Vocab + 7] = 1f;   // cond
            logits[c * Vocab + 7] = 0f;            // uncond
            logits[Stride + c * Vocab + 8] = 0.5f;
            logits[c * Vocab + 8] = 0.5f;
        }
        int[] pred = DiaSampler.SampleFrame(logits, new Random(3), cfgScale: 2f, temperature: 0f, topP: 1f, topK: 0);
        Assert.All(pred, p => Assert.Equal(7, p));
    }

    [Fact]
    public void Sampler_TopKOneIsDeterministicForAnySeed()
    {
        float[] logits = new float[2 * Stride];
        for (int c = 0; c < Channels; c++)
        {
            logits[Stride + c * Vocab + 300] = 6f;
            logits[Stride + c * Vocab + 301] = 5.9f;
        }
        int[] first = DiaSampler.SampleFrame(logits, new Random(10), cfgScale: 0f, temperature: 1.2f, topP: 1f, topK: 1);
        for (int seed = 11; seed < 20; seed++)
        {
            int[] again = DiaSampler.SampleFrame(logits, new Random(seed), cfgScale: 0f, temperature: 1.2f, topP: 1f, topK: 1);
            Assert.Equal(first, again);
        }
        Assert.All(first, p => Assert.Equal(300, p));
    }

    [Fact]
    public void Sampler_TinyTopPKeepsOnlyTheTopToken()
    {
        // With topP close to 0 only the first token of the sorted distribution survives (rank 0 is always kept).
        float[] logits = new float[2 * Stride];
        for (int c = 0; c < Channels; c++)
        {
            logits[Stride + c * Vocab + 9] = 5f;
            logits[Stride + c * Vocab + 10] = 4.9f;
        }
        for (int seed = 1; seed <= 10; seed++)
        {
            int[] pred = DiaSampler.SampleFrame(logits, new Random(seed), cfgScale: 0f, temperature: 1f, topP: 0.0001f, topK: 0);
            Assert.All(pred, p => Assert.Equal(9, p));
        }
    }
}
