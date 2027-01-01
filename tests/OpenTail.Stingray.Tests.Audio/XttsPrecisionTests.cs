using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Xtts;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// What a smaller precision does to XTTS-v2's choices: both read the codes that float32 wrote for real sentences, so that one difference does not lead to the next. Float32 is the reference here;
/// <see cref="XttsGptTrunkTests"/> holds it against PyTorch.
/// </summary>
public sealed class XttsPrecisionTests : HeavyTestBase
{
    private static readonly string[] Sentences =
    [
        "The meeting starts at nine tomorrow morning. Please bring your notes.",
        "Wow, that was a wonderful surprise! I can't believe we made it.",
        "A small boat crossed the quiet harbour while the lights came on, one by one, along the old stone wall.",
    ];

    [Theory]
    [InlineData(DensePrecision.Bf16, 1e-4, 0.2)]
    [InlineData(DensePrecision.Q8, 5e-4, 0.5)]
    public void ForcedCodes_AreAsLikelyAndSoundTheSame(DensePrecision precision, double mostDivergence, double mostDecibels)
    {
        string? clip = AudioTestPaths.FindRepoPathOrModel("docs/audio-samples/kokoro-af_heart-sample.wav");
        Assert.SkipUnless(XttsCheckpoint.Folder is not null && clip is not null, XttsCheckpoint.Missing);

        using var loader = XttsCheckpoint.Open();
        XttsGptWeights exact = new(loader, DensePrecision.Float32), small = new(loader, precision);
        var embeddings = new XttsGptEmbeddings(loader);
        var tokenizer = new XttsBpeTokenizer(Path.Combine(XttsCheckpoint.Folder!, "vocab.json"));
        var (samples, rate, _) = WavReader.ReadWav(clip!);
        float[] mel = XttsMelExtractor.ForConditioningCloning().ExtractMel(AudioResampler.Resample(samples, rate, XttsMelExtractor.SampleRate), XttsCheckpoint.MelStats());
        float[] voice = XttsConditioningEncoder.Encode(new XttsConditioningWeights(loader), mel, mel.Length / XttsMelExtractor.NumMels);

        float[] speaker = XttsResNetEncoder.Forward(new XttsResNetWeights(loader, "hifigan_decoder.speaker_encoder"), SpeakerMel(samples, rate, out int frames), frames);
        float length = MathF.Sqrt(speaker.Sum(v => v * v));
        for (int i = 0; i < speaker.Length; i++) speaker[i] /= length;
        var vocoder = new XttsVocoderWeights(loader, "hifigan_decoder.waveform_decoder");

        int rows = 0, otherChoice = 0;
        double divergence = 0, worstMargin = 0, decibels = 0;
        for (int i = 0; i < Sentences.Length; i++)
        {
            int[] text = [.. tokenizer.Encode($"[en]{Sentences[i].ToLowerInvariant().Replace(" ", "[SPACE]")}")];
            float[] prefix = XttsGptGenerator.BuildPrefix(embeddings, voice, XttsConditioningWeights.PerceiverNumLatents, text, out int prefixRows);
            int[] codes = [XttsGptEmbeddings.AudioStartToken, .. XttsGptGenerator.Generate(exact, embeddings, prefix, prefixRows, new Random(i + 1)).GeneratedCodes];
            float[] input = [.. prefix, .. embeddings.EmbedMel(codes)];
            float[] a = XttsGptTrunk.Forward(exact, input, prefixRows + codes.Length), b = XttsGptTrunk.Forward(small, input, prefixRows + codes.Length);
            for (int r = prefixRows; r < prefixRows + codes.Length; r++, rows++)
            {
                const int Dim = XttsGptWeights.ModelDim;
                float[] p = embeddings.MelLogits(a[(r * Dim)..((r + 1) * Dim)]), q = embeddings.MelLogits(b[(r * Dim)..((r + 1) * Dim)]);
                int best = Array.IndexOf(p, p.Max()), chosen = Array.IndexOf(q, q.Max());
                if (best != chosen)
                {
                    otherChoice++;
                    worstMargin = Math.Max(worstMargin, p[best] - p[chosen]);
                }
                divergence += Divergence(p, q);
            }

            float[] Sound(XttsGptWeights weights) =>
                XttsHifiDecoder.Forward(vocoder, XttsGptLatents.ComputeLatents(weights, embeddings, prefix, prefixRows, codes.AsSpan(1)), codes.Length, speaker);
            decibels += SpectralDistance(Sound(exact), Sound(small)) / Sentences.Length;
        }

        Console.WriteLine($"XTTS_PRECISION {precision}: {rows} rows, {otherChoice} with another first choice (float32 preferred its own by at most {worstMargin:F3} logits), mean divergence {divergence / rows:E2} nats");
        Assert.True(rows > 150, $"only {rows} rows");
        Assert.True(divergence / rows < mostDivergence, $"mean divergence {divergence / rows}");
        Console.WriteLine($"XTTS_PRECISION {precision}: the sound of the same codes differs by {decibels:F2} dB");
        Assert.True(decibels < mostDecibels, $"the sound differs by {decibels} dB");
    }

    private static float[] SpeakerMel(float[] samples, int rate, out int frames)
    {
        float[] mel = new XttsSpeakerMelExtractor().ExtractMel(XttsSpeakerMelExtractor.Preemphasis(AudioResampler.Resample(samples, rate, XttsSpeakerMelExtractor.SampleRate)));
        frames = mel.Length / XttsSpeakerMelExtractor.NumMels;
        return mel;
    }

    /// <summary>Mean difference in dB between the mel spectra of two sounds of the same length, over the bins that are within 50 dB of the loudest.</summary>
    private static double SpectralDistance(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        var extractor = new XttsSpeakerMelExtractor();
        float[] x = extractor.ExtractMel(a), y = extractor.ExtractMel(b);
        float floor = x.Max() * 1e-5f;
        int[] audible = [.. Enumerable.Range(0, x.Length).Where(i => x[i] > floor)];
        return audible.Average(i => Math.Abs(10 * Math.Log10(Math.Max(y[i], 1e-12f) / x[i])));
    }

    /// <summary>Kullback-Leibler divergence of softmax(q) from softmax(p).</summary>
    private static double Divergence(float[] p, float[] q)
    {
        double topP = p.Max(), topQ = q.Max(), sumP = p.Sum(v => Math.Exp(v - topP)), sumQ = q.Sum(v => Math.Exp(v - topQ)), total = 0;
        for (int i = 0; i < p.Length; i++)
        {
            double logP = p[i] - topP - Math.Log(sumP), logQ = q[i] - topQ - Math.Log(sumQ);
            total += Math.Exp(logP) * (logP - logQ);
        }
        return total;
    }
}
