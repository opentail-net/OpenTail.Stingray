using System.IO.Compression;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3DepthformerReferenceTests
{
    private readonly ITestOutputHelper _output;

    public Lfm3DepthformerReferenceTests(ITestOutputHelper output) => _output = output;

    private static float[] Fixture(string suffix)
    {
        var assembly = typeof(Lfm3DepthformerReferenceTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith(suffix, StringComparison.Ordinal));
        using Stream stream = assembly.GetManifestResourceStream(name)!;
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        return MemoryMarshal.Cast<byte, float>(bytes.ToArray()).ToArray();
    }

    private static (double Rms, double Cosine) Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, aa = 0, bb = 0, ab = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double a = actual[i], b = expected[i];
            error += (a - b) * (a - b);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        return (Math.Sqrt(error / bb), ab / Math.Sqrt(aa * bb));
    }

    [Fact]
    public void FixedHiddenAndMasks_MatchLlamaCppLogitsAndFeedback()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using var model = Lfm3SpeechDepthformer.Open(path!);
        float[] hidden = Enumerable.Range(0, 2048).Select(i => ((i * 17 % 101) - 50) / 100f).ToArray();
        int[] known = Enumerable.Range(0, 12).Select(i => (i * 131 + 7) % 2016).ToArray();
        int[] masked = Enumerable.Repeat(-1, 12).ToArray();
        int[] partial = known.Select((code, cb) => cb % 2 == 0 ? code : -1).ToArray();
        foreach (var (name, codes) in new[] { ("masked", masked), ("partial", partial) })
        {
            float[] actual = model.Predict(hidden, codes);
            float[] expected = Fixture(name + ".logits.f32.gz");
            Assert.Equal(12 * 2017, expected.Length);
            double worstRms = 0, worstCosine = 1;
            for (int cb = 0; cb < 12; cb++)
            {
                var (rms, cosine) = Compare(actual.AsSpan(cb * 2017, 2017), expected.AsSpan(cb * 2017, 2017));
                worstRms = Math.Max(worstRms, rms);
                worstCosine = Math.Min(worstCosine, cosine);
            }
            _output.WriteLine($"{name}: worst codebook relative RMS {worstRms:G8}, cosine {worstCosine:G8}");
            Assert.True(worstRms <= 0.045 && worstCosine >= 0.999,
                $"{name}: relative RMS {worstRms:G8}, cosine {worstCosine:G8}");
        }
        var (feedbackRms, feedbackCosine) = Compare(model.Feedback(known), Fixture("known.feedback.f32.gz"));
        _output.WriteLine($"feedback: relative RMS {feedbackRms:G8}, cosine {feedbackCosine:G8}");
        Assert.True(feedbackRms <= 1e-5 && feedbackCosine >= 0.999999,
            $"feedback: relative RMS {feedbackRms:G8}, cosine {feedbackCosine:G8}");
    }
}
