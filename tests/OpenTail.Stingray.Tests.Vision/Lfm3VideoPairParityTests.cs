using System.Buffers.Binary;
using System.Text.Json;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class Lfm3VideoPairParityTests
{
    [Theory(Timeout = 120_000)]
    [InlineData(true)]
    [InlineData(false)]
    public void TemporalFramesMatchPinnedLlamaCppCpu(bool identical)
    {
        const string projector = "mmproj-LFM3-Omni-2B-Q8_0.gguf";
        string? path = VisionTestPaths.FindAnywhere(projector);
        Assert.SkipWhen(path is null, $"{projector} not present");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "TestData", identical ? "lfm3-video-identical-q8.json" : "lfm3-video-pair-q8.json")));
        JsonElement root = doc.RootElement;
        int rows = root.GetProperty("rows").GetInt32();
        int width = root.GetProperty("width").GetInt32();
        int[] selected = root.GetProperty("sample_rows").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        byte[] expected = Convert.FromBase64String(root.GetProperty("sample_f16").GetString()!);
        Assert.Equal(selected.Length * width * sizeof(ushort), expected.Length);

        float[] first = Lfm3ImageProcessor.Normalize(Lfm3ImageProcessorTests.ReferenceSyntheticImage(256, 256, 1));
        float[] second = identical ? first : Lfm3ImageProcessor.Normalize(
            Lfm3ImageProcessorTests.ReferenceSyntheticImage(256, 256, 2));
        using var encoder = Lfm3VisionEncoder.Open(path!);
        float[] actual = encoder.ForwardPair(first, second, 256, 256);
        Assert.Equal(rows * width, actual.Length);

        double minCosine = 1, error = 0, referenceEnergy = 0;
        for (int i = 0; i < selected.Length; i++)
        {
            double dot = 0, a2 = 0, b2 = 0;
            for (int c = 0; c < width; c++)
            {
                ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(expected.AsSpan((i * width + c) * 2, 2));
                double b = (float)BitConverter.UInt16BitsToHalf(bits);
                double a = actual[selected[i] * width + c];
                dot += a * b;
                a2 += a * a;
                b2 += b * b;
                error += (a - b) * (a - b);
                referenceEnergy += b * b;
            }
            minCosine = Math.Min(minCosine, dot / Math.Sqrt(a2 * b2));
        }
        double mean = actual.Average(x => (double)x);
        double rms = Math.Sqrt(actual.Average(x => (double)x * x));
        double refRms = root.GetProperty("rms").GetDouble();
        double relativeError = Math.Sqrt(error / referenceEnergy);
        double meanDifference = Math.Abs(mean - root.GetProperty("mean").GetDouble()) / refRms;
        double rmsRatio = rms / refRms;
        string metrics = $"min cosine={minCosine:F6}, relative RMS error={relativeError:P2}, mean difference={meanDifference:P3}, RMS ratio={rmsRatio:F6}";
        // CPU Q8 projections accumulate rounding differences across the tower. For these fixed
        // frames, the identical-pair worst cosine is 0.99955 (3.08% row RMS error), and the
        // distinct-pair worst is 0.99660 (8.57% row RMS error). Aggregate sampled RMS is 4.10%.
        // Native identical-pair and still outputs match bitwise. The first divergent layer
        // has not been traced, so the precise source of the distinct-pair drift remains open.
        Assert.True(minCosine >= 0.995, metrics);
        Assert.True(relativeError <= 0.06, metrics);
        Assert.True(meanDifference <= 0.002, metrics);
        Assert.True(Math.Abs(rmsRatio - 1) <= 0.006, metrics);
    }
}
