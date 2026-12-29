using System.IO.Compression;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseGlimmerVideoPairReferenceTests
{
    private readonly ITestOutputHelper _output;
    public MuseGlimmerVideoPairReferenceTests(ITestOutputHelper output) => _output = output;

    [Fact(Timeout = 180_000)]
    public void TemporalPairAndSpatialPool_MatchPinnedLlamaCppCpu()
    {
        const string name = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
        string? path = VisionTestPaths.FindAnywhere(name);
        Assert.SkipUnless(path is not null, $"{name} is required.");
        const int width = 112, height = 112;
        var first = new byte[width * height * 3];
        var second = new byte[first.Length];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++)
                {
                    int i = (y * width + x) * 3 + c;
                    first[i] = (byte)((x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255);
                    second[i] = (byte)(255 - first[i]);
                }
        float[] a = Lfm3ImageProcessor.Normalize(new Lfm3RgbImage(width, height, first));
        float[] b = Lfm3ImageProcessor.Normalize(new Lfm3RgbImage(width, height, second));
        using var tower = MuseGlimmerVisionEncoder.Open(path!);
        Assert.True(tower.SupportsVideo);
        float[] actual = tower.ForwardVideoPair(a, b, width, height);
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "TestData", "MuseGlimmer", "muse-1.5-video-pair.f32.gz"));
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        float[] expected = MemoryMarshal.Cast<byte, float>(bytes.ToArray()).ToArray();
        Assert.Equal(4 * 6656, expected.Length);
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, aa = 0, bb = 0, ab = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double x = actual[i], y = expected[i];
            error += (x - y) * (x - y);
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        double rms = Math.Sqrt(error / bb), cosine = ab / Math.Sqrt(aa * bb);
        _output.WriteLine($"Video pair: relative RMS {rms:G8}, cosine {cosine:G8}");
        Assert.True(rms <= 0.08 && cosine >= 0.997, $"Relative RMS {rms:G8}, cosine {cosine:G8}");
    }
}
