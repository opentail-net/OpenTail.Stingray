using System.IO.Compression;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseGlimmerProjectorReferenceTests
{
    private readonly ITestOutputHelper _output;
    public MuseGlimmerProjectorReferenceTests(ITestOutputHelper output) => _output = output;

    [Theory(Timeout = 180_000)]
    [InlineData("mmproj-Muse-Glimmer-30B-Q4_K_M.gguf", "muse-30b-projected.f32.gz")]
    [InlineData("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "muse-1.5-projected.f32.gz")]
    public void SyntheticImage_MatchesLlamaCppProjectedTokens(string projector, string fixture)
    {
        string? path = VisionTestPaths.FindAnywhere(projector);
        Assert.SkipUnless(path is not null, $"{projector} is required.");
        byte[] rgb = new byte[84 * 56 * 3];
        for (int y = 0; y < 56; y++)
            for (int x = 0; x < 84; x++)
                for (int c = 0; c < 3; c++)
                    rgb[(y * 84 + x) * 3 + c] = (byte)((x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255);

        using var embedder = new MuseGlimmerVisionEmbedder(path!);
        float[] actual = embedder.EmbedImage(rgb, 84, 56, out int tokens);
        Assert.Equal(6, tokens);
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "TestData", "MuseGlimmer", fixture));
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        float[] expected = MemoryMarshal.Cast<byte, float>(bytes.ToArray()).ToArray();
        Assert.Equal(6 * 6656, expected.Length);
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
        double rms = Math.Sqrt(error / bb), cosine = ab / Math.Sqrt(aa * bb);
        _output.WriteLine($"{projector}: relative RMS {rms:G8}, cosine {cosine:G8}");
        Assert.True(rms <= 0.08 && cosine >= 0.997, $"RMS {rms:G8}, cosine {cosine:G8}");
    }
}
