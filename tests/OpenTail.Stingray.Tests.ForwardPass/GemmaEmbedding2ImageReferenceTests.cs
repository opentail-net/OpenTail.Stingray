using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using OpenTail.Stingray.Engine.Encoders;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class GemmaEmbedding2ImageReferenceTests
{
    private readonly ITestOutputHelper _output;
    public GemmaEmbedding2ImageReferenceTests(ITestOutputHelper output) => _output = output;

    private static (string Text, string Projector) Paths()
    {
        string? dir = Environment.GetEnvironmentVariable("STINGRAY_EMBEDDINGGEMMA2_IMAGE_DIR");
        string? text = dir is null ? ModelLocator.FindDeep("embeddinggemma-2-Q8_0.gguf")
            : Path.Combine(dir, "embeddinggemma-2-Q8_0.gguf");
        string? projector = text is null ? null : Path.Combine(Path.GetDirectoryName(text)!, "mmproj-Q8_0.gguf");
        Assert.SkipUnless(text is not null && File.Exists(text) && projector is not null && File.Exists(projector),
            "Pinned Unsloth EmbeddingGemma 2 text and projector GGUFs are required.");
        static string Hash(string path)
        {
            using var stream = File.OpenRead(path);
            return Convert.ToHexStringLower(SHA256.HashData(stream));
        }
        Assert.SkipUnless(Hash(text!) == "6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc" &&
            Hash(projector!) == "90e7b0238009e2954f856f2081dcf7f35af026b64c765e98f4777053e1754460",
            "The reference requires the pinned Unsloth GGUF pair.");
        return (text!, projector!);
    }

    private static byte[] Image()
    {
        var rgb = new byte[480 * 432 * 3];
        for (int y = 0; y < 432; y++)
            for (int x = 0; x < 480; x++)
                for (int c = 0; c < 3; c++)
                    rgb[(y * 480 + x) * 3 + c] = (byte)((x * (c * 11 + 3) + y * (c * 7 + 5) + c * 73) & 255);
        return rgb;
    }

    private static float[] Fixture(string suffix)
    {
        var assembly = typeof(GemmaEmbedding2ImageReferenceTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith(suffix, StringComparison.Ordinal));
        using Stream stream = assembly.GetManifestResourceStream(name)!;
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        gzip.CopyTo(bytes);
        return MemoryMarshal.Cast<byte, float>(bytes.ToArray()).ToArray();
    }

    private void Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string label, double maxRms, double minCosine)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, aa = 0, bb = 0, ab = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double a = actual[i], b = expected[i];
            error += (a - b) * (a - b);
            aa += a * a; bb += b * b; ab += a * b;
        }
        double rms = Math.Sqrt(error / bb), cosine = ab / Math.Sqrt(aa * bb);
        _output.WriteLine($"{label}: relative RMS {rms:G8}, cosine {cosine:G8}");
        Assert.True(rms <= maxRms && cosine >= minCosine, $"{label}: RMS {rms:G8}, cosine {cosine:G8}");
    }

    [Fact]
    public void ProjectedImageRows_MatchLlamaCpp()
    {
        var (_, projector) = Paths();
        using var model = Gemma4VVisionModel.Open(projector);
        var image = Gemma4VImageSizing.Preprocess(Image(), 480, 432, model);
        var encoder = new Gemma4VVisionEncoder(model);
        Assert.Equal(90, encoder.TokenCountFor(image.Width, image.Height));
        float[] actual = encoder.Forward(image.Chw, image.Width, image.Height);
        Compare(actual, Fixture("embeddinggemma2.image.projected.f32.gz"), "projected", 0.05, 0.999);
    }

    [Fact]
    public void MixedTextImageEmbedding_MatchesLlamaCpp()
    {
        var (text, projector) = Paths();
        using var pipeline = GemmaEmbedding2ImagePipeline.Load(text, projector);
        var result = pipeline.Embed([
            new GemmaEmbedding2InputPart.Text("title: none | text: "),
            new GemmaEmbedding2InputPart.Image(Image(), 480, 432),
            new GemmaEmbedding2InputPart.Text(" red and blue")
        ], normalize: false);
        Assert.Equal(104, result.Tokens);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => pipeline.Embed(
            [new GemmaEmbedding2InputPart.Text("text")], cancellationToken: cancelled.Token));
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Embed(
            [new GemmaEmbedding2InputPart.Image(Image(), 480, 432, MaxTokens: 99)]));
        Compare(result.Vector, Fixture("embeddinggemma2.image.pooled.f32.gz"), "pooled", 0.02, 0.9998);
    }
}
