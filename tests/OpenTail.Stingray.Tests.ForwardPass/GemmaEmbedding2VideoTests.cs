using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class GemmaEmbedding2VideoTests
{
    [Fact]
    public void SampledFramesAndTimestamps_MatchExplicitImageParts()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_EMBEDDINGGEMMA2_VIDEO_DIR") is { Length: > 0 },
            "Set STINGRAY_EMBEDDINGGEMMA2_VIDEO_DIR to the paired GGUF directory.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_EMBEDDINGGEMMA2_VIDEO_DIR")!;
        string text = Path.Combine(dir, "embeddinggemma-2-Q8_0.gguf");
        string projector = Path.Combine(dir, "mmproj-Q8_0.gguf");
        Assert.SkipUnless(File.Exists(text) && File.Exists(projector), "Paired EmbeddingGemma 2 GGUFs are required.");
        using var pipeline = GemmaEmbedding2ImagePipeline.Load(text, projector);
        var reads = new List<int>();
        static GemmaEmbedding2InputPart.Image Frame(int index)
        {
            var rgb = new byte[64 * 64 * 3];
            for (int i = 0; i < rgb.Length; i += 3) rgb[i + (index == 0 ? 0 : 2)] = 255;
            return new(rgb, 64, 64, 140);
        }
        var sampled = GemmaEmbedding2Video.Embed(pipeline, 4, 2, index =>
        {
            reads.Add(index);
            return Frame(index);
        }, includeTimestamps: true);
        var explicitParts = pipeline.Embed([
            new GemmaEmbedding2InputPart.Text("00:00 "),
            Frame(0),
            new GemmaEmbedding2InputPart.Text(" 00:01 "),
            Frame(2)
        ]);
        Assert.Equal(new[] { 0, 2 }, reads);
        Assert.Equal(explicitParts.Tokens, sampled.Tokens);
        Assert.Equal(explicitParts.Vector, sampled.Vector);
    }
}
