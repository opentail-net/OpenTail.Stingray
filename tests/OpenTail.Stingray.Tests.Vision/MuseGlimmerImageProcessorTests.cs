using System.Runtime.InteropServices;
using System.Security.Cryptography;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseGlimmerImageProcessorTests
{
    [Theory]
    [InlineData("mmproj-Muse-Glimmer-30B-Q4_K_M.gguf", "muse-glimmer", false, 809)]
    [InlineData("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "muse-glimmer-1.5", true, 810)]
    public void LocalProjectorMetadataIdentifiesTheVariant(string file, string projector, bool video, int tensorCount)
    {
        string? path = VisionTestPaths.FindAnywhere(file);
        Assert.SkipWhen(path is null, $"{file} not present");
        using var model = OpenTail.Stingray.Core.GgufModel.Open(path!);
        string type = model.GetMetadata("clip.vision.projector_type",
            model.GetMetadata("clip.projector_type", ""));
        Assert.Equal(projector, type);
        Assert.Equal(14, model.GetMetadata("clip.vision.patch_size", 0));
        Assert.Equal(2, model.GetMetadata("clip.vision.spatial_merge_size", 0));
        Assert.Equal(1536, model.GetMetadata("clip.vision.embedding_length", 0));
        Assert.Equal(50, model.GetMetadata("clip.vision.block_count", 0));
        Assert.Equal(6656, model.GetMetadata("clip.vision.projection_dim", 0));
        Assert.Equal(tensorCount, model.Tensors.Count);
        Assert.Equal(video, model.Tensors.Any(t => t.Name == "v.patch_embd.weight.1"));
    }

    [Fact]
    public void StillGridAndVideoGridUseTheirOwnMergeFactors()
    {
        var still = new MuseGlimmerImageProcessor();
        var video = MuseGlimmerImageProcessor.ForVideo();
        Assert.Equal((112, 84), still.ComputeTargetSize(100, 80));
        Assert.Equal(12, still.TokenCount(112, 84));
        Assert.Equal((112, 112), video.ComputeTargetSize(100, 80));
        Assert.Equal(4, video.TokenCount(112, 112));
        foreach (var (w, h) in new[] { (1920, 1080), (1080, 1920), (1, 1000000), (1000000, 1) })
        {
            var (dw, dh) = still.ComputeTargetSize(w, h);
            Assert.InRange(still.TokenCount(dw, dh), 1, still.MaxTokens);
        }
    }

    [Fact]
    public void LanczosAndChannelFirstNormalizationMatchIndependentScalarFixture()
    {
        const int width = 100, height = 80;
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++)
                    rgb[(y * width + x) * 3 + c] = (byte)((x * 13 + y * 7 + c * 53 + x * y % 251) % 256);
        var result = new MuseGlimmerImageProcessor().Preprocess(rgb, width, height);
        Assert.Equal((112, 84), (result.Width, result.Height));
        string sha = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(result.Pixels.AsSpan())));
        // Independent scalar implementation of the reference's 22-bit, two-pass Lanczos filter.
        Assert.Equal("96df3a51176108e71e14b52e4776856d65e6054bb5837e907c22dc11835255f4", sha);
    }

    [Fact]
    public void NormalizationUsesChannelStatisticsAndRejectsInvalidInputs()
    {
        var processor = new MuseGlimmerImageProcessor(mean: [0, 0.5f, 1], std: [1, 0.5f, 2]);
        var result = processor.Preprocess([255, 0, 255], 1, 1);
        Assert.Equal(1f, result.Pixels[0]);
        Assert.Equal(-1f, result.Pixels[result.Width * result.Height]);
        Assert.Equal(0f, result.Pixels[2 * result.Width * result.Height]);
        Assert.Throws<ArgumentException>(() => processor.Preprocess([1, 2], 1, 1));
        Assert.Throws<ArgumentException>(() => new MuseGlimmerImageProcessor(std: [1, 0, 1]));
        Assert.Throws<ArgumentException>(() => processor.TokenCount(15, 28));
    }
}
