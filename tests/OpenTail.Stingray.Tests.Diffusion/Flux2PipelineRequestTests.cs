using OpenTail.Stingray.Diffusion.Flux2;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Requests the FLUX.2 pipeline must refuse rather than answer with something invented.</summary>
public sealed class Flux2PipelineRequestTests
{
    private static readonly Flux2Params s_tiny = new() { InChannels = 128 };

    [Fact]
    public void ReferenceImages_WithoutAVae_AreRefused()
    {
        using var pipeline = new Flux2Pipeline(s_tiny);
        Assert.Throws<NotSupportedException>(() => pipeline.Generate(new Flux2GenerationRequest
        {
            Prompt = "x", Width = 64, Height = 64, OutputPath = "", ReferenceImagesRgb = [new float[64 * 64 * 3]],
        }));
    }

    [Theory]
    [InlineData(500, 512)]
    [InlineData(512, 8)]
    public void SizesOffThe16Grid_AreRefused(int width, int height)
    {
        using var pipeline = new Flux2Pipeline(s_tiny);
        Assert.Throws<ArgumentException>(() => pipeline.Generate(new Flux2GenerationRequest { Prompt = "x", Width = width, Height = height, OutputPath = "" }));
    }
}
