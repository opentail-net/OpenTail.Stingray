using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage21;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class QwenImage21VaeLayoutIntegrationTests
{
    [Fact]
    public void RealDiffusersAndWanLayoutsProduceTheSamePicture()
    {
        string? diffusers = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN21_VAE_DIFFUSERS");
        string? wan = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN21_VAE_WAN");
        Assert.SkipUnless(diffusers is not null && wan is not null, "Set both Qwen 2.1 VAE layout test paths.");
        using var a = SafetensorsLoader.Open(diffusers!);
        using var b = SafetensorsLoader.Open(wan!);
        var rgb = Enumerable.Range(0, 3 * 16 * 16).Select(i => (i % 97) / 96f).ToArray();
        var x = new QwenImage21VaeEncoder(a).Encode(rgb, 16, 16);
        var y = new QwenImage21VaeEncoder(b).Encode(rgb, 16, 16);
        Assert.Equal(y, x);
        var decodedA = new QwenImage21VaeDecoder(a).Decode(x, 1, 1);
        var decodedB = new QwenImage21VaeDecoder(b).Decode(y, 1, 1);
        Assert.Equal(decodedB, decodedA);
        Assert.All(decodedA, value => Assert.True(float.IsFinite(value)));
    }
}
