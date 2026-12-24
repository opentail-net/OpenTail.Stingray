using OpenTail.Stingray.Cli;

namespace OpenTail.Stingray.Tests.Cli;

/// <summary>Picture model families whose names contain each other's.</summary>
public sealed class ImageRoutingTests
{
    [Theory]
    [InlineData("Krea-2-Turbo-Q4_K_M.gguf", true)]
    [InlineData("krea2_turbo.gguf", true)]
    [InlineData("Krea-2-Base-Q4_K_M.gguf", true)]       // Raw, the undistilled base
    [InlineData("krea2_raw-Q4_K_M.gguf", true)]
    [InlineData("flux1-krea-dev-Q4_K_S.gguf", false)]   // a FLUX.1
    [InlineData("qwen-image-2.1-turbo-Q4_K_M.gguf", false)]
    public void Krea2_IsToldFromFlux1Krea(string file, bool expected) => Assert.Equal(expected, ImageCommand.IsKrea2("F:/models/krea-2-turbo/" + file));
}
