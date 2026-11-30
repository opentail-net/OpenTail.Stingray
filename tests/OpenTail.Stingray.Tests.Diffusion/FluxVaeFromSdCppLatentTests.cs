using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Pipeline;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the FLUX 4-step blur (AFK loop 2026-11-30): decodes the final latent that sd.cpp dumps before its VAE decode
// (SD_DUMP_LATENT_PATH, the denoised x_0, 16 x 64 x 64 float32 in C, H, W order) with OUR FLUX VAE, and writes the image. Comparing
// it with sd.cpp's own image for the same latent separates the decoder from the sampler. Fails if the dump is missing.
public sealed class FluxVaeFromSdCppLatentTests : HeavyTestBase
{
    [Fact]
    public void DecodeSdCppSchnellLatent_OurVae()
    {
        string latentPath = Path.Combine(Path.GetTempPath(), "sdcpp_schnell_x0_16x64x64.f32");
        Assert.True(File.Exists(latentPath), $"missing sd.cpp latent dump at {latentPath}");
        string? vaePath = ModelLocator.Find("ae.safetensors");
        Assert.True(vaePath is not null, "ae.safetensors not found in any model root");

        var raw = File.ReadAllBytes(latentPath);
        var latent = new float[raw.Length / 4];
        Buffer.BlockCopy(raw, 0, latent, 0, raw.Length);
        Assert.Equal(16 * 64 * 64, latent.Length);

        var vae = new VaeDecoder(SafetensorsLoader.Open(vaePath!), new CpuBackend());
        var pixels = vae.Decode(latent, 64, 64);
        string outPath = Path.Combine(Path.GetTempPath(), "flux_schnell_from_sdcpp_latent_ourvae.png");
        PngWriter.Write(outPath, pixels, 512, 512);
        Assert.True(File.Exists(outPath), $"expected output at {outPath}");
    }
}
