using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>SDXL's two prompt readers with their matrices multiplied in the mapped file, against the same matrices unpacked first.</summary>
public sealed class ClipHalfInFileTests(ITestOutputHelper output) : HeavyTestBase
{
    /// <summary>A loader that has nothing in half precision to offer.</summary>
    private sealed class Unpacked(IWeightLoader inner) : IWeightLoader
    {
        public bool Contains(string name) => inner.Contains(name);
        public float[] ReadF32(string name) => inner.ReadF32(name);
        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols) =>
            inner.TryGetRaw(name, out dataPtr, out byteLen, out dtype, out rows, out cols);
        public void Dispose() { }
    }

    private double Difference(string what, float[] want, float[] got)
    {
        double relative = WanConverterOnDeviceTests.RelativeError(want, got);
        output.WriteLine($"{what}: relative difference {relative:E2}, largest {want.Zip(got, (a, b) => Math.Abs(a - b)).Max():E2} of {want.Max(Math.Abs):F1}");
        return relative;
    }

    [Fact]
    public void SdxlTurbo_ReadsThePromptTheSame()
    {
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("sd_xl_turbo_1.0_fp16.safetensors");
        if (path is null) Assert.Skip("sd_xl_turbo_1.0_fp16.safetensors not found.");
        using var file = SafetensorsLoader.Open(path);
        int[] tokens = [49406, 550, 896, 32493, 593, 320, 1579, 11122, 5050, 320, 9057, 2292, 49407];

        var l = new PrefixWeightLoader(file, "conditioner.embedders.0.transformer.");
        var (_, wantL, _) = new ClipLEncoder(new Unpacked(l)).Encode(tokens);
        var (_, gotL, _) = new ClipLEncoder(l).Encode(tokens);
        var g = new PrefixWeightLoader(file, "conditioner.embedders.1.model.");
        var (wantG, wantPooled) = new OpenClipGEncoder(new Unpacked(g)).Encode(tokens);
        var (gotG, gotPooled) = new OpenClipGEncoder(g).Encode(tokens);

        double worst = Math.Max(Difference("CLIP-L", wantL, gotL), Math.Max(Difference("CLIP-G", wantG, gotG), Difference("CLIP-G pooled", wantPooled, gotPooled)));
        Assert.True(worst < 1e-5, $"relative difference {worst:E2}");
    }
}
