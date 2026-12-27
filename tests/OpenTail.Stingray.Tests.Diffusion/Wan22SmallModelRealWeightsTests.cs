using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Diffusion.Wan;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// FastWan 2.2 5B with its real files. The text against the makers' code (transformers 5.7.0, 32 bits); the transformer against stable-diffusion.cpp (checkout 3c7d6a5, its 16-bit arithmetic off):
/// "a red fox trots through fresh snow", 256x256, 5 pictures (2 compressed), seed 7. The reference was given our text, as its own differs from the makers' and this model magnifies that:
/// at the third level 0.1% in the input is 1.2% in the result (2026-12-26).
/// </summary>
public sealed class Wan22SmallModelRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const int Words = 9, Frames = 2, Side = 16;

    private static string Require(string path)
    {
        var found = AudioTestPaths.FindModelFile(path) ?? (File.Exists(Path.Combine(@"F:\_models", path)) ? Path.Combine(@"F:\_models", path) : null);
        Assert.SkipUnless(found is not null, $"{path} is not on this PC");
        return found!;
    }

    private static float[] Golden(string name)
    {
        var bytes = File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/Wan22SdCppGolden/" + name)!);
        if (name.EndsWith(".f32", StringComparison.Ordinal)) return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        var values = new float[bytes.Length / 2];
        TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<byte, Half>(bytes), values);
        return values;
    }

    private static double Distance(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, ours.Length);
        double off = 0, all = 0;
        for (int i = 0; i < ours.Length; i++) (off, all) = (off + ((double)ours[i] - reference[i]) * (ours[i] - reference[i]), all + (double)reference[i] * reference[i]);
        return Math.Sqrt(off / all);
    }

    private static float[] Text()
    {
        var text = new float[WanPipeline.TextRows * WanModel.TextDim];
        Golden("text.f32").CopyTo(text, 0);
        return text;
    }

    [Fact]
    public void PromptStates_MatchTheMakersCode()
    {
        var tokens = T5Tokenizer.FromFile(Require("diffusion/wan2.1/umt5-tokenizer.json"), maxLen: WanPipeline.TextRows).Tokenize("a red fox trots through fresh snow");
        Assert.Equal(Words, tokens.Length);
        using var reader = new UMT5Encoder(Require("diffusion/wan2.1/models_t5_umt5-xxl-enc-bf16.safetensors"));
        double distance = Distance(reader.Encode(tokens), Golden("text.f32"));
        output.WriteLine($"relative L2 {distance:F6}");
        Assert.True(distance < 0.0002, $"relative L2 {distance:F6}");
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void OneStep_MatchesTheReference(bool onDevice, bool fromPicture)
    {
        using var device = onDevice ? new VulkanBackend() : null;
        using var model = new WanModel(GgufWeightLoader.Open(Require("video/wan2.2-5b/FastWan2.2-TI2V-5B-q8_0.gguf")), backend: device);
        var (noise, text, watch) = (Golden("noise.f32"), Text(), Stopwatch.StartNew());
        var reference = Golden(fromPicture ? "from_picture.f16" : "one_step.f16");
        // The reference's result holds the start picture as its first frame, unchanged, and that is what the step was given.
        void PutStart(float[] to)
        {
            const int Places = Side * Side;
            for (int c = 0; fromPicture && c < model.Channels; c++) reference.AsSpan(c * Frames * Places, Places).CopyTo(to.AsSpan(c * Frames * Places));
        }
        PutStart(noise);
        float[] velocity;
        if (device is null) velocity = model.Forward(noise, 1000f, text, Frames, Side, Side, cleanFirstFrame: fromPicture);
        else
        {
            var weights = model.GetOrCreateGpuWeights();
            var (cos, sin) = WanRoPE.Compute3DRoPECompact(Frames, Side / 2, Side / 2, headDim: model.HeadDim);
            using var space = new WanGpuWorkspace(device, Frames * Side * Side / 4, model.Dim, model.FfnDim, model.NumLayers, WanPipeline.TextRows, cos, sin, headDim: model.HeadDim, patchValues: model.PatchValues, cleanTokens: fromPicture ? Side * Side / 4 : 0);
            model.PrecomputeCrossKvCacheGpu(text, space, weights, device);
            velocity = model.ForwardGpu(noise, 1000f, text, Frames, Side, Side, space, weights, device);
        }
        var picture = new float[noise.Length];
        for (int i = 0; i < picture.Length; i++) picture[i] = noise[i] - velocity[i];
        PutStart(picture);
        double distance = Distance(picture, reference);
        output.WriteLine($"{watch.Elapsed.TotalSeconds:F1} s, relative L2 {distance:F5}");
        Assert.True(distance < 0.006, $"relative L2 {distance:F5}");
    }

    /// <summary>The three levels that FastWan was trained for, without fresh noise in between.</summary>
    [Fact]
    public void ThreeSteps_MatchTheReference()
    {
        using var model = new WanModel(GgufWeightLoader.Open(Require("video/wan2.2-5b/FastWan2.2-TI2V-5B-q8_0.gguf")));
        float[] x = Golden("noise.f32"), text = Text(), levels = [1f, 0.757f, 0.522f, 0f];
        for (int step = 0; step < 3; step++)
        {
            var velocity = model.Forward(x, levels[step] * 1000f, text, Frames, Side, Side);
            for (int i = 0; i < x.Length; i++) x[i] += (levels[step + 1] - levels[step]) * velocity[i];
        }
        double distance = Distance(x, Golden("three_steps.f16"));
        output.WriteLine($"relative L2 {distance:F5}");
        Assert.True(distance < 0.12, $"relative L2 {distance:F5}");
    }
}
