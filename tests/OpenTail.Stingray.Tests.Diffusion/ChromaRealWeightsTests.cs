using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Chroma;
using OpenTail.Stingray.Diffusion.TextEncoders;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Chroma1 with its real files, against stable-diffusion.cpp (checkout 3c7d6a5, everything on the processor, the same files): "a red fox sitting in fresh snow, morning light",
/// seed 7, one step from noise to the picture, without guidance.
/// </summary>
public sealed class ChromaRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const string Prompt = "a red fox sitting in fresh snow, morning light";

    private static string Require(string name)
    {
        var path = AudioTestPaths.FindModelFile(name);
        Assert.SkipUnless(path is not null, $"{name} is not on this PC");
        return path!;
    }

    private static float[] Golden(string name)
    {
        var halves = MemoryMarshal.Cast<byte, Half>(File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/ChromaSdCppGolden/" + name + ".f16")!));
        var values = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, values);
        return values;
    }

    private static double Distance(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, ours.Length);
        double off = 0, all = 0;
        for (int i = 0; i < ours.Length; i++) (off, all) = (off + ((double)ours[i] - reference[i]) * (ours[i] - reference[i]), all + (double)reference[i] * reference[i]);
        return Math.Sqrt(off / all);
    }

    private static IWeightLoader Open(string path) => path.EndsWith(".gguf", StringComparison.Ordinal) ? GgufWeightLoader.Open(path) : SafetensorsLoader.Open(path);

    /// <summary>A file without its mark that the words are numbered (only the newest Radiance has it), as the reference does not know that.</summary>
    private sealed class Unnumbered(IWeightLoader file) : IWeightLoader
    {
        public bool Contains(string name) => name != "__sequential__" && file.Contains(name);
        public float[] ReadF32(string name) => file.ReadF32(name);
        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols) => file.TryGetRaw(name, out dataPtr, out byteLen, out dtype, out rows, out cols);
        public bool TryGetHalf(string name, out nint data, out long count) => file.TryGetHalf(name, out data, out count);
        public void ReleasePages() => file.ReleasePages();
        public void Dispose() => file.Dispose();
    }

    /// <summary>The words, their end mark and one row of padding.</summary>
    [Fact]
    public void PromptStates_MatchTheReference()
    {
        string reader = Require("t5xxl_fp8_e4m3fn.safetensors");
        var watch = Stopwatch.StartNew();
        var tokenizer = T5Tokenizer.FromFile(Path.Combine(Path.GetDirectoryName(reader)!, "tokenizer_2", "tokenizer.json"), maxLen: int.MaxValue);
        using var t5 = new T5Encoder(reader);
        var tokens = ChromaPipeline.WithPadding(tokenizer.Tokenize(Prompt), out int words, out _);
        Assert.Equal((13, 14), (words, tokens.Length));
        double distance = Distance(t5.Encode(tokens, words), Golden("cond"));
        output.WriteLine($"{watch.Elapsed.TotalSeconds:F1} s with loading, relative L2 {distance:F5}");
        Assert.True(distance < 0.003, $"relative L2 {distance:F5}");
    }

    [Theory]
    [InlineData("Chroma1-HD-Q4_K_M.gguf", "hd", false)]
    [InlineData("Chroma1-HD-Q4_K_M.gguf", "hd", true)]
    [InlineData("Chroma1-HD-Flash-Q4_K_M.gguf", "flash", true)]
    [InlineData("Chroma1-Base-Q4_K_M.gguf", "base", true)]
    [InlineData("Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf", "radiance", false)]
    [InlineData("Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf", "radiance", true)]
    [InlineData("latest_x0_full_20M_dataset_run_1024.safetensors", "radiance_newest", false)]
    public void OneStep_MatchesTheReference(string file, string name, bool onTheChip)
    {
        const int side = 128;
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new ChromaModel(new Unnumbered(Open(Require(file))), device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        int size = side / model.Params.VaeScaleFactor;
        var watch = Stopwatch.StartNew();
        model.Prepare(size, size, Golden("cond"));
        double prepared = watch.Elapsed.TotalSeconds;
        float[] noise = Golden(model.Params.IsPixelSpace ? "noise_pixels" : "noise"), ours = model.Forward(noise, 1f);
        double step = watch.Elapsed.TotalSeconds - prepared, distance = Distance(ours, Golden(name + "_velocity"));
        output.WriteLine($"{name} on the {(onTheChip ? "chip" : "processor")}: {prepared:F1} s to prepare, step {step:F1} s, relative L2 {distance:F4}");
        Assert.True(distance < 0.02, $"relative L2 {distance:F4}");
    }
}
