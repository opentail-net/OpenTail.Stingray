using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// First real-weight GPU-vs-CPU parity check for <see cref="QwenImageModel.ForwardGpu"/>
/// (docs/094 Phase 2's first GPU port for this model). Same discipline as every other model's
/// first GPU parity test in this codebase (e.g. <c>Sd3BaselineTests.TestSd35GpuVsCpuParity</c>,
/// <c>FluxGpuVsCpuForwardBisectDebugTest</c>) -- run this and inspect the real cosine/maxDiff
/// numbers BEFORE trusting any timing number for this GPU path.
/// </summary>
public sealed class QwenImageGpuParityTests : HeavyTestBase
{
    private readonly ITestOutputHelper _output;

    public QwenImageGpuParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static string? FindModelPath(string fileName) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(fileName);

    private static string? FindGoldenDir()
    {
        var dir = Directory.GetCurrentDirectory();
        for (int i = 0; i < 8; i++)
        {
            var p = Path.Combine(dir, "tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "QwenImageSdCppGolden");
            if (Directory.Exists(p)) return p;
            var parent = Directory.GetParent(dir);
            if (parent is null) break;
            dir = parent.FullName;
        }
        return null;
    }

    private static float[] ReadFloats(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var arr = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, arr, 0, bytes.Length);
        return arr;
    }

    [Fact]
    public void TestQwenImageGpuVsCpuParity()
    {
        string? modelPath = FindModelPath("qwen-image-Q3_K_S.gguf");
        if (modelPath is null)
        {
            _output.WriteLine("[QwenImageGpuParityTests] Checkpoint missing, skipping.");
            return;
        }

        using var cpuWeights = GgufWeightLoader.Open(modelPath);
        using var cpuModel = new QwenImageModel(cpuWeights);
        using var vulkan = new VulkanBackend();
        using var gpuWeights = GgufWeightLoader.Open(modelPath);
        using var gpuModel = new QwenImageModel(gpuWeights, backend: vulkan);

        // Real sd.cpp noise and Qwen2.5-VL conditioning (QwenImageSdCppParityTests' fixture). The earlier synthetic
        // context (uniform [0, 0.1]) became unrepresentative once txt_norm was applied (2026-09-27): it rescales that
        // all-positive input to unit RMS, far from what a real prompt produces.
        const int latH = 32, latW = 32, latC = 16;
        string? golden = FindGoldenDir();
        Assert.SkipUnless(golden is not null, "TestData/QwenImageSdCppGolden not found");
        var latent = ReadFloats(Path.Combine(golden!, "noise.f32"));
        var textContext = ReadFloats(Path.Combine(golden!, "cond.f32"));
        Assert.Equal(latC * latH * latW, latent.Length);

        // The second shape has equally many tokens in other places: the position table on the device must follow.
        foreach (var (h, w) in new[] { (latH, latW), (latH / 2, latW * 2) })
        {
            var swGpu = Stopwatch.StartNew();
            var gpuOut = gpuModel.Forward(latent, 1000f, textContext, h, w);
            swGpu.Stop();
            var swCpu = Stopwatch.StartNew();
            var cpuOut = cpuModel.Forward(latent, 1000f, textContext, h, w);
            swCpu.Stop();

            float cosSim = System.Numerics.Tensors.TensorPrimitives.CosineSimilarity<float>(gpuOut, cpuOut);
            string msg = $"[QwenImageParity] {h}x{w}: GPU {swGpu.Elapsed.TotalSeconds:F2} s, CPU {swCpu.Elapsed.TotalSeconds:F2} s, cosine {cosSim:F6}";
            _output.WriteLine(msg);
            Console.WriteLine(msg);
            Assert.True(cosSim > 0.9999, $"{h}x{w}: cosine {cosSim:F6}"); // 0.9966 until 2026-12-24: the chip left out biases and the processor rounded inputs to 8 bits
        }
    }
}
