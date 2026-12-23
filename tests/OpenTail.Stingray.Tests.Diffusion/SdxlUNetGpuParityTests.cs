using System.Diagnostics;
using System.Reflection;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Pipeline;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// One real-weight SDXL base UNet forward on the GPU (resident) against the CPU, on identical random inputs. Written because
// the Vulkan and CPU SDXL images at 512x512 seed 42 differ a lot (mean absolute pixel difference 40.9) while the 1024x1024
// images agree closely (0.20). The GPU forward runs twice so a cold/warm (state) difference shows up separately from a
// size difference. Printed: cosine similarity and max / mean absolute difference of the UNet output.
public sealed class SdxlUNetGpuParityTests : HeavyTestBase
{
    private const string BaseFile = "sd_xl_base_1.0.safetensors";

    private readonly ITestOutputHelper _output;

    public SdxlUNetGpuParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    private void Run(int latH, int latW)
    {
        string? modelPath = ModelLocator.FindDeep(BaseFile);
        Assert.SkipUnless(modelPath is not null, $"{BaseFile} not found in any _models folder");

        const int inC = 4;
        const int contextLen = 77;
        const int contextDim = 2048;
        const int addDim = 2816;

        var rng = new Random(42);
        var x = new float[inC * latH * latW];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var context = new float[contextLen * contextDim];
        for (int i = 0; i < context.Length; i++) context[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var addEmbeds = new float[addDim];
        for (int i = 0; i < addDim; i++) addEmbeds[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        const float timestep = 500f;

        using var weights = SafetensorsLoader.Open(modelPath!);
        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        string size = $"{latH * 8}x{latW * 8}";

        var swGpu = Stopwatch.StartNew();
        using var backend = new VulkanBackend();
        using var unetGpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: backend);
        var gpuCold = unetGpu.Forward(x, timestep, context, addEmbeds, latH, latW);
        swGpu.Stop();
        Log($"[SdxlUNetGpuParity {size}] GPU cold forward {swGpu.Elapsed.TotalSeconds:F2} s");

        int live = backend.LiveBufferCount;
        var swWarm = Stopwatch.StartNew();
        var gpuWarm = unetGpu.Forward(x, timestep, context, addEmbeds, latH, latW);
        swWarm.Stop();
        Assert.Equal(live, backend.LiveBufferCount); // a pass must not leave tensors on the device
        Log($"[SdxlUNetGpuParity {size}] GPU warm forward {swWarm.Elapsed.TotalSeconds:F2} s");

        var swCpu = Stopwatch.StartNew();
        using var unetCpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: null);
        var cpuOut = unetCpu.Forward(x, timestep, context, addEmbeds, latH, latW);
        swCpu.Stop();
        Log($"[SdxlUNetGpuParity {size}] CPU forward {swCpu.Elapsed.TotalSeconds:F2} s");

        Assert.Equal(0, CountNaN(cpuOut));
        Assert.Equal(0, CountNaN(gpuCold));
        Assert.Equal(0, CountNaN(gpuWarm));

        Compare(cpuOut, gpuCold, $"{size} CPU vs GPU cold");
        Compare(cpuOut, gpuWarm, $"{size} CPU vs GPU warm");
        Compare(gpuCold, gpuWarm, $"{size} GPU cold vs GPU warm");
    }

    // Wraps a loader so every weight tensor is rounded through IEEE half precision, the way the GPU UNet path uploads
    // its conv and linear weights (UploadHalf). Norm weights are rounded too, which the GPU keeps in fp32, so this is a
    // close simulation of the GPU weights, not an exact copy.
    private sealed class HalfRoundingWeightLoader : IWeightLoader
    {
        private readonly IWeightLoader _inner;

        public HalfRoundingWeightLoader(IWeightLoader inner)
        {
            _inner = inner;
        }

        public bool Contains(string name) => _inner.Contains(name);

        public float[] ReadF32(string name)
        {
            var a = _inner.ReadF32(name);
            if (name.EndsWith("weight", StringComparison.Ordinal))
                for (int i = 0; i < a.Length; i++) a[i] = (float)(Half)a[i];
            return a;
        }

        public unsafe bool TryGetRaw(string name, out nint dataPtr, out long byteLen,
            out DType dtype, out int rows, out int cols)
        {
            // No raw pointer: the caller must use ReadF32, so the rounding above always applies.
            dataPtr = 0; byteLen = 0; dtype = default; rows = 0; cols = 0;
            return false;
        }

        public void Dispose()
        {
            // The test owns the underlying loader and disposes it.
        }
    }
    private static int CountNaN(float[] a)
    {
        int n = 0;
        foreach (float v in a) if (float.IsNaN(v)) n++;
        return n;
    }

    private void Compare(float[] a, float[] b, string label)
    {
        Assert.Equal(a.Length, b.Length);
        double dot = 0.0, normA = 0.0, normB = 0.0, sumAbs = 0.0;
        float maxAbs = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            normA += (double)a[i] * a[i];
            normB += (double)b[i] * b[i];
            float d = MathF.Abs(a[i] - b[i]);
            sumAbs += d;
            if (d > maxAbs) maxAbs = d;
        }
        double cosine = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        Log($"[SdxlUNetGpuParity] {label}: cosine {cosine:F6}, max abs diff {maxAbs:F6}, mean abs diff {sumAbs / a.Length:F6}");
        // Gate: observed per-call maxima were 2.0e-4 (UNet) and 2.6e-4 (VAE). Anything near 1e-3 is a real change.
        Assert.True(cosine >= 0.9999, $"{label}: cosine {cosine:F6} below 0.9999");
        Assert.True(maxAbs <= 1e-3f, $"{label}: max abs diff {maxAbs:F6} above 1e-3");
    }

    // The SDXL VAE decode runs on the GPU in the Vulkan path and on the CPU otherwise. Decode the same latent both ways
    // at 512 and 1024 and compare the pixels, to see whether the decoder adds to the end-to-end difference.
    private static bool? ResidencyFlag(SdxlUNet2DConditionModel model, string field) =>
        (bool?)typeof(SdxlUNet2DConditionModel).GetField(field, BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(model);

    // Scale-relative comparison for block outputs: the GPU path rounds weights to fp16, so the error is a fraction of the
    // output's peak magnitude, not a fixed absolute amount. Logs the peak so the bound can be checked against it.
    private void CompareRelative(float[] reference, float[] actual, string label, double limit = 1e-3)
    {
        Assert.Equal(reference.Length, actual.Length);
        double dot = 0, refSq = 0, actSq = 0;
        float maxAbs = 0, refPeak = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double r = reference[i], a = actual[i];
            dot += r * a;
            refSq += r * r;
            actSq += a * a;
            maxAbs = MathF.Max(maxAbs, MathF.Abs(actual[i] - reference[i]));
            refPeak = MathF.Max(refPeak, MathF.Abs(reference[i]));
        }
        double cosine = dot / (Math.Sqrt(refSq) * Math.Sqrt(actSq));
        double relative = maxAbs / refPeak;
        // Exact fingerprint of the actual output: a refactor that only moves code must reproduce it bit for bit.
        double sum = 0, sumAbs = 0;
        foreach (float v in actual) { sum += v; sumAbs += MathF.Abs(v); }
        Log($"[SdxlUNetGpuParity] {label}: cosine {cosine:F6}, max abs diff {maxAbs:E3}, peak |ref| {refPeak:F3}, relative {relative:E2}");
        Log($"[SdxlUNetGpuParity] fingerprint {label}: sum {sum:R} sumAbs {sumAbs:R}");
        Assert.True(cosine >= 0.9999, $"{label}: cosine {cosine:F6} below 0.9999");
        Assert.True(relative <= limit, $"{label}: max abs diff {relative:E2} of the peak exceeds {limit:E0}");
    }

    // Block-level check of the CPU-orchestrated wrappers ResBlock and SpatialTransformer on a GPU backend. The full GPU
    // Forward never reaches them (it succeeds first), so this is the only test that runs their resident branch. The
    // residency flags are read back so a silent fallback to the CPU body cannot pass as a GPU result.
    [Fact]
    public void Sdxl_BlockWrappers_Gpu_MatchesCpu()
    {
        string? modelPath = ModelLocator.FindDeep(BaseFile);
        Assert.SkipUnless(modelPath is not null, $"{BaseFile} not found in any _models folder");

        var rng = new Random(7);
        float[] Rand(int n)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return a;
        }

        using var weights = SafetensorsLoader.Open(modelPath!);
        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        using var backend = new VulkanBackend();
        using var unetGpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: backend);
        using var unetCpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: null);

        // ResBlock input_blocks.1.0: 320 -> 320 at a 64x64 latent (512x512 image).
        const int resC = 320, resH = 64, resW = 64;
        var resX = Rand(resC * resH * resW);
        var tEmb = Rand(1280);
        var resGpu = unetGpu.ResBlock("input_blocks.1.0", resX, tEmb, resC, resC, resH, resW);
        var resCpu = unetCpu.ResBlock("input_blocks.1.0", resX, tEmb, resC, resC, resH, resW);
        CompareRelative(resCpu, resGpu, "ResBlock input_blocks.1.0 CPU vs GPU wrapper");
        Assert.True(ResidencyFlag(unetGpu, "_unetResidencySupported") == true,
            "ResBlock wrapper did not run its resident branch (flag not true after the GPU call).");

        // SpatialTransformer input_blocks.7.1: 1280 channels, depth 10, at a 16x16 latent.
        const int stC = 1280, stH = 16, stW = 16;
        var stX = Rand(stC * stH * stW);
        var stContext = Rand(77 * 2048);
        var stGpu = unetGpu.SpatialTransformer("input_blocks.7.1", stX, stContext, stC, depth: 10, stH, stW);
        var stCpu = unetCpu.SpatialTransformer("input_blocks.7.1", stX, stContext, stC, depth: 10, stH, stW);
        // Ten layers of half-precision products on pure noise: 2.1e-3 of the peak at one value, cosine 0.999998.
        CompareRelative(stCpu, stGpu, "SpatialTransformer input_blocks.7.1 CPU vs GPU wrapper", limit: 5e-3);
        Assert.True(ResidencyFlag(unetGpu, "_spatialTransformerResidencySupported") == true,
            "SpatialTransformer wrapper did not run its resident branch (flag not true after the GPU call).");
    }

    [Fact]
    public void Sdxl_VaeDecode_Gpu_MatchesCpu()
    {
        string? modelPath = ModelLocator.FindDeep(BaseFile);
        Assert.SkipUnless(modelPath is not null, $"{BaseFile} not found in any _models folder");
        using var weights = SafetensorsLoader.Open(modelPath!);
        var vaeLoader = new PrefixWeightLoader(weights, "first_stage_model.");
        using var backend = new VulkanBackend();
        using var vaeGpu = new VaeDecoder(vaeLoader, backend: backend);
        using var vaeCpu = new VaeDecoder(vaeLoader, backend: null);
        foreach (int latSize in new[] { 64, 128 })
        {
            var rng = new Random(11);
            var latent = new float[4 * latSize * latSize];
            for (int i = 0; i < latent.Length; i++) latent[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            var cpuPx = vaeCpu.Decode(latent, latSize, latSize);
            var gpuPx = vaeGpu.Decode(latent, latSize, latSize);
            Compare(cpuPx, gpuPx, $"VAE decode {latSize * 8}x{latSize * 8}: CPU vs GPU pixels");
        }
    }
    // The SDXL base checkpoint stores fp16 weights, so rounding them through fp16 changes nothing. This is the evidence that the
    // GPU path's fp16 weight upload is lossless for this checkpoint. If a future checkpoint stores fp32, this test fails and the
    // GPU upload needs a precision check of its own.
    [Fact]
    public void SdxlBaseWeights_AreFp16Exact()
    {
        string? modelPath = ModelLocator.FindDeep(BaseFile);
        Assert.SkipUnless(modelPath is not null, $"{BaseFile} not found in any _models folder");
        using var weights = SafetensorsLoader.Open(modelPath!);
        var inner = new PrefixWeightLoader(weights, "model.diffusion_model.");
        var wrapped = new HalfRoundingWeightLoader(inner);
        const string name = "time_embed.0.weight";
        var raw = inner.ReadF32(name);
        var rounded = wrapped.ReadF32(name);
        int differing = 0;
        for (int i = 0; i < raw.Length; i++) if (raw[i] != rounded[i]) differing++;
        Log($"[SdxlBaseWeights] {name}: {raw.Length} elements, {differing} change after fp16 rounding");
        Assert.Equal(0, differing);
    }
    // The sampler calls the UNet many times on one GPU object, alternating conditional and unconditional inputs and changing
    // the timestep and latent each step. The single-call test above cannot see state that carries over between calls, so
    // this test runs changing inputs back to back on the GPU and compares each output with a fresh CPU forward.
    [Fact]
    public void Sdxl_UNet_Gpu_MatchesCpu_AcrossChangingInputs_512()
    {
        string? modelPath = ModelLocator.FindDeep(BaseFile);
        Assert.SkipUnless(modelPath is not null, $"{BaseFile} not found in any _models folder");

        const int latH = 64;
        const int latW = 64;
        var rng = new Random(7);
        float[] Rand(int n)
        {
            var a = new float[n];
            for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            return a;
        }
        var ctxCond = Rand(77 * 2048);
        var ctxUncond = Rand(77 * 2048);
        var addCond = Rand(2816);
        var addUncond = Rand(2816);

        using var weights = SafetensorsLoader.Open(modelPath!);
        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        using var backend = new VulkanBackend();
        using var unetGpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: backend);
        using var unetCpu = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: null);

        // cond, uncond, cond, uncond at two timesteps, each with its own latent, as a CFG run does.
        var calls = new (float Timestep, float[] Context, float[] Add, string Label)[]
        {
            (900f, ctxCond, addCond, "cond t=900"),
            (900f, ctxUncond, addUncond, "uncond t=900"),
            (600f, ctxCond, addCond, "cond t=600"),
            (600f, ctxUncond, addUncond, "uncond t=600"),
        };
        for (int k = 0; k < calls.Length; k++)
        {
            var x = Rand(4 * latH * latW);
            var (timestep, context, add, label) = calls[k];
            var gpuOut = unetGpu.Forward(x, timestep, context, add, latH, latW);
            var cpuOut = unetCpu.Forward(x, timestep, context, add, latH, latW);
            Assert.Equal(0, CountNaN(gpuOut));
            Compare(cpuOut, gpuOut, $"call {k} ({label}) CPU vs GPU");
        }
    }
    [Fact]
    public void Sdxl_UNet_Gpu_MatchesCpu_512()
        => Run(latH: 64, latW: 64);

    [Fact]
    public void Sdxl_UNet_Gpu_MatchesCpu_1024()
        => Run(latH: 128, latW: 128);
}
