using System.Diagnostics;
using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Port of stable-diffusion.cpp's <c>MT19937RNG::randn</c> (examples/stable-diffusion.cpp/src/core/rng_mt19937.hpp), the
/// torch-CPU-style normal generator that <c>sd-cli --rng cpu</c> uses. Only the size-16-or-more path is ported (every
/// FLUX latent is larger). It is test-only; the production sampler keeps its own RNG.
/// </summary>
internal static class TorchCpuMt19937
{
    private const int N = 624;
    private const int M = 397;
    private const uint MatrixA = 0x9908b0dfU;
    private const uint UMask = 0x80000000U;
    private const uint LMask = 0x7fffffffU;

    /// <summary>Normal samples for <paramref name="n"/> values from <paramref name="seed"/>, in flat (C, H, W) order.</summary>
    public static float[] Randn(ulong seed, int n)
    {
        if (n < 16) throw new ArgumentOutOfRangeException(nameof(n), "Only the size >= 16 path of rng_mt19937.hpp is ported.");
        var engine = new Engine(seed);
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = UniformReal24(engine.NextUInt32());
        for (int i = 0; i <= n - 16; i += 16) NormalFill16(data, i);
        if (n % 16 != 0)
        {
            int off = n - 16;
            for (int i = 0; i < 16; i++) data[off + i] = UniformReal24(engine.NextUInt32());
            NormalFill16(data, off);
        }
        return data;
    }

    /// <summary><c>uniform_real&lt;float&gt;</c> over [0, 1): 24 random bits scaled by 2^-24.</summary>
    private static float UniformReal24(uint val) => (val & ((1u << 24) - 1)) * (1.0f / (1u << 24));

    /// <summary><c>normal_fill_16</c>: Box-Muller on pairs (j, j + 8) within one block of 16.</summary>
    private static void NormalFill16(float[] data, int o)
    {
        for (int j = 0; j < 8; j++)
        {
            float u1 = 1.0f - data[o + j];
            float u2 = data[o + j + 8];
            float r = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float theta = 2.0f * 3.14159265358979323846f * u2;
            data[o + j] = r * MathF.Cos(theta);
            data[o + j + 8] = r * MathF.Sin(theta);
        }
    }

    private sealed class Engine
    {
        private readonly uint[] _state = new uint[N];
        private int _left = 1;
        private uint _next;

        public Engine(ulong seed)
        {
            _state[0] = (uint)(seed & 0xffffffffU);
            for (int j = 1; j < N; j++)
            {
                uint prev = _state[j - 1];
                _state[j] = unchecked(1812433253U * (prev ^ (prev >> 30)) + (uint)j);
            }
        }

        private static uint MixBits(uint u, uint v) => (u & UMask) | (v & LMask);

        private static uint Twist(uint u, uint v) => (MixBits(u, v) >> 1) ^ ((v & 1) != 0 ? MatrixA : 0U);

        private void NextState()
        {
            _left = N;
            _next = 0;
            int p = 0;
            for (int j = N - M + 1; --j != 0; p++)
                _state[p] = _state[p + M] ^ Twist(_state[p], _state[p + 1]);
            for (int j = M; --j != 0; p++)
                _state[p] = _state[p + M - N] ^ Twist(_state[p], _state[p + 1]);
            _state[p] = _state[p + M - N] ^ Twist(_state[p], _state[0]);
        }

        public uint NextUInt32()
        {
            if (--_left == 0) NextState();
            uint y = _state[_next++];
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c5680U;
            y ^= (y << 15) & 0xefc60000U;
            y ^= y >> 18;
            return y;
        }
    }
}

/// <summary>Weight-free checks of the test-only port: deterministic, and close to a standard normal at 65,536 samples.</summary>
public sealed class TorchCpuMt19937Tests
{
    [Fact]
    public void Randn_IsDeterministic_ForASeed()
    {
        var a = TorchCpuMt19937.Randn(42, 16 * 64 * 64);
        var b = TorchCpuMt19937.Randn(42, 16 * 64 * 64);
        Assert.Equal(a, b);
    }

    [Fact]
    public void Randn_IsApproximatelyStandardNormal()
    {
        var x = TorchCpuMt19937.Randn(42, 16 * 64 * 64);
        double mean = x.Average(v => (double)v);
        double variance = x.Average(v => ((double)v - mean) * ((double)v - mean));
        Assert.InRange(mean, -0.03, 0.03);
        Assert.InRange(variance, 0.97, 1.03);
    }
}

/// <summary>
/// FLUX.1-dev parity harness: the same prompt, size, steps, guidance and seed as <c>sd-cli --rng cpu</c>, with the noise
/// injected from the port above, so the two images can be compared on the same initial latent. Fails when a checkpoint is missing.
/// </summary>
public sealed class FluxSdCppNoiseParityTests : HeavyTestBase
{
    private const string InjectVariable = "STINGRAY_FLUX_INJECT_NOISE_PATH";

    [Fact]
    public void GenerateApple_4Steps_FluxDev_Cpu_SdCppMt19937Noise() =>
        GenerateApple("flux1-dev-Q4_K_S.gguf", 3.5f, 4, "flux_dev_apple_sdcppnoise_cpu_20261130.png");

    /// <summary>Schnell (4-step distilled, no guidance input, no shift in BFL's sampler): the control for the 4-step blur question.</summary>
    [Fact]
    public void GenerateApple_4Steps_FluxSchnell_Cpu_SdCppMt19937Noise() =>
        GenerateApple("flux1-schnell-Q4_K_S.gguf", 1.0f, 4, "flux_schnell_apple_sdcppnoise_4step_cpu_20261130.png");

    /// <summary>One denoising step (sigmas 1.0 to 0.0): one DiT forward and one Euler update, no accumulated drift. Compared with sd-cli
    /// --steps 1 --sigmas 1.0,0.0 through the latent dumps (STINGRAY_FLUX_DUMP_LATENT_PATH here, SD_DUMP_LATENT_PATH in sd.cpp).</summary>
    [Fact]
    public void GenerateApple_1Step_FluxSchnell_Cpu_SdCppMt19937Noise() =>
        GenerateApple("flux1-schnell-Q4_K_S.gguf", 1.0f, 1, "flux_schnell_apple_sdcppnoise_1step_cpu_20261130.png");

    /// <summary>The same one step on Vulkan (FP16 weights dequantised, FP32 activations, no Q8_K activation quantisation): tests
    /// whether the CPU quantised-activation path is the source of the one-step gap.</summary>
    [Fact]
    public void GenerateApple_1Step_FluxSchnell_Vulkan_SdCppMt19937Noise() =>
        GenerateApple("flux1-schnell-Q4_K_S.gguf", 1.0f, 1, "flux_schnell_apple_sdcppnoise_1step_vulkan_20261130.png", useVulkan: true);

    /// <summary>The regime FLUX.1-dev is meant for (the Generate doc: "20-28 = dev quality").</summary>
    [Fact]
    public void GenerateApple_20Steps_FluxDev_Cpu_SdCppMt19937Noise() =>
        GenerateApple("flux1-dev-Q4_K_S.gguf", 3.5f, 20, "flux_dev_apple_sdcppnoise_20step_cpu_20261130.png");

    private void GenerateApple(string ditFileName, float guidance, int steps, string outputFileName, bool useVulkan = false)
    {
        string? ditPath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find(ditFileName);
        string? vaePath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("ae.safetensors");
        string? clipPath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("clip_l.safetensors");
        string? clipTok = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("clip_tokenizer.json");
        string? t5Path = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("t5xxl_fp8_e4m3fn.safetensors");
        string? t5Tok = OpenTail.Stingray.Engine.Verification.ModelLocator.Find(Path.Combine("tokenizer_2", "tokenizer.json"));

        Assert.True(ditPath is not null && vaePath is not null && clipPath is not null
            && clipTok is not null && t5Path is not null && t5Tok is not null,
            "FLUX.1-dev parity run needs flux1-dev-Q4_K_S.gguf plus the schnell VAE, CLIP and T5 files in a model root.");

        // 512x512 -> latent 16 x 64 x 64, flat (C, H, W), the same order sd.cpp's randn fills.
        var noise = TorchCpuMt19937.Randn(42, 16 * 64 * 64);
        string noisePath = Path.Combine(Path.GetTempPath(), "flux_dev_sdcpp_mt19937_noise_seed42_512.f32");
        var bytes = new byte[noise.Length * 4];
        Buffer.BlockCopy(noise, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(noisePath, bytes);

        string outputPath = Path.Combine(Path.GetTempPath(), outputFileName);
        if (File.Exists(outputPath)) File.Delete(outputPath);

        string? previous = Environment.GetEnvironmentVariable(InjectVariable);
        Environment.SetEnvironmentVariable(InjectVariable, noisePath);
        try
        {
            var swLoad = Stopwatch.StartNew();
            IComputeBackend backend = useVulkan ? new VulkanBackend() : new CpuBackend();
            using IDisposable? ownedBackend = backend as IDisposable;
            using var pipeline = ImagePipeline.Load(ditPath!, vaePath!, clipPath!, clipTok!, t5Path!, t5Tok!, backend);
            swLoad.Stop();
            Console.WriteLine($"[FluxDevParity CPU] Pipeline load took {swLoad.ElapsedMilliseconds} ms");

            var swGen = Stopwatch.StartNew();
            pipeline.Generate(
                prompt: "a red apple on a wooden table",
                width: 512,
                height: 512,
                steps: steps,
                guidance: guidance,
                seed: 42,
                outputPath: outputPath);
            swGen.Stop();
            Console.WriteLine($"[FluxDevParity CPU] pipeline.Generate ({steps} steps 512x512, guidance 3.5, sd.cpp MT19937 noise) took {swGen.ElapsedMilliseconds} ms ({swGen.Elapsed.TotalSeconds:F1}s) -> {outputPath}");
        }
        finally
        {
            Environment.SetEnvironmentVariable(InjectVariable, previous);
        }

        Assert.True(File.Exists(outputPath), $"Expected output file at {outputPath}");
    }
}
