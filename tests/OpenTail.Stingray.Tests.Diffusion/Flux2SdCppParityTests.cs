using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// FLUX.2 [dev] end to end (real Mistral-Small-3.2 conditioning + DiT) against stable-diffusion.cpp
/// (<c>sd-cli --backend cpu</c>, the vendored <c>examples/stable-diffusion.cpp</c> with its git-ignored dump patches;
/// docs/102 #13). Fixture (<c>TestData/Flux2SdCppGolden</c>): the reference's initial noise and its latent after ONE
/// Euler step (sigma 1 -> 0, so velocity = noise - latent) for "a red apple on a wooden table", 256², guidance 3.5,
/// seed 42, real <c>flux2-dev-Q4_K_S.gguf</c>. The conditioning (512 x 15360, ~31 MB) is not committed: this test
/// encodes the prompt with the real Mistral checkpoint, so it also covers <see cref="Flux2TextConditioning"/>.
/// </summary>
public sealed class Flux2SdCppParityTests : HeavyTestBase
{
    private static string? FindRepoPath(params string[] parts)
    {
        var dir = Directory.GetCurrentDirectory();
        for (int i = 0; i < 8; i++)
        {
            var p = Path.Combine([dir, .. parts]);
            if (File.Exists(p) || Directory.Exists(p)) return p;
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
    public void OneStepVelocity_MatchesSdCppCpu()
    {
        // Checkpoints live in the _models folders on any drive (ModelLocator), not in the repository.
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        string? mistral = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        string? vae = ModelLocator.FindDeep("flux2-vae.safetensors");
        string? golden = FindRepoPath("tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux2SdCppGolden");
        Assert.SkipUnless(dit is not null && mistral is not null && vae is not null && golden is not null,
            "FLUX.2 DiT/Mistral/VAE checkpoints or the sd.cpp fixture not found");

        string noisePath = Path.Combine(golden!, "noise.f32");
        var noise = ReadFloats(noisePath);
        var refLatent = ReadFloats(Path.Combine(golden!, "latent_1step_cpu.f32"));
        string tmp = Path.Combine(Path.GetTempPath(), $"flux2_sdcpp_parity_{Environment.ProcessId}");
        Directory.CreateDirectory(tmp);
        string oursPath = Path.Combine(tmp, "latent.f32");

        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", noisePath);
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_DUMP_LATENT_PATH", oursPath);
        try
        {
            using var pipeline = Flux2Pipeline.Load(dit!, mistral!, vae!);
            pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = "a red apple on a wooden table",
                Width = 256,
                Height = 256,
                Steps = 1,
                Guidance = 3.5f,
                Seed = 42,
                OutputPath = Path.Combine(tmp, "out.png"),
            });
        }
        finally
        {
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", null);
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_DUMP_LATENT_PATH", null);
        }

        var ours = ReadFloats(oursPath);
        Assert.Equal(refLatent.Length, ours.Length);
        double dot = 0, nr = 0, no = 0, diff = 0;
        for (int i = 0; i < noise.Length; i++)
        {
            double r = noise[i] - refLatent[i], o = noise[i] - ours[i];
            dot += r * o; nr += r * r; no += o * o; diff += (r - o) * (r - o);
        }
        double cos = dot / Math.Sqrt(nr * no), rel = Math.Sqrt(diff / nr), normRatio = Math.Sqrt(no / nr);
        Console.WriteLine($"[FLUX.2 vs sd.cpp CPU] 1-step velocity cosine {cos:F6}, relative L2 {rel:F4}, norm ratio {normRatio:F4}");
        Assert.True(cos > 0.999, $"cosine {cos:F6}");
        Assert.InRange(normRatio, 0.98, 1.02);
    }
    // Multi-step control: the same golden noise (seed 42, 256 squared) through four Euler steps on Vulkan, so the image can be
    // compared with sd-cli's four-step dev image from the same seed.
    [Fact]
    public void Flux2Dev_256_4Steps_Vulkan_InjectedNoise()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        string? mistral = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        string? vae = ModelLocator.FindDeep("flux2-vae.safetensors");
        string? golden = FindRepoPath("tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux2SdCppGolden");
        Assert.SkipUnless(dit is not null && mistral is not null && vae is not null && golden is not null,
            "FLUX.2 dev checkpoints or the sd.cpp fixture not found");

        string noisePath = Path.Combine(golden!, "noise.f32");
        string outputPath = Path.Combine(Path.GetTempPath(), "flux2_dev_256_4steps_ours.png");
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", noisePath);
        try
        {
            using var backend = new VulkanBackend();
            using var pipeline = Flux2Pipeline.Load(dit!, mistral!, vae!, ditBackend: backend);
            pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = "a red apple on a wooden table",
                Width = 256,
                Height = 256,
                Steps = 4,
                Guidance = 3.5f,
                Seed = 42,
                OutputPath = outputPath,
            });
        }
        finally
        {
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", null);
        }
        Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
    }
    // Same four-step dev run as above, on the CPU, with the per-step log enabled.
    [Fact]
    public void Flux2Dev_256_4Steps_Cpu_InjectedNoise_StepLog()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        string? mistral = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        string? vae = ModelLocator.FindDeep("flux2-vae.safetensors");
        string? golden = FindRepoPath("tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux2SdCppGolden");
        Assert.SkipUnless(dit is not null && mistral is not null && vae is not null && golden is not null,
            "FLUX.2 dev checkpoints or the sd.cpp fixture not found");

        string outputPath = Path.Combine(Path.GetTempPath(), "flux2_dev_256_4steps_cpu_ours.png");
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", Path.Combine(golden!, "noise.f32"));
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_STEP_LOG", "1");
        try
        {
            using var pipeline = Flux2Pipeline.Load(dit!, mistral!, vae!);
            pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = "a red apple on a wooden table",
                Width = 256,
                Height = 256,
                Steps = 4,
                Guidance = 3.5f,
                Seed = 42,
                OutputPath = outputPath,
            });
        }
        finally
        {
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", null);
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_STEP_LOG", null);
        }
        Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
    }
    // Time-sensitivity control: the same latent and text through the dev DiT at two timesteps. A DiT that uses its timestep
    // should give clearly different velocities; near-identical outputs would mean the timestep pathway is dead.
    [Fact]
    public void Flux2Dev_Dit_OutputDependsOnTimestep()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        Assert.SkipUnless(dit is not null, "FLUX.2 dev DiT not found in any _models folder");

        const int side = 16; // 256 px: 16 x 16 patch tokens
        int nImg = side * side;
        const int nTxt = 32;
        var rng = new Random(7);
        var img = new float[nImg * 128];
        for (int i = 0; i < img.Length; i++) img[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var txt = new float[nTxt * 15360];
        for (int i = 0; i < txt.Length; i++) txt[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;

        var imgPos = new int[nImg * 4];
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++)
            {
                int k = y * side + x;
                imgPos[k * 4 + 1] = y;
                imgPos[k * 4 + 2] = x;
            }
        var txtPos = new int[nTxt * 4];
        for (int i = 0; i < nTxt; i++) txtPos[i * 4 + 3] = i;

        using var weights = GgufWeightLoader.Open(dit!);
        using var transformer = new Flux2DiT(weights, new Flux2Params());
        var v1 = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 1000f, 3.5f, null);
        var v2 = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 700f, 3.5f, null);

        double dd = 0, n1 = 0;
        for (int i = 0; i < v1.Length; i++) { double d = v1[i] - v2[i]; dd += d * d; n1 += (double)v1[i] * v1[i]; }
        double rel = Math.Sqrt(dd / n1);
        Console.WriteLine($"[Flux2Dev timestep control] relative change of the velocity from t=1000 to t=700: {rel:F4}");
        Assert.True(rel > 0.01, $"velocity barely changes with the timestep: relative change {rel}");
    }
    // Stale-state control: the pipeline updates the latent in place and passes the same array every step. The DiT output
    // after an in-place change must equal the output for a fresh copy of the same values; if not, something is cached by
    // reference and the denoising loop sees step one's latent at every step.
    [Fact]
    public void Flux2Dev_Dit_FollowsInPlaceLatentChange()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        Assert.SkipUnless(dit is not null, "FLUX.2 dev DiT not found in any _models folder");

        const int side = 16;
        int nImg = side * side;
        const int nTxt = 32;
        var rng = new Random(7);
        var img = new float[nImg * 128];
        for (int i = 0; i < img.Length; i++) img[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var txt = new float[nTxt * 15360];
        for (int i = 0; i < txt.Length; i++) txt[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.1f;
        var imgPos = new int[nImg * 4];
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++)
            {
                int k = y * side + x;
                imgPos[k * 4 + 1] = y;
                imgPos[k * 4 + 2] = x;
            }
        var txtPos = new int[nTxt * 4];
        for (int i = 0; i < nTxt; i++) txtPos[i * 4 + 3] = i;

        using var weights = GgufWeightLoader.Open(dit!);
        using var transformer = new Flux2DiT(weights, new Flux2Params());

        _ = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 1000f, 3.5f, null);
        for (int i = 0; i < img.Length; i++) img[i] += 0.3f * (float)(rng.NextDouble() * 2.0 - 1.0);
        var vInPlace = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 1000f, 3.5f, null);
        var fresh = (float[])img.Clone();
        var vFresh = transformer.Forward(fresh, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 1000f, 3.5f, null);

        double dd = 0, n1 = 0;
        for (int i = 0; i < vFresh.Length; i++) { double d = vInPlace[i] - vFresh[i]; dd += d * d; n1 += (double)vFresh[i] * vFresh[i]; }
        double rel = Math.Sqrt(dd / n1);
        Console.WriteLine($"[Flux2Dev stale-state control] in-place vs fresh copy, relative difference: {rel:E3}");
        Assert.True(rel < 1e-4, $"output depends on cached state, not the current latent: relative difference {rel}");
    }
    // Two-step control: one evaluation at sigma < 1 after the first step. Same golden noise, Vulkan.
    [Fact]
    public void Flux2Dev_256_2Steps_Vulkan_InjectedNoise()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        string? mistral = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        string? vae = ModelLocator.FindDeep("flux2-vae.safetensors");
        string? golden = FindRepoPath("tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux2SdCppGolden");
        Assert.SkipUnless(dit is not null && mistral is not null && vae is not null && golden is not null,
            "FLUX.2 dev checkpoints or the sd.cpp fixture not found");

        string outputPath = Path.Combine(Path.GetTempPath(), "flux2_dev_256_2steps_ours.png");
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", Path.Combine(golden!, "noise.f32"));
        try
        {
            using var backend = new VulkanBackend();
            using var pipeline = Flux2Pipeline.Load(dit!, mistral!, vae!, ditBackend: backend);
            pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = "a red apple on a wooden table",
                Width = 256,
                Height = 256,
                Steps = 2,
                Guidance = 3.5f,
                Seed = 42,
                OutputPath = outputPath,
            });
        }
        finally
        {
            Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", null);
        }
        Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
    }
}
