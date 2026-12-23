using System.Diagnostics;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Real-weight FLUX.2 Klein 4B generation: the root DiT checkpoint, the Qwen3-4B text encoder, and the VAE from the
// Klein repository folder. Klein is step-distilled, so each step is one transformer pass with no classifier-free guidance.
public sealed class Flux2KleinEndToEndTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a white table";

    private readonly ITestOutputHelper _output;

    public Flux2KleinEndToEndTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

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

    private static (string Dit, string TextEncoder, string Tokenizer, string Vae)? FindKlein()
    {
        string? dit = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        if (dit is null) return null;
        string dir = Path.GetDirectoryName(dit)!;
        string te = Path.Combine(dir, "text_encoder");
        string tok = Path.Combine(dir, "tokenizer");
        string vae = Path.Combine(dir, "vae", "diffusion_pytorch_model.safetensors");
        if (!Directory.Exists(te) || !Directory.Exists(tok) || !File.Exists(vae)) return null;
        return (dit, te, tok, vae);
    }

    private void Run(int size, int steps, bool vulkan, string outFile)
    {
        var files = FindKlein();
        Assert.SkipUnless(files is not null, "FLUX.2 Klein checkpoint folder (DiT, text_encoder, tokenizer, vae) not found in any _models folder");

        VulkanBackend? backend = vulkan ? new VulkanBackend() : null;
        try
        {
            var swLoad = Stopwatch.StartNew();
            using var pipeline = Flux2Pipeline.LoadKlein(files!.Value.Dit, files.Value.TextEncoder, files.Value.Tokenizer, files.Value.Vae, backend);
            swLoad.Stop();
            Log($"[KleinE2E {outFile}] load {swLoad.Elapsed.TotalSeconds:F1} s");

            string outputPath = Path.Combine(Path.GetTempPath(), outFile);
            var swGen = Stopwatch.StartNew();
            var rgb = pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = Prompt,
                Width = size,
                Height = size,
                Steps = steps,
                Guidance = 1f,
                Seed = 42,
                OutputPath = outputPath,
                Progress = (step, total) => Log($"[KleinE2E {outFile}] step {step}/{total}"),
            });
            swGen.Stop();
            Log($"[KleinE2E {outFile}] generate {size}x{size}, {steps} steps, {(vulkan ? "Vulkan" : "CPU")}: {swGen.Elapsed.TotalSeconds:F1} s");

            Assert.True(rgb.Length > 0);
            int nonFinite = 0;
            foreach (float v in rgb) if (!float.IsFinite(v)) nonFinite++;
            Assert.Equal(0, nonFinite);
            Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
        }
        finally
        {
            backend?.Dispose();
        }
    }

    [Fact]
    public void Klein_RealWeights_Smoke_64x64_2Steps_Cpu()
        => Run(size: 64, steps: 2, vulkan: false, outFile: "klein_smoke_64_cpu.png");

    [Fact]
    public void Klein_RealWeights_512_4Steps_Cpu()
        => Run(size: 512, steps: 4, vulkan: false, outFile: "klein_512_4steps_cpu.png");

    [Fact]
    public void Klein_RealWeights_512_4Steps_Vulkan()
        => Run(size: 512, steps: 4, vulkan: true, outFile: "klein_512_4steps_vulkan.png");

    /// <summary>
    /// The prompt as an instruction on a picture: the background changes colour and the middle, where the subject is, stays. The picture
    /// is a plain red disc on white, so both can be measured.
    /// </summary>
    [Fact]
    public void Klein_RealWeights_Edit_KeepsTheSubjectAndChangesWhatTheInstructionNames()
    {
        var files = FindKlein();
        Assert.SkipUnless(files is not null, "FLUX.2 Klein checkpoint folder not found in any _models folder");
        const int size = 256;
        var picture = new float[3 * size * size];
        for (int i = 0; i < size * size; i++)
        {
            int dy = i / size - size / 2, dx = i % size - size / 2;
            bool disc = dx * dx + dy * dy < 70 * 70;
            picture[i] = disc ? 0.85f : 1f;
            picture[size * size + i] = picture[2 * size * size + i] = disc ? 0.1f : 1f;
        }

        string outputPath = Path.Combine(Path.GetTempPath(), "klein_edit_256_cpu.png");
        using var pipeline = Flux2Pipeline.LoadKlein(files!.Value.Dit, files.Value.TextEncoder, files.Value.Tokenizer, files.Value.Vae);
        var sw = Stopwatch.StartNew();
        float[] rgb = pipeline.Generate(new Flux2GenerationRequest
        {
            Prompt = "Change the white background to solid blue. Keep the red circle exactly as it is.",
            Width = size, Height = size, Steps = 4, Guidance = 1f, Seed = 42, OutputPath = outputPath, ReferenceImagesRgb = [picture],
        });
        Log($"[KleinE2E edit] {size}x{size}, 4 steps, CPU: {sw.Elapsed.TotalSeconds:F1} s");

        double Channel(int c, int from, int side) =>
            Enumerable.Range(0, side * side).Average(k => (double)rgb[(c * size + from + k / side) * size + from + k % side]);
        (double R, double G, double B) Mean(int from, int side) => (Channel(0, from, side), Channel(1, from, side), Channel(2, from, side));
        var middle = Mean(size / 2 - 20, 40);
        var corner = Mean(8, 32);
        Log($"[KleinE2E edit] middle {middle}, corner {corner}");
        Assert.True(middle.R > 0.6 && middle.G < 0.4 && middle.B < 0.4, $"the red circle changed: {middle}");
        Assert.True(corner.B > corner.R + 0.25, $"the background is not blue: {corner}");
    }

    // Golden-noise control: the sd.cpp fixture's noise (seed 42, 256 squared), so the result can be compared with sd-cli's
    // four-step Klein image from the same seed. Per-step log enabled.
    [Fact]
    public void Klein_RealWeights_256_4Steps_Cpu_GoldenNoise()
    {
        var files = FindKlein();
        Assert.SkipUnless(files is not null, "FLUX.2 Klein checkpoint folder not found in any _models folder");
        string? golden = FindRepoPath("tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "Flux2SdCppGolden");
        Assert.SkipUnless(golden is not null, "sd.cpp golden fixture not found");

        string outputPath = Path.Combine(Path.GetTempPath(), "klein_256_4steps_golden_cpu.png");
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_INJECT_NOISE_PATH", Path.Combine(golden!, "noise.f32"));
        Environment.SetEnvironmentVariable("STINGRAY_FLUX2_STEP_LOG", "1");
        try
        {
            using var pipeline = Flux2Pipeline.LoadKlein(files!.Value.Dit, files.Value.TextEncoder, files.Value.Tokenizer, files.Value.Vae);
            pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = Prompt,
                Width = 256,
                Height = 256,
                Steps = 4,
                Guidance = 1f,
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
    // Time-sensitivity control for the Klein DiT: the same latent and text at timesteps 1000 and 700. A DiT that uses its
    // timestep changes its velocity clearly; a small change would mean the Klein timestep pathway is not reaching the blocks.
    [Fact]
    public void Klein_Dit_OutputDependsOnTimestep()
    {
        var files = FindKlein();
        Assert.SkipUnless(files is not null, "FLUX.2 Klein checkpoint folder not found in any _models folder");

        const int side = 16;
        int nImg = side * side;
        const int nTxt = 32;
        var rng = new Random(7);
        var img = new float[nImg * 128];
        for (int i = 0; i < img.Length; i++) img[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var txt = new float[nTxt * 7680];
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

        using var weights = OpenTail.Stingray.Core.SafetensorsLoader.Open(files!.Value.Dit);
        using var transformer = new OpenTail.Stingray.Diffusion.Flux2.Flux2DiT(weights, OpenTail.Stingray.Diffusion.Flux2.Flux2Params.Klein4B);
        var v1 = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 1000f, 1f, null);
        var v2 = transformer.Forward(img, imgPos, null, null, txt, txtPos, Array.Empty<float>(), 700f, 1f, null);

        double dd = 0, n1 = 0;
        for (int i = 0; i < v1.Length; i++) { double d = v1[i] - v2[i]; dd += d * d; n1 += (double)v1[i] * v1[i]; }
        double rel = Math.Sqrt(dd / n1);
        Console.WriteLine($"[Klein timestep control] relative change of the velocity from t=1000 to t=700: {rel:F4}");
        Assert.True(rel > 0.01, $"Klein velocity barely changes with the timestep: relative change {rel}");
    }
}
