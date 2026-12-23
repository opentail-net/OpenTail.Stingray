using System.Runtime.CompilerServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.SD3;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Diffusion.StableDiffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Server;

/// <summary>
/// Image generation for <c>POST /v1/images/generations</c>, next to whatever chat model the server runs: the diffusion
/// checkpoint at <see cref="OpenTailStingrayServerOptions.ImageModelPath"/> (<c>STINGRAY_IMAGE_MODEL</c>) is loaded on the
/// first request and kept, and images are made one at a time, on the graphics card or the processor
/// (<see cref="OpenTailStingrayServerOptions.ImageBackend"/>). The pipelines and defaults are those of <c>stingray image</c>.
/// <list type="bullet">
/// <item><b>SDXL family</b> (one file): distilled checkpoints (turbo/lcm in the name) 4 steps, guidance off; others 20
/// steps, guidance 7.5. Needs <c>clip_tokenizer.json</c> beside it.</item>
/// <item><b>Z-Image Turbo</b> (the DiT, e.g. <c>z_image_turbo-Q5_0.gguf</c>): beside it the VAE (<c>ae.safetensors</c>),
/// the Qwen3-4B text encoder (<c>Z-Image-Abliterated*.gguf</c> or <c>Qwen3-4B*.gguf</c>) and <c>z-image-turbo/tokenizer/tokenizer.json</c>.
/// The pipeline's own step count.</item>
/// <item><b>FLUX.1</b> (e.g. <c>flux1-schnell-Q4_K_S.gguf</c>): beside it <c>ae.safetensors</c>, <c>clip_l.safetensors</c>,
/// <c>clip_tokenizer.json</c>, <c>t5xxl*.safetensors</c> and <c>tokenizer_2/tokenizer.json</c> (T5). Schnell 4 steps,
/// dev 20 at guidance 3.5.</item>
/// <item><b>FLUX.2 Klein 4B</b> (<c>flux-2-klein-4b.safetensors</c>, the distilled one): beside it the repository's <c>text_encoder/</c>,
/// <c>tokenizer/</c> and <c>vae/</c> folders. 4 steps, no guidance.</item>
/// <item><b>Stable Diffusion 3.5</b> (e.g. <c>sd3.5_medium-Q4_K_M.gguf</c>): <c>clip_tokenizer.json</c> beside it, and the repository's
/// <c>text_encoder/</c>, <c>text_encoder_2/</c> and <c>vae/</c> folders beside it or in <c>sd35-medium-aux/</c>. T5 is used when
/// <c>t5xxl*.safetensors</c> and <c>tokenizer_2/tokenizer.json</c> are there too. 20 steps at guidance 4.5; turbo 4 steps, no guidance.</item>
/// </list>
/// </summary>
public sealed class ServerImageGenerator : IDisposable
{
    private enum Family { None, Sdxl, ZImage, Flux1, Flux2Klein, Sd3 }

    /// <summary>
    /// The most loop iterations the diffusion code runs at once while an image is made: <c>STINGRAY_IMAGE_THREADS</c>, default 2
    /// (plan 7.7). Measured on this host: chat decode with an image job 9.4 tokens per second alone, 4.0 with no cap, 5.1 at 4,
    /// 5.8 at 2, and the image takes 46 s with no cap, 54 s at 4, 67 s at 2. Chat is the priority, so the default is 2.
    /// </summary>
    internal static int ImageThreads { get; } = ParseImageThreads(Environment.GetEnvironmentVariable("STINGRAY_IMAGE_THREADS"));

    internal static int ParseImageThreads(string? value) =>
        int.TryParse(value, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int n) && n > 0 ? n : 2;

    private readonly string? _modelPath;
    private readonly ServerBackend _backend;
    private readonly SemaphoreSlim _gate = new(1, 1);
    // Held as IDisposable, and every pipeline call sits in a NoInlining method: the diffusion assembly then loads only
    // when an image is actually made, so a server (or test host) without an image model never needs it.
    private IDisposable? _pipeline;
    private IDisposable? _device;
    private readonly CancellationTokenSource _lifetime = new();
    private int _disposed;

    /// <summary>How long <see cref="Dispose"/> waits for an image in progress to stop at its next step.</summary>
    internal TimeSpan DrainTimeout { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Tests only: stand in for loading a checkpoint and for drawing one image to a file (with the per-step callback).</summary>
    internal Func<IDisposable>? LoadOverride { get; init; }
    internal Action<string, Action<int, int>>? DrawOverride { get; init; }

    // The pipelines take no cancellation token, but every one of them calls its progress callback after each denoising step on
    // the drawing thread, so throwing from there stops the image within one step.
    private static Action<int, int> StopWhenCancelled(CancellationToken ct) => (_, _) => ct.ThrowIfCancellationRequested();

    /// <param name="backend">Vulkan: the graphics card, or an error. Auto: the card when there is one with room for the checkpoint, else the processor.</param>
    public ServerImageGenerator(string? modelPath, ServerBackend backend = ServerBackend.Cpu)
    {
        _modelPath = string.IsNullOrWhiteSpace(modelPath) ? null : modelPath;
        _backend = backend;
    }

    /// <summary>
    /// The picture backend the options mean. Left at Auto, pictures stay on the processor when the chat model has layers on a card: the two
    /// would compete for its memory.
    /// </summary>
    internal static ServerBackend BackendFor(OpenTailStingrayServerOptions options) =>
        options.ImageBackend != ServerBackend.Auto ? options.ImageBackend
        : options.Backend == ServerBackend.Cpu || options.NGpuLayers == 0 ? ServerBackend.Auto : ServerBackend.Cpu;

    /// <summary>True when an image model is configured.</summary>
    public bool Configured => _modelPath is not null;

    /// <summary>
    /// The bytes the configured checkpoint and the files its family needs beside it take on disk (plan 7.5: the figure the
    /// automatic memory budgets subtract). An estimate by file size, not a measured allocation. 0 when no checkpoint of a
    /// supported family is configured or it is missing.
    /// </summary>
    public static long FootprintBytes(string? modelPath)
    {
        if (string.IsNullOrWhiteSpace(modelPath) || !File.Exists(modelPath)) return 0;
        var family = FamilyOf(modelPath);
        if (family == Family.None) return 0;
        long total = new FileInfo(modelPath).Length;
        foreach (var (_, path) in Components(family, modelPath))
        {
            if (path is null) continue;
            if (File.Exists(path)) total += new FileInfo(path).Length;
            else if (Directory.Exists(path)) total += new DirectoryInfo(path).EnumerateFiles().Sum(f => f.Length);
        }
        return total;
    }

    /// <summary>The checkpoint's family name, or null when none is configured or it is not recognised.</summary>
    public string? FamilyName => FamilyOf(_modelPath) switch { Family.Sdxl => "SDXL", Family.ZImage => "Z-Image Turbo", Family.Flux1 => "FLUX.1", Family.Flux2Klein => "FLUX.2 Klein 4B", Family.Sd3 => "Stable Diffusion 3.5", _ => null };

    /// <summary>Null when the configured checkpoint, and every file it needs beside it, are present; otherwise why not.</summary>
    public string? Unsupported()
    {
        if (_modelPath is null) return "No image model is configured (set STINGRAY_IMAGE_MODEL).";
        if (_backend == ServerBackend.Cuda) return "The server draws pictures through Vulkan or on the CPU, not through CUDA (STINGRAY_IMAGE_BACKEND).";
        if (!File.Exists(_modelPath)) return $"The image model '{_modelPath}' does not exist.";
        var family = FamilyOf(_modelPath);
        if (family == Family.None)
            return "The server's image route runs SDXL-family, Stable Diffusion 3.5, Z-Image Turbo, FLUX.1 and FLUX.2 Klein 4B checkpoints (FLUX.2 dev, Qwen-Image and "
                   + "video models run with `stingray image`).";
        var missing = Components(family, _modelPath).Where(c => c.Path is null).Select(c => c.Needed).ToList();
        return missing.Count == 0 ? null
            : $"The {FamilyName} checkpoint needs these files in its folder: {string.Join(", ", missing)}.";
    }

    /// <summary>One PNG per seed. <paramref name="steps"/> and <paramref name="guidance"/> below zero take the model's defaults.</summary>
    public async Task<List<byte[]>> GenerateAsync(string prompt, string? negativePrompt, int width, int height, int count,
        int seed, int steps, float guidance, CancellationToken ct)
    {
        if (Unsupported() is { } why) throw new InvalidOperationException(why);
        var family = FamilyOf(_modelPath!);
        var parts = Components(family, _modelPath!).Select(c => c.Path!).ToArray();
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _lifetime.Token);
        ct = linked.Token;
        await _gate.WaitAsync(ct);
        try
        {
            _pipeline ??= LoadOverride is { } load ? load() : LoadPipeline(family, _modelPath!, parts);
            bool distilled = IsDistilled(_modelPath!);
            int baseSeed = seed >= 0 ? seed : Random.Shared.Next(int.MaxValue / 2);
            var images = new List<byte[]>(count);
            for (int i = 0; i < count; i++)
            {
                ct.ThrowIfCancellationRequested();
                string file = Path.Combine(Path.GetTempPath(), $"stingray-image-{Guid.NewGuid():N}.png");
                try
                {
                    var pipeline = _pipeline;
                    int imageSeed = baseSeed + i;
                    var progress = StopWhenCancelled(ct);
                    await Task.Run(() =>
                    {
                        if (DrawOverride is { } draw) { draw(file, progress); return; }
                        // The diffusion loops run at most ImageThreads at once for the length of this image (plan 7.7).
                        using var degree = DiffusionParallel.CapFor(ImageThreads);
                        switch (family)
                        {
                            case Family.Sdxl:
                                GenerateSdxl(pipeline, prompt, negativePrompt, width, height,
                                    steps > 0 ? steps : distilled ? 4 : 20, guidance >= 0f ? guidance : distilled ? 0f : 7.5f,
                                    imageSeed, file, distilled, progress);
                                break;
                            case Family.ZImage:
                                GenerateZImage(pipeline, prompt, width, height, steps > 0 ? steps : -1, imageSeed, file, progress);
                                break;
                            case Family.Flux2Klein:
                                GenerateFlux2Klein(pipeline, prompt, width, height, steps > 0 ? steps : 4, imageSeed, file, progress);
                                break;
                            case Family.Sd3:
                                GenerateSd3(pipeline, prompt, negativePrompt, width, height, steps > 0 ? steps : distilled ? 4 : 20,
                                    guidance >= 0f ? guidance : distilled ? 1f : 4.5f, imageSeed, file, progress);
                                break;
                            default:
                                GenerateFlux(pipeline, prompt, width, height, steps > 0 ? steps : distilled ? 4 : 20,
                                    guidance >= 0f ? guidance : distilled ? 1.0f : 3.5f, imageSeed, file, progress);
                                break;
                        }
                    }, ct);
                    images.Add(await File.ReadAllBytesAsync(file, ct));
                }
                finally
                {
                    try { File.Delete(file); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
            }
            return images;
        }
        finally
        {
            _gate.Release();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private IDisposable LoadPipeline(Family family, string model, string[] p)
    {
        var device = OpenDevice(model);
        try
        {
            IDisposable pipeline = family switch
            {
                Family.Sdxl => SdxlPipeline.Load(model, backend: device),
                Family.ZImage => ZImagePipeline.Load(model, p[0], p[1], p[2], device),
                Family.Flux2Klein => Flux2Pipeline.LoadKlein(model, p[0], p[1], p[2], device),
                Family.Sd3 => Sd3Pipeline.LoadSeparate(p[0], p[1], model, p[2], p[3], device, p[4], p[5]),
                _ => ImagePipeline.Load(model, p[0], p[1], p[2], p[3], p[4], device),
            };
            _device = device;
            return pipeline;
        }
        catch { device?.Dispose(); throw; }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private VulkanBackend? OpenDevice(string model)
    {
        if (_backend == ServerBackend.Cpu) return null;
        VulkanBackend device;
        try { device = new VulkanBackend(); }
        catch when (_backend == ServerBackend.Auto) { return null; }
        // 2 GB for the picture itself: Klein at 512x512 uses 10 GB with 7.4 GB of weights.
        if (_backend != ServerBackend.Auto || (ulong)new FileInfo(model).Length + 2_000_000_000 <= device.VramBytes) return device;
        device.Dispose();
        return null;
    }

    /// <summary>
    /// One picture made from an input image (features plan 6.1, <c>POST /v1/images/edits</c>). SDXL-family checkpoints encode the image,
    /// noise it to <paramref name="strength"/> of the schedule, and denoise it under the prompt. FLUX.2 Klein draws a new picture with
    /// the image beside it, so the prompt is an instruction and <paramref name="strength"/> has no effect. <paramref name="rgb"/> is the image's pixels,
    /// row-major, three bytes per pixel, and must be <paramref name="width"/> x <paramref name="height"/>.
    /// </summary>
    public async Task<byte[]> EditAsync(string prompt, byte[] rgb, int width, int height, float strength, int seed, int steps,
        float guidance, CancellationToken ct)
    {
        if (Unsupported() is { } why) throw new InvalidOperationException(why);
        var family = FamilyOf(_modelPath!);
        if (family is not (Family.Sdxl or Family.Flux2Klein))
            throw new NotSupportedException("Image editing runs on SDXL-family and FLUX.2 Klein 4B checkpoints; the other families are not wired for it yet.");
        if (rgb.Length != checked(width * height * 3))
            throw new ArgumentException($"The image bytes do not match {width}x{height} RGB.");
        float[] planar = ToPlanarRgb(rgb, width, height);

        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _lifetime.Token);
        ct = linked.Token;
        await _gate.WaitAsync(ct);
        try
        {
            _pipeline ??= LoadOverride is { } load ? load() : LoadPipeline(family, _modelPath!, Components(family, _modelPath!).Select(c => c.Path!).ToArray());
            var pipeline = _pipeline;
            bool distilled = IsDistilled(_modelPath!);
            int resolvedSteps = steps > 0 ? steps : distilled ? 4 : 20;
            float resolvedGuidance = guidance >= 0f ? guidance : distilled ? 0f : 7.5f;
            string file = Path.Combine(Path.GetTempPath(), $"stingray-edit-{Guid.NewGuid():N}.png");
            try
            {
                var progress = StopWhenCancelled(ct);
                await Task.Run(() =>
                {
                    if (DrawOverride is { } draw) { draw(file, progress); return; }
                    // Same cap as for a new image, so an edit leaves cores for chat too (plan 7.7).
                    using var degree = DiffusionParallel.CapFor(ImageThreads);
                    if (family == Family.Flux2Klein)
                        GenerateFlux2Klein(pipeline, prompt, width, height, steps > 0 ? steps : 4, seed, file, progress, planar);
                    else
                        EditSdxl(pipeline, prompt, width, height, resolvedSteps, resolvedGuidance, seed, file, distilled, planar, strength, progress);
                }, ct);
                return await File.ReadAllBytesAsync(file, ct);
            }
            finally
            {
                try { File.Delete(file); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>Interleaved RGB bytes to the planar float layout the SDXL pipeline takes (0..1).</summary>
    internal static float[] ToPlanarRgb(byte[] rgb, int width, int height)
    {
        int area = width * height;
        var planar = new float[3 * area];
        for (int i = 0; i < area; i++)
        {
            planar[i] = rgb[i * 3] / 255f;
            planar[area + i] = rgb[i * 3 + 1] / 255f;
            planar[2 * area + i] = rgb[i * 3 + 2] / 255f;
        }
        return planar;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void EditSdxl(IDisposable pipeline, string prompt, int width, int height, int steps, float guidance, int seed,
        string file, bool distilled, float[] initRgb, float strength, Action<int, int> progress) =>
        ((SdxlPipeline)pipeline).Generate(prompt, null, width, height, steps, guidance, seed, outputPath: file,
            schedulerType: distilled ? DiffusionSchedulerType.EulerAncestral : DiffusionSchedulerType.Euler,
            timestepSpacing: distilled ? TimestepSpacing.Trailing : TimestepSpacing.Linspace,
            initImageRgb: initRgb, strength: strength, progress: progress);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateSdxl(IDisposable pipeline, string prompt, string? negativePrompt, int width, int height,
        int steps, float guidance, int seed, string file, bool distilled, Action<int, int> progress) =>
        ((SdxlPipeline)pipeline).Generate(prompt, negativePrompt, width, height, steps, guidance, seed, outputPath: file,
            schedulerType: distilled ? DiffusionSchedulerType.EulerAncestral : DiffusionSchedulerType.Euler,
            timestepSpacing: distilled ? TimestepSpacing.Trailing : TimestepSpacing.Linspace, progress: progress);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateZImage(IDisposable pipeline, string prompt, int width, int height, int steps, int seed, string file, Action<int, int> progress) =>
        ((ZImagePipeline)pipeline).Generate(prompt, width, height, steps, seed, file, progress: progress);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateSd3(IDisposable pipeline, string prompt, string? negativePrompt, int width, int height, int steps, float guidance,
        int seed, string file, Action<int, int> progress) =>
        ((Sd3Pipeline)pipeline).Generate(prompt, negativePrompt, width, height, steps, guidance, seed, file, progress);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateFlux(IDisposable pipeline, string prompt, int width, int height, int steps, float guidance, int seed, string file, Action<int, int> progress) =>
        ((ImagePipeline)pipeline).Generate(prompt, width, height, steps, guidance, seed, file, progress);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateFlux2Klein(IDisposable pipeline, string prompt, int width, int height, int steps, int seed, string file, Action<int, int> progress,
        float[]? picture = null) =>
        ((Flux2Pipeline)pipeline).Generate(new Flux2GenerationRequest
        {
            Prompt = prompt, Width = width, Height = height, Steps = steps, Guidance = 1f, Seed = seed, OutputPath = file, Progress = progress,
            ReferenceImagesRgb = picture is null ? null : [picture],
        });

    private static Family FamilyOf(string? path)
    {
        if (path is null) return Family.None;
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        if (IsSdxlFamily(path)) return Family.Sdxl;
        if ((n.Contains("z_image") || n.Contains("z-image") || n.Contains("zimage")) && !n.Contains("abliterated")) return Family.ZImage;
        if (n.Contains("flux") && !n.Contains("flux2") && !n.Contains("flux.2") && !n.Contains("flux-2")) return Family.Flux1;
        // The distilled 4B only: the 9B has other sizes, and the undistilled "base" needs guidance passes the pipeline does not run.
        if (n.Contains("klein") && !n.Contains("9b") && !n.Contains("base") && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            return Family.Flux2Klein;
        if (n.Contains("sd3") || n.Contains("sd-3") || n.Contains("sd_3")) return Family.Sd3;
        return Family.None;
    }

    /// <summary>The extra files a family needs, found beside the checkpoint; Path null when missing, empty when missing but optional.</summary>
    private static List<(string Needed, string? Path)> Components(Family family, string modelPath)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".";
        string? First(params string[] candidates)
        {
            foreach (string c in candidates)
            {
                if (c.Contains('*'))
                {
                    string? hit = Directory.EnumerateFiles(dir, c).OrderBy(f => f, StringComparer.Ordinal).FirstOrDefault();
                    if (hit is not null) return hit;
                }
                else if (File.Exists(Path.Combine(dir, c))) return Path.Combine(dir, c);
            }
            return null;
        }
        string? Folder(string name, string holds)
        {
            string folder = Path.Combine(dir, name);
            return Directory.Exists(folder) && Directory.EnumerateFiles(folder, holds).Any() ? folder : null;
        }
        string? Sd3Part(string folder, params string[] names) =>
            First([.. names.Select(n => Path.Combine(folder, n)), .. names.Select(n => Path.Combine("sd35-medium-aux", folder, n))]);
        return family switch
        {
            Family.Sdxl => [("clip_tokenizer.json", First("clip_tokenizer.json"))],
            Family.ZImage =>
            [
                ("ae.safetensors (VAE)", First("ae.safetensors")),
                ("Z-Image-Abliterated*.gguf or Qwen3-4B*.gguf (text encoder)", First("Z-Image-Abliterated*.gguf", "Qwen3-4B*.gguf")),
                ("z-image-turbo/tokenizer/tokenizer.json", First(Path.Combine("z-image-turbo", "tokenizer", "tokenizer.json"))),
            ],
            Family.Flux1 =>
            [
                ("ae.safetensors (VAE)", First("ae.safetensors")),
                ("clip_l.safetensors", First("clip_l.safetensors")),
                ("clip_tokenizer.json", First("clip_tokenizer.json")),
                ("t5xxl*.safetensors", First("t5xxl*.safetensors")),
                ("tokenizer_2/tokenizer.json (T5)", First(Path.Combine("tokenizer_2", "tokenizer.json"))),
            ],
            Family.Flux2Klein =>
            [
                ("text_encoder/ (Qwen3-4B)", Folder("text_encoder", "*.safetensors")),
                ("tokenizer/", Folder("tokenizer", "*.json")),
                ("vae/diffusion_pytorch_model.safetensors", First(Path.Combine("vae", "diffusion_pytorch_model.safetensors"))),
            ],
            Family.Sd3 =>
            [
                ("text_encoder/model.safetensors (CLIP-L)", Sd3Part("text_encoder", "model.fp16.safetensors", "model.safetensors")),
                ("text_encoder_2/model.safetensors (CLIP-G)", Sd3Part("text_encoder_2", "model.fp16.safetensors", "model.safetensors")),
                ("vae/diffusion_pytorch_model.safetensors", Sd3Part("vae", "diffusion_pytorch_model.safetensors")),
                ("clip_tokenizer.json", First("clip_tokenizer.json")),
                ("t5xxl*.safetensors", First("t5xxl*.safetensors") ?? ""),
                ("tokenizer_2/tokenizer.json (T5)", First(Path.Combine("tokenizer_2", "tokenizer.json")) ?? ""),
            ],
            _ => [],
        };
    }

    // The CLI's own name heuristics (ImageCommand.IsSdxl / IsDistilled), kept identical so both pick the same defaults.
    internal static bool IsSdxlFamily(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("sdxl") || n.Contains("sd_xl") || n.Contains("sd-xl") || n.Contains("ssd-1b") || n.Contains("ssd1b")
            || n.Contains("segmind") || n.Contains("ponyxl") || n.Contains("animagine") || n.Contains("juggernautxl") || n.Contains("realvisxl");
    }

    internal static bool IsDistilled(string path)
    {
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        return n.Contains("schnell") || n.Contains("turbo") || n.Contains("lcm");
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _lifetime.Cancel();
        // An image in progress uses the pipeline's memory. If it does not stop in time, leave the memory to process exit
        // rather than free it underneath the drawing thread.
        if (!_gate.Wait(DrainTimeout)) return;
        _pipeline?.Dispose();
        _pipeline = null;
        _device?.Dispose();
        _device = null;
    }
}
