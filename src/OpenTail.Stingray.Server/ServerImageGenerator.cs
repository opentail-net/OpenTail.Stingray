using System.Runtime.CompilerServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Chroma;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.Flux3Klein;
using OpenTail.Stingray.Diffusion.Ideogram;
using OpenTail.Stingray.Diffusion.Krea2;
using OpenTail.Stingray.Diffusion.MageFlow;
using OpenTail.Stingray.Diffusion.MiniMaxH3Image;
using OpenTail.Stingray.Diffusion.MossImage;
using OpenTail.Stingray.Diffusion.QwenImage21;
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
/// <item><b>SDXL family</b> (one file): distilled checkpoints (turbo, lcm or lightning in the name) few steps and little or no guidance; others 20
/// steps, guidance 5. Needs <c>clip_tokenizer.json</c> beside it.</item>
/// <item><b>Z-Image Turbo</b> (the DiT, e.g. <c>z_image_turbo-Q5_0.gguf</c>): beside it the VAE (<c>ae.safetensors</c>),
/// the Qwen3-4B text encoder (<c>Z-Image-Abliterated*.gguf</c> or <c>Qwen3-4B*.gguf</c>) and <c>z-image-turbo/tokenizer/tokenizer.json</c>.
/// The pipeline's own step count.</item>
/// <item><b>FLUX.1</b> (e.g. <c>flux1-schnell-Q4_K_S.gguf</c>): beside it <c>ae.safetensors</c>, <c>clip_l.safetensors</c>,
/// <c>clip_tokenizer.json</c>, <c>t5xxl*.safetensors</c> and <c>tokenizer_2/tokenizer.json</c> (T5). Schnell 4 steps,
/// dev 20 at guidance 3.5.</item>
/// <item><b>FLUX.2 Klein</b>, 4B or 9B (the distilled ones, safetensors or GGUF): beside it the repository's <c>text_encoder/</c>,
/// <c>tokenizer/</c> and <c>vae/</c> folders, or a <c>Qwen3-4B*.gguf</c> (<c>Qwen3-8B*.gguf</c> for the 9B) and <c>flux2-vae.safetensors</c>,
/// which may also be one folder up. 4 steps, no guidance.</item>
/// <item><b>Stable Diffusion 3.5</b> (e.g. <c>sd3.5_medium-Q4_K_M.gguf</c>): <c>clip_tokenizer.json</c> beside it, and the repository's
/// <c>text_encoder/</c>, <c>text_encoder_2/</c> and <c>vae/</c> folders beside it or in <c>sd35-medium-aux/</c>. T5 is used when
/// <c>t5xxl*.safetensors</c> and <c>tokenizer_2/tokenizer.json</c> are there too. 20 steps at guidance 4.5; turbo 4 steps, no guidance.</item>
/// <item><b>Krea-2</b>, <b>FLUX.3 Klein</b> and <b>Mage-Flow Turbo</b>: a Qwen3-VL 4B GGUF that reads the prompt and the model's own VAE file, beside the checkpoint, one
/// folder up or in a folder next to its own (<see cref="ModelFiles.Beside"/>). The model's own steps and guidance.</item>
/// <item><b>Qwen-Image 2.1</b> (GGUF): as those, with a Qwen3-VL 8B; it also edits pictures when the reader's <c>mmproj*.gguf</c> lies beside it.
/// Turbo always takes its 8 steps.</item>
/// <item><b>Mage-Flow Edit Turbo</b>: as Mage-Flow Turbo, with the reader's <c>mmproj*.gguf</c>. It only changes pictures.</item>
/// <item><b>MiniMax-H3-Image</b> (GGUF): as Krea-2, and P-H3's connector in <c>p-h3-text-connector/</c> beside it; it also edits pictures when the reader's
/// <c>mmproj*.gguf</c> lies beside it. 6 steps, no guidance.</item>
/// <item><b>MOSS-Image</b> (GGUF): as Krea-2, with a Qwen3.5 9B and FLUX.2's VAE. With <c>8-steps/lora.safetensors</c> beside it 8 steps, else 20 with guidance 3.</item>
/// <item><b>Ideogram 4.6</b> (GGUF): as Krea-2, with a Qwen3-VL 8B and FLUX.2's VAE. With <c>2-steps/*2steps*.safetensors</c> beside it 2 steps, else 12. It only draws here.</item>
/// <item><b>Chroma1</b> (HD, Flash, Base and Radiance): FLUX.1's <c>t5xxl*.safetensors</c>, <c>tokenizer_2/tokenizer.json</c> and <c>ae.safetensors</c>, which Radiance does without,
/// found as Krea-2's files are. The model's own steps and guidance.</item>
/// </list>
/// </summary>
public sealed class ServerImageGenerator : IDisposable
{
    private enum Family { None, Sdxl, ZImage, Flux1, Flux2Klein, Sd3, Krea2, Flux3Klein, MageFlow, MageFlowEdit, QwenImage21, H3Image, MossImage, Ideogram, Chroma }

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
    /// <summary>The add-on for fewer steps that the pipeline was loaded with, or null.</summary>
    private string? _turbo;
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

    /// <summary>Whether the selected image pipeline supports the SDXL-only clip skip request option.</summary>
    internal bool UsesSdxl => FamilyOf(_modelPath) == Family.Sdxl;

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
    public string? FamilyName => FamilyOf(_modelPath) switch { Family.Sdxl => "SDXL", Family.ZImage => "Z-Image Turbo", Family.Flux1 => "FLUX.1", Family.Flux2Klein => Flux2Pipeline.IsKlein9B(_modelPath!) ? "FLUX.2 Klein 9B" : "FLUX.2 Klein 4B", Family.Sd3 => "Stable Diffusion 3.5",
        Family.Krea2 => "Krea-2", Family.Flux3Klein => "FLUX.3 Klein", Family.MageFlow => "Mage-Flow Turbo", Family.MageFlowEdit => "Mage-Flow Edit Turbo", Family.QwenImage21 => "Qwen-Image 2.1",
        Family.H3Image => "MiniMax-H3-Image", Family.MossImage => "MOSS-Image", Family.Ideogram => "Ideogram 4.6",
        Family.Chroma => ChromaPipeline.NameOf(ChromaPipeline.KindOf(_modelPath!)), _ => null };

    /// <summary>Null when the configured checkpoint, and every file it needs beside it, are present; otherwise why not.</summary>
    public string? Unsupported()
    {
        if (_modelPath is null) return "No image model is configured (set STINGRAY_IMAGE_MODEL).";
        if (_backend == ServerBackend.Cuda) return "The server draws pictures through Vulkan or on the CPU, not through CUDA (STINGRAY_IMAGE_BACKEND).";
        if (!File.Exists(_modelPath)) return $"The image model '{_modelPath}' does not exist.";
        var family = FamilyOf(_modelPath);
        if (family == Family.None)
            return "The server's image route runs SDXL-family, Stable Diffusion 3.5, Z-Image Turbo, FLUX.1, FLUX.2 Klein (4B and 9B), FLUX.3 Klein, Krea-2, Qwen-Image 2.1, "
                   + "MiniMax-H3-Image, MOSS-Image, Ideogram 4.6, Chroma1 and Mage-Flow (Turbo and Edit Turbo) checkpoints (FLUX.2 dev, the first Qwen-Image and video models run with `stingray image`).";
        var missing = Components(family, _modelPath).Where(c => c.Path is null).Select(c => c.Needed).ToList();
        return missing.Count == 0 ? null
            : $"The {FamilyName} checkpoint needs these files in its folder{(family >= Family.Krea2 ? " or in one beside it" : "")}: {string.Join(", ", missing)}.";
    }

    /// <summary>The longest side of a picture that a second pass may give, as for the size of a picture drawn at once.</summary>
    internal const int LargestSecondPassSide = 1536;

    /// <summary>Why this second pass cannot be drawn with the configured checkpoint, or null.</summary>
    internal string? RefusesSecondPass(SecondPass secondPass, int width, int height)
    {
        if (FamilyOf(_modelPath) != Family.Sdxl) return "'second_pass' works with SDXL-family checkpoints only.";
        if (secondPass.Problem is { } problem) return problem;
        var (w, h) = secondPass.SizeFor(width, height);
        return Math.Max(w, h) <= LargestSecondPassSide ? null : $"The second pass would give {w}x{h}; the longest side may be {LargestSecondPassSide}.";
    }

    /// <summary>
    /// How to draw a picture of <paramref name="width"/> x <paramref name="height"/> when nothing is said about a second pass. SDXL-Turbo and the
    /// Lightning models draw about 1024 x 1024 at half the size and make up the rest in a second pass; the picture has the size that was asked for. All others are drawn once.
    /// </summary>
    internal (int Width, int Height, SecondPass? SecondPass) UsualPasses(int width, int height)
    {
        if (FamilyOf(_modelPath) == Family.Sdxl && !SdxlCheckpoint.PrefersTwoPasses(_modelPath!)) return SdxlCheckpoint.DefaultPasses(_modelPath!, width, height);
        return FamilyOf(_modelPath) == Family.Sdxl && width % 64 == 0 && height % 64 == 0 && (long)width * height is > 768L * 768 and <= 1024L * 1024
            ? (width / 2, height / 2, SdxlCheckpoint.DefaultSecondPass(_modelPath!, width / 2, height / 2)) : (width, height, null);
    }

    /// <summary>The size a picture from the chat is first drawn at, and its second pass: as with <c>stingray image</c>, whose size only says how large to begin.</summary>
    internal (int Width, int Height, SecondPass? SecondPass) UsualSecondPass(int width, int height) =>
        FamilyOf(_modelPath) == Family.Sdxl ? SdxlCheckpoint.DefaultPasses(_modelPath!, width, height) : (width, height, null);

    /// <summary>How much a second pass draws anew when only its factor is given.</summary>
    internal float UsualStrength => FamilyOf(_modelPath) == Family.Sdxl ? SdxlCheckpoint.DefaultsFor(_modelPath!).SecondPassStrength : SecondPass.DefaultStrength;

    /// <summary>One PNG per seed. <paramref name="steps"/> and <paramref name="guidance"/> below zero take the model's defaults.</summary>
    public async Task<List<byte[]>> GenerateAsync(string prompt, string? negativePrompt, int width, int height, int count,
        int seed, int steps, float guidance, CancellationToken ct, SecondPass? secondPass = null, int clipSkip = 1)
    {
        if (Unsupported() is { } why) throw new InvalidOperationException(why);
        if (secondPass is not null && RefusesSecondPass(secondPass, width, height) is { } refusal) throw new ArgumentException(refusal);
        var family = FamilyOf(_modelPath!);
        if (family == Family.MageFlowEdit) throw new NotSupportedException("Mage-Flow Edit Turbo changes a picture and draws none from words alone: send one to /v1/images/edits.");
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
                                GenerateSdxl(pipeline, _modelPath!, prompt, negativePrompt, width, height, steps, guidance, imageSeed, file, progress, secondPass: secondPass, clipSkip: clipSkip);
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
                            case Family.Krea2 or Family.Flux3Klein or Family.MageFlow or Family.QwenImage21 or Family.H3Image or Family.MossImage or Family.Ideogram or Family.Chroma:
                                GenerateOwnDefaults(pipeline, prompt, negativePrompt, width, height, steps, guidance, imageSeed, file, progress, turbo: _turbo);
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
        _turbo = family is Family.MossImage or Family.Ideogram && p[^1].Length > 0 ? p[^1] : null;
        LoraFile[] addOns = _turbo is null ? [] : [new(_turbo)];
        var device = OpenDevice(model);
        try
        {
            IDisposable pipeline = family switch
            {
                Family.Sdxl => SdxlPipeline.Load(model, backend: device),
                Family.ZImage => ZImagePipeline.Load(model, p[0], p[1], p[2], device),
                Family.Flux2Klein => Flux2Pipeline.LoadKlein(model, p[0], p[1], p[2], device),
                Family.Sd3 => Sd3Pipeline.LoadSeparate(p[0], p[1], model, p[2], p[3], device, p[4], p[5]),
                Family.Krea2 => Krea2Pipeline.Load(model, p[0], p[1], device),
                Family.Flux3Klein => Flux3KleinPipeline.Load(model, p[0], p[1], device),
                Family.MageFlow => MageFlowPipeline.Load(model, p[0], p[1], device),
                Family.MageFlowEdit => MageFlowPipeline.Load(model, p[0], p[1], device, p[2]),
                Family.QwenImage21 => QwenImage21Pipeline.Load(model, p[0], p[1], device, p[2].Length > 0 ? p[2] : null),
                Family.H3Image => H3ImagePipeline.Load(model, p[0], p[2], p[1], device, p[3].Length > 0 ? p[3] : null),
                Family.MossImage => MossImagePipeline.Load(model, p[0], p[1], device, addOns),
                Family.Ideogram => IdeogramPipeline.Load(model, p[0], p[1], device, addOns),
                Family.Chroma => ChromaPipeline.Load(model, p[0], p[1], p.Length > 2 ? p[2] : null, device),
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
    /// noise it to <paramref name="strength"/> of the schedule, and denoise it under the prompt. FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image and Mage-Flow Edit Turbo draw a new picture with
    /// the image beside it, so the prompt is an instruction and <paramref name="strength"/> has no effect. <paramref name="rgb"/> is the image's pixels,
    /// row-major, three bytes per pixel, and must be <paramref name="width"/> x <paramref name="height"/>. So must <paramref name="others"/>, further pictures
    /// the instruction speaks of ("picture 2"), which an SDXL checkpoint has no use for.
    /// </summary>
    public async Task<byte[]> EditAsync(string prompt, byte[] rgb, int width, int height, float strength, int seed, int steps,
        float guidance, CancellationToken ct, IReadOnlyList<byte[]>? others = null)
    {
        if (Unsupported() is { } why) throw new InvalidOperationException(why);
        var family = FamilyOf(_modelPath!);
        if (family is not (Family.Sdxl or Family.Flux2Klein or Family.QwenImage21 or Family.MageFlowEdit or Family.H3Image))
            throw new NotSupportedException("Image editing runs on SDXL-family, FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image and Mage-Flow Edit Turbo checkpoints; the other families are not wired for it yet.");
        var parts = Components(family, _modelPath!).Select(c => c.Path!).ToArray();
        if (family is Family.QwenImage21 or Family.H3Image && parts[^1].Length == 0)
            throw new NotSupportedException($"To change a picture, {FamilyName} needs the mmproj*.gguf of its prompt reader, beside the reader.");
        if (family == Family.Sdxl && others is { Count: > 0 })
            throw new NotSupportedException("An SDXL checkpoint redraws one picture. Several work with FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3-Image and Mage-Flow Edit Turbo.");
        byte[][] given = [rgb, .. others ?? []];
        if (given.Any(picture => picture.Length != checked(width * height * 3)))
            throw new ArgumentException($"The image bytes do not match {width}x{height} RGB.");
        float[][] pictures = [.. given.Select(picture => ToPlanarRgb(picture, width, height))];

        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _lifetime.Token);
        ct = linked.Token;
        await _gate.WaitAsync(ct);
        try
        {
            _pipeline ??= LoadOverride is { } load ? load() : LoadPipeline(family, _modelPath!, parts);
            var pipeline = _pipeline;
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
                        GenerateFlux2Klein(pipeline, prompt, width, height, steps > 0 ? steps : 4, seed, file, progress, pictures);
                    else if (family is Family.QwenImage21 or Family.MageFlowEdit or Family.H3Image)
                        GenerateOwnDefaults(pipeline, prompt, null, width, height, steps, guidance, seed, file, progress, pictures);
                    else
                        GenerateSdxl(pipeline, _modelPath!, prompt, null, width, height, steps, guidance, seed, file, progress, pictures[0], strength);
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
    private static void GenerateSdxl(IDisposable pipeline, string model, string prompt, string? negativePrompt, int width, int height,
        int steps, float guidance, int seed, string file, Action<int, int> progress, float[]? initRgb = null, float strength = 0.75f, SecondPass? secondPass = null, int clipSkip = 1)
    {
        var defaults = SdxlCheckpoint.DefaultsFor(model);
        ((SdxlPipeline)pipeline).Generate(prompt, negativePrompt, width, height, steps > 0 ? steps : defaults.Steps, guidance >= 0f ? guidance : defaults.Guidance, seed,
            outputPath: file, schedulerType: defaults.Sampler, timestepSpacing: defaults.Spacing, initImageRgb: initRgb, strength: strength, progress: progress, secondPass: secondPass, clipSkip: clipSkip, stepsOffset: defaults.StepsOffset);
    }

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
        float[][]? pictures = null) =>
        ((Flux2Pipeline)pipeline).Generate(new Flux2GenerationRequest
        {
            Prompt = prompt, Width = width, Height = height, Steps = steps, Guidance = 1f, Seed = seed, OutputPath = file, Progress = progress,
            ReferenceImagesRgb = pictures,
        });

    /// <summary>The pipelines that know their own steps and guidance: a value below zero leaves the choice to them, and one they have no use for is ignored.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void GenerateOwnDefaults(IDisposable pipeline, string prompt, string? negativePrompt, int width, int height, int steps, float guidance, int seed, string file,
        Action<int, int> progress, float[][]? pictures = null, string? turbo = null)
    {
        switch (pipeline)
        {
            case Krea2Pipeline krea: krea.Generate(prompt, width, height, seed, file, progress, steps: steps, guidance: guidance, negativePrompt: negativePrompt); break;
            case ChromaPipeline chroma: chroma.Generate(prompt, width, height, seed, file, progress, steps: steps, guidance: guidance, negativePrompt: negativePrompt); break;
            case Flux3KleinPipeline flux: flux.Generate(prompt, width, height, seed, file, progress, steps: steps, guidance: guidance, negativePrompt: negativePrompt); break;
            case MageFlowPipeline mage: mage.Generate(prompt, width, height, seed, file, progress, steps: steps, pictures: pictures); break;
            case H3ImagePipeline h3: h3.Generate(prompt, width, height, seed, file, progress, steps: steps, pictures: pictures); break;
            case MossImagePipeline moss when turbo is not null:   // the add-on is made for no guidance
                moss.Generate(prompt, width, height, seed, file, progress, steps: steps > 0 ? steps : MossImagePipeline.TurboSteps, guidance: 1f);
                break;
            case MossImagePipeline moss: moss.Generate(prompt, width, height, seed, file, progress, steps: steps, guidance: guidance, negativePrompt: negativePrompt); break;
            case IdeogramPipeline ideogram:
                ideogram.Generate(prompt, width, height, seed, file, progress, steps: steps > 0 ? steps : turbo is null ? 0 : IdeogramPipeline.TurboSteps(turbo));
                break;
            default:
                ((QwenImage21Pipeline)pipeline).Generate(prompt, width, height, seed, file, progress, steps: steps, guidance: guidance, negativePrompt: negativePrompt,
                    pictures: pictures);
                break;
        }
    }

    private static Family FamilyOf(string? path)
    {
        if (path is null) return Family.None;
        string n = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
        if (SdxlCheckpoint.IsNamedSdxl(path)) return Family.Sdxl;
        if ((n.Contains("z_image") || n.Contains("z-image") || n.Contains("zimage")) && !n.Contains("abliterated")) return Family.ZImage;
        if (Flux3KleinPipeline.IsFlux3File(path)) return Family.Flux3Klein;
        if (Krea2Pipeline.IsKrea2File(path)) return Family.Krea2;
        if (MageFlowPipeline.IsMageFlowFile(path)) return MageFlowPipeline.IsEditFile(path) ? Family.MageFlowEdit : Family.MageFlow;
        if (H3ImagePipeline.IsH3ImageFile(path)) return Family.H3Image;
        if (MossImagePipeline.IsMossImageFile(path)) return Family.MossImage;
        if (IdeogramPipeline.IsIdeogramFile(path)) return Family.Ideogram;
        if (n.Contains("flux") && !n.Contains("flux2") && !n.Contains("flux.2") && !n.Contains("flux-2")) return Family.Flux1;
        // The undistilled "base" ones need guidance passes the pipeline does not run.
        if (n.Contains("klein") && !n.Contains("base")) return Family.Flux2Klein;
        if (n.Contains("sd3") || n.Contains("sd-3") || n.Contains("sd_3")) return Family.Sd3;
        if (SdxlCheckpoint.IsSdxl(path)) return Family.Sdxl;
        // Last, as these may open the file: Qwen-Image 2.1 and the makers' Radiance are told by their tensors, not by their names.
        return QwenImage21Pipeline.IsQwenImage21File(path) ? Family.QwenImage21 : ChromaPipeline.IsChromaFile(path) ? Family.Chroma : Family.None;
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
            Family.Flux2Klein => [.. Flux2Pipeline.KleinParts(modelPath)],
            Family.Krea2 => [.. Krea2Pipeline.Parts(modelPath)],
            Family.Chroma => [.. ChromaPipeline.Parts(modelPath)],
            Family.Flux3Klein => [.. Flux3KleinPipeline.Parts(modelPath)],
            Family.MageFlow => [.. MageFlowPipeline.Parts(modelPath)],
            Family.MageFlowEdit => WithEye(MageFlowPipeline.Parts(modelPath), missing: null),
            Family.QwenImage21 => WithEye(QwenImage21Pipeline.Parts(modelPath), missing: ""),
            Family.H3Image => WithEye(H3ImagePipeline.AllParts(modelPath), missing: ""),
            Family.MossImage => [.. MossImagePipeline.Parts(modelPath), ("8-steps/lora.safetensors (optional)", MossImagePipeline.TurboBeside(modelPath) ?? "")],
            Family.Ideogram => [.. IdeogramPipeline.Parts(modelPath), ("2-steps/*2steps*.safetensors (optional)", IdeogramPipeline.TurboBeside(modelPath) ?? "")],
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

    /// <param name="missing">What stands for an eye that is not there: null when the model cannot do without, empty when it only cannot change pictures then.</param>
    private static List<(string Needed, string? Path)> WithEye((string Needed, string? Path)[] parts, string? missing) =>
        [.. parts, ("mmproj*.gguf (the text encoder's eye, beside it)", (parts[0].Path is { } reader ? ModelFiles.EyeOf(reader) : null) ?? missing)];

    // As ImageCommand.IsDistilled, for the families other than SDXL.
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
